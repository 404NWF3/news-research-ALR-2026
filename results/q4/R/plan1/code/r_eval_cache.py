"""Opt-in diagnostic for frozen eval. Never reuse an encoding across optimizer updates.

The original DataLoader, candidate order, model, PyG graph, scoring, no_grad
context, first batch and tail batch all remain upstream. Build a separate
lookup for each of the two news shapes, even for PAD. Fail closed on any
sampled score discrepancy of at least 1e-5.
"""
import json
import numpy as np
import torch


class Frozen:
    def __init__(self, model, corpus, mode, every):
        self.model=model
        self.encoder=model.news_encoder
        assert not model.use_user_embedding and model.user_encoder.news_encoder is self.encoder
        self.encode=self.encoder.forward
        self.corpus=corpus
        self.mode=mode
        self.every=every
        self.tables={}
        self.ids={}
        self.cursor=0
        self.max_error=0.
        self.ref=False
        self.forward=model.forward
        self.next=1
        self.checked={1:0,50:0}
        self.behaviors=getattr(corpus,mode+"_behaviors")

    def build(self):
        # Keep repeated candidate and history IDs, only deduplicate the lookups.
        rows=self.behaviors
        by_impression=np.fromiter((int(x[4]) for x in rows),dtype=np.int64,count=len(rows))
        assert by_impression[0]==0 and np.all(np.isin(np.diff(by_impression),[0,1]))
        starts=np.r_[0,np.flatnonzero(np.diff(by_impression))+1]
        history=np.array([rows[i][1] for i in starts],dtype=np.int64)
        assert history.shape==(len(starts),50)
        candidate=np.fromiter((int(x[3]) for x in rows),dtype=np.int64,count=len(rows)).reshape(-1,1)
        self.impressions=torch.as_tensor(by_impression,device="cuda")
        attrs=("news_title_text","news_title_mask","news_title_entity","news_abstract_text",
               "news_abstract_mask","news_abstract_entity","news_category","news_subCategory")
        source=[torch.as_tensor(getattr(self.corpus,a),device="cuda") for a in attrs]
        for width,array in ((1,candidate),(50,history)):
            self.ids[width]=torch.as_tensor(array,device="cuda")
            ids=np.unique(array)
            assert 0 <= ids[0] <= ids[-1] < len(source[0])
            table=torch.empty((len(source[0]),900),device="cuda")
            group=width*16
            for offset in range(0,len(ids),group):
                chunk=ids[offset:offset+group]
                key=torch.as_tensor(np.resize(chunk,group),device="cuda").reshape(16,width)
                data=self.encode(*(x[key] for x in source),None)
                table[key.flatten()[:len(chunk)]]=data.flatten(0,1)[:len(chunk)]
            self.tables[width]=table

    def lookup(self,*args):
        assert not self.model.training and not torch.is_grad_enabled()
        if self.ref:
            return self.encode(*args)
        b,width,_=args[0].shape
        assert width==self.next and b==min(16,len(self.behaviors)-self.cursor)
        self.next=51-width
        start=self.cursor
        if width==50:
            self.cursor+=b
        if start==0 or b<16:
            return self.encode(*args)
        if not self.tables:
            self.build()
        ix=slice(start,start+b)
        key=self.ids[width][ix if width==1 else self.impressions[ix]]
        values=self.tables[width][key]
        if (start//16-1)%self.every==0:
            self.checked[width]+=1
        return values

    def compare(self,*args):
        start=self.cursor
        check=start>0 and args[0].size(0)==16 and (start//16-1)%self.every==0
        if check:
            self.ref=True
            expected=self.forward(*args)
            self.ref=False
        result=self.forward(*args)
        if self.cursor % (16 * 5000) == 0 or self.cursor==len(self.behaviors):
            print("Evaluation",self.mode,self.cursor,"/",len(self.behaviors),
                  "max_abs_logit_error",self.max_error,flush=True)
        if check:
            delta=(result-expected).abs().max().item()
            assert delta < 1e-5, (self.mode,start,delta)
            self.max_error=max(self.max_error,delta)
        return result

    def run(self, scorer, *args, **kwargs):
        assert "forward" not in vars(self.encoder)
        assert "forward" not in vars(self.model)
        self.encoder.forward=self.lookup
        self.model.forward=self.compare
        try:
            output=scorer(*args,**kwargs)
            assert self.cursor==len(self.behaviors) and self.next==1
            return output
        finally:
            del self.model.forward
            del self.encoder.forward
            self.tables.clear()
            self.ids.clear()


def wrapper(compute, log, every=128):
    def accelerated(model,corpus,batch_size,mode,*args,**kwargs):
        assert batch_size==16 and mode in ("dev","test") and every>0
        cache=Frozen(model,corpus,mode,every)
        values=cache.run(compute,model,corpus,batch_size,mode,*args,**kwargs)
        with log.open("a") as f:
            print(json.dumps(dict(mode=mode,rows=cache.cursor,compared_batches=cache.checked,max_abs_logit_error=cache.max_error,
                                  stride=every,metrics=list(map(float,values)))),file=f)
        return values
    return accelerated


@torch.no_grad()
def check_sample(model,corpus):
    """Compare C=1 original and cached scores on real validation inputs with dropout disabled."""
    import copy
    import time
    from dataset import DevTest_Dataset
    from torch.utils.data import DataLoader
    model.eval()
    sample=copy.copy(corpus)
    sample.dev_behaviors=corpus.dev_behaviors[:16*129+7]
    loader=DataLoader(DevTest_Dataset(sample,"dev"),batch_size=16,shuffle=False,num_workers=0)
    cache=Frozen(model,sample,"dev",every=4)
    durations={}
    def run():
        torch.cuda.synchronize()
        t0=time.monotonic()
        for i,rows in enumerate(loader):
            args=[value.cuda(non_blocking=True) for value in rows]
            for j in (13,14,15,16,18,19):
                args[j]=args[j].unsqueeze(1)
            assert model(*args).shape==(args[0].size(0),1)
            if i==1:
                torch.cuda.synchronize()
                durations["head_seconds"]=time.monotonic()-t0
        torch.cuda.synchronize()
        durations["total_seconds"]=time.monotonic()-t0
    cache.run(run)
    assert cache.checked=={1:32,50:32}
    return dict(checked_batches=32,compared_rows=512,source="dev",max_abs_logit_error=cache.max_error,
                limit=1e-5,tail=7,total_rows=cache.cursor,**durations)
