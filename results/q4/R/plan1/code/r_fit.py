"""Train one paired seed with the pinned single-GPU trainer, then auto-test its selected checkpoint."""
import argparse
import gc
from importlib.metadata import version
import gzip
import json
import os
from pathlib import Path
import shutil
import time

import torch

from r_metrics import evaluate_run
from r_resources import PUBLIC, WORK
from r_runner import METRICS, Trace, config_for, pinned_workdir, save, sha


class Observation(Trace):
    def __init__(self, model, path, variant, seed, test=False):
        self.variant, self.seed, self.test = variant, seed, test
        self.counter = 0
        self.t0 = time.monotonic()
        super().__init__(model, path)

    def start(self, module, args):
        if module.training:
            self.counter += 1
            if self.counter in (1, 101) or self.counter % 1000 == 0:
                print("train batch", self.counter, "elapsed", round(time.monotonic()-self.t0, 2),
                      "peak_bytes", torch.cuda.max_memory_allocated(), flush=True)
        super().start(module,args)

    def flush(self):
        self.row.update(variant=self.variant, seed=self.seed,
                        phase="train" if self.row["training"] else ("test" if self.test else "dev"))
        for call in self.row["news_calls"]:
            call["L_cat_shape"] = []  # torch.nn.functional.cross_entropy, default reduction
        super().flush()


def instrument(model, folder, variant, seed, test):
    Observation(model, folder/"runtime.jsonl", variant, seed, test)
    return model


def train(variant, seed):
    split = json.loads((PUBLIC/"split_manifest.json").read_text())
    cache = json.loads((PUBLIC/"cache.json").read_text())
    assert sha(PUBLIC/"split_manifest.json") == cache["split_sha256"]
    assert all(sha(WORK/"crown"/p) == h for p,h in cache["files"].items())
    assert all(sha(WORK/"MIND-small"/p) == h for p,h in split["sha256"].items())
    shared=sha(PUBLIC/"cache.json")
    if (PUBLIC/"rebuild.json").is_file():
        proof=json.loads((PUBLIC/"rebuild.json").read_text())
        assert proof["rebuilt_sha256"]==shared and not proof["differences"]
        shared=proof["reference_sha256"]
    precision=os.environ.get("R_PRECISION","fp32")
    benchmark=os.environ.get("R_BENCHMARK")
    use_cache=os.environ.get("R_EVAL_CACHE")=="1"
    assert precision=="fp16" and use_cache and not benchmark and seed==0 and variant in ("ATT","CROWN")
    assert os.environ["R_SAVE_INTERVAL"]=="1500"
    folder = PUBLIC/variant/f"seed_{seed}"
    folder.mkdir(exist_ok=False,parents=True)
    t0 = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    with pinned_workdir(WORK):
        import main
        import trainer as upstream
        from corpus import Corpus
        from model import Model
        from util import get_run_index
        encoder = "ATT" if variant == "ATT" else "CROWN"
        cfg = config_for(encoder, seed)
        # The frozen cache uses the original Table 8 config. Only the stopping budget changes.
        cfg.epoch=6
        cfg.early_stopping_epoch=2
        cfg.attribute_dict.update(epoch=6,early_stopping_epoch=2)
        print("Plan 1",cfg.epoch,cfg.early_stopping_epoch,flush=True)
        assert cfg.click_predictor == "dot_product"
        data = Corpus(cfg)
        n = len(data.train_behaviors)
        data.train_behaviors = [item for item in data.train_behaviors if item[4]]
        assert n-len(data.train_behaviors) == split["skipped_positive_rows"]
        assert len(data.train_behaviors)==split["train_samples"]
        assert len(data.dev_indices)==split["dev_candidates"] and len(data.test_indices)==split["test_candidates"]
        save(folder/"config.json",dict(effective=cfg.attribute_dict,variant=variant,seed=seed,
             shared_cache_sha256=shared, categories=cfg.category_num,
             skip_positive_rows_without_negatives=n-len(data.train_behaviors),device=torch.cuda.get_device_name()))
        save(folder/"execution.json",dict(precision=precision,independent_dropout=True,eval_cache=use_cache,
                 benchmark=benchmark,versions=dict(torch=torch.__version__,cuda=torch.version.cuda,
                  numpy=version("numpy"),sklearn=version("scikit-learn"),pyg=version("torch-geometric"))))
        model = Model(cfg)
        model.initialize()
        instrument(model,folder,variant,seed,False)
        cfg.run_index = get_run_index(cfg.result_dir)
        trainer = upstream.Trainer(model, cfg, data, cfg.run_index)
        assert isinstance(trainer.optimizer,torch.optim.Adam)
        assert trainer.optimizer.param_groups[0]["lr"]==5e-5
        assert trainer.optimizer.param_groups[0]["weight_decay"]==0
        # Record each validation return at full precision. Original selection is unchanged.
        compute = upstream.compute_scores
        if use_cache:
            from r_eval_cache import wrapper
            compute=wrapper(compute,folder/"cache_parity.jsonl")
            main.compute_scores=wrapper(main.compute_scores,folder/"cache_parity.jsonl")
        records = []
        recovery = None
        if os.getenv("R_SAVE_INTERVAL") or benchmark or precision!="fp32":
            from r_persist import Recovery
            tag = f"{variant}_{seed}"
            snapshot = Path("/content/resume")/(tag+".pt")
            recovery = Recovery(trainer, records, folder, Path("/content/recovery")/tag,
                                int(os.getenv("R_SAVE_INTERVAL","1500")),
                                snapshot if snapshot.is_file() and not benchmark else None,
                                precision=precision)
            t0 -= recovery.previous
        def report(*args,**kwargs):
            if not records and variant=="ATT":
                assert recovery.epoch==1 and recovery.skipped_updates==8 and recovery.updated_batches==0
            started=time.monotonic()
            print("Validation begin",len(records)+1,"new train batches",recovery.updated_batches,flush=True)
            values = compute(*args,**kwargs)
            records.append(dict(epoch=len(records)+1, elapsed=time.monotonic()-t0,
                                validation_seconds=time.monotonic()-started,
                                skipped_updates=recovery.skipped_updates,scaler=recovery.scaler_state(),
                                cumulative_adam_steps=(len(records)+1)*recovery.total-recovery.skipped_updates,
                                validation=dict(zip(METRICS,map(float,values))),
                                peak_bytes=torch.cuda.max_memory_allocated()))
            save(folder/"epochs.json",records)
            print("validated",records[-1],flush=True)
            return values
        upstream.compute_scores = report
        # install() copies the globals of Trainer.train when compiling recovery.
        # Bind the cached validation scorer before that copy.
        recovery.install()
        assert trainer.train.__func__.__globals__["compute_scores"] is report
        trainer.train()
        history = {k:list(map(float,getattr(trainer,k+"_results"))) for k in METRICS}
        best = trainer.best_dev_epoch
        assert best==max(range(1,len(records)+1),key=lambda i:(history["auc"][i-1],i))
        assert len(records)==min(6,best+2)
        assert recovery.total==14044
        save(folder/"scaler.json",dict(cumulative_skips=recovery.skipped_updates,
             total_batches=len(records)*recovery.total,adam_steps=len(records)*recovery.total-recovery.skipped_updates,
             state=recovery.scaler_state(),skip_log=recovery.skip_log))
        name = model.model_name
        cfg.test_model_path = str(Path(trainer.best_model_dir)/name)
        checkpoint = folder/"best.pt"
        shutil.copyfile(cfg.test_model_path, checkpoint)
        save(folder/"trajectory.json",dict(validation=history,best_epoch=best,
              checkpoint_sha256=sha(checkpoint), dev_criterion="auc", tie="last"))
        model_dir = Path(trainer.model_dir)
        del trainer,model,recovery
        gc.collect()
        torch.cuda.empty_cache()
        # Automatic test, identical checkpoint path to upstream main.py train mode.
        main.Model = lambda config: instrument(Model(config),folder,variant,seed,True)
        logits = WORK / f"{variant}_{seed}.npy"
        os.environ["R_SCORE_PATH"] = str(logits)
        t_test = time.monotonic()
        main.test(cfg,data)
        duration = time.monotonic()-t0
        raw = (Path(cfg.result_dir)/f"#{cfg.run_index}-test").read_text().split()
        metrics = dict(zip(METRICS,map(float,raw[1:]),strict=True))
        path = Path(cfg.test_res_dir)/cfg.test_model_path.replace(chr(92),"_").replace("/","_")/(name+".txt")
        assert path.is_file()
        save(folder/"test.json",dict(variant=variant,seed=seed,best_epoch=best,metrics=metrics,
             seconds=duration,test_seconds=time.monotonic()-t_test,peak_cuda_bytes=torch.cuda.max_memory_allocated(),
             peak_reserved_bytes=torch.cuda.max_memory_reserved(),device=torch.cuda.get_device_name(),
             epochs=len(records),test_candidates=len(data.test_indices),author_ranks_sha256=sha(path)))
        del data
        gc.collect()
        report = evaluate_run(folder,WORK/"MIND-small/test/behaviors.tsv",logits,path,metrics)
        assert report["all_ranks_verified"] and report["max_abs_error"]<=1e-10
        with gzip.open(folder/"author_ranks.txt.gz","wb",compresslevel=2) as gz, path.open("rb") as f:
            shutil.copyfileobj(f,gz)
        save(folder/"runtime_hooks.json",[json.loads(line) for line in (folder/"runtime.jsonl").read_text().splitlines()])
        print("VERIFIED",variant,seed,metrics,"elapsed",duration,flush=True)
        # Only this fit's transient duplicate checkpoints. best.pt stays in the archive.
        assert sha(checkpoint)==sha(cfg.test_model_path)
        for p in model_dir.glob(name+"-*"):
            p.unlink()
        logits.unlink()


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("variant",choices=["ATT","CROWN"])
    parser.add_argument("seed",type=int,choices=[0])
    args=parser.parse_args()
    assert torch.cuda.is_available() and __debug__
    train(args.variant,args.seed)
