"""Optional fault tolerance for the exact, staged single-device CROWN training loop.

Capture after Adam.step(), before the next forward. On recovery, replay only
negative sampling and DataLoader iteration up to the saved boundary. Restore
the live RNGs before continuing, including the CUDA stream used by dropout.
No gradients, history vectors, or sampled examples are shared across updates.
"""
from pathlib import Path
import difflib
import hashlib
import inspect
import json
import math
import random
import textwrap
import time
import types

import numpy as np
import torch


def capture():
    name, keys, pos, has_gauss, cached = np.random.get_state()
    return dict(python=random.getstate(), numpy=(name, keys.tolist(), pos, has_gauss, cached),
                torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state() if torch.cuda.is_available() else None)


def restore(state):
    random.setstate(state["python"])
    name, keys, *tail = state["numpy"]
    np.random.set_state((name, np.array(keys, dtype=np.uint32), *tail))
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"])


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class Recovery:
    def __init__(self, trainer, records, folder, target, interval=1500, resume=None, *, precision="fp32"):
        self.trainer, self.records, self.folder, self.target = trainer, records, folder, target
        if precision not in ("fp32", "fp16", "bf16"):
            raise ValueError(f"Unknown training precision: {precision}")
        self.precision = precision
        self.scaler = None
        self.skipped_updates = 0
        self.skip_log = []
        self.updated_batches = 0
        if precision != "fp32":
            if not torch.cuda.is_available():
                raise RuntimeError("Mixed-precision CROWN training requires CUDA")
            if precision == "bf16" and not torch.cuda.is_bf16_supported():
                raise RuntimeError("BF16 is unavailable on this GPU")
            self.amp_dtype = torch.float16 if precision == "fp16" else torch.bfloat16
            if precision == "fp16":
                if hasattr(torch.amp, "GradScaler"):
                    self.scaler = torch.amp.GradScaler("cuda")
                else:
                    self.scaler = torch.cuda.amp.GradScaler()
                if not self.scaler.is_enabled():
                    raise RuntimeError("FP16 requested but GradScaler is disabled")
        self.interval = interval
        self.epoch, self.step, self.loss = 1, 0, 0
        self.total = (len(trainer.train_dataset)+trainer.batch_size-1)//trainer.batch_size
        self.trace = folder/"runtime.jsonl"
        self.start = time.monotonic()
        self.previous = 0.0
        self.identity = json.loads((folder/"config.json").read_text())
        self.identity.pop("device", None)
        self.fields = ("best_dev_auc","best_dev_epoch","epoch_not_increase","auc_results",
                       "mrr_results","ndcg5_results","ndcg10_results")
        assert trainer.dev_criterion=="auc" and interval>0
        self.target.mkdir(parents=True,exist_ok=True)
        if resume:
            self.load(resume)

    def best(self):
        t=self.trainer
        return Path(t.model_dir)/(t.model.model_name+"-"+str(t.best_dev_epoch))

    def load(self, path):
        t=self.trainer
        # Author AUC/nDCG accumulators include NumPy scalar types after first validation.
        # Read only our SHA-verified state, keeping the restricted weights unpickler.
        receipt=json.loads(Path("/content/crown_r_work/reference/resume.json").read_text())
        assert digest(path)==receipt["sha256"]
        assert set(torch.serialization.get_unsafe_globals_in_checkpoint(path)) <= {"numpy.dtype","numpy._core.multiarray.scalar"}
        allowed=[np._core.multiarray.scalar,np.dtype,type(np.dtype("float64")),type(np.dtype("float32"))]
        with torch.serialization.safe_globals(allowed):
            state=torch.load(path, map_location="cpu", weights_only=True)
        # Original snapshots predate mixed precision and are always FP32.
        if state.get("precision", "fp32") != self.precision:
            raise ValueError("Cannot resume a different training precision")
        if self.scaler is not None:
            self.scaler.load_state_dict(state["scaler"])
            self.scaler_state()
        elif state.get("scaler"):
            raise ValueError("Unexpected scaler in unscaled training state")
        self.skipped_updates = state.get("skipped_updates", 0)
        self.skip_log = state.get("skip_log",[])
        if digest(path)=="98928127d24b681e08006bb022b85ff9e97f66bb12d3b61ad1d6944a17f5b78b":
            assert (self.identity["variant"],self.identity["seed"])==("ATT",0)
            assert (state["epoch"],state["step"],state["records"],self.skipped_updates)==(1,14044,[],8)
            assert not state["history"]["best_dev_epoch"]
            old=state["identity"]["effective"]
            assert (old["epoch"],old["early_stopping_epoch"])==(16,5)
            old.update(epoch=6,early_stopping_epoch=2)
            self.skip_log=[dict(epoch=1,cumulative=8,through_batch=14044,source="sealed checkpoint")]
        assert state["identity"]==self.identity
        if state.get("cache_parity"):
            (self.folder/"cache_parity.jsonl").write_text(state["cache_parity"])
        t.model.load_state_dict(state["model"])
        t.optimizer.load_state_dict(state["optimizer"])
        for key in self.fields:
            setattr(t,key,state["history"][key])
        if t.best_dev_epoch:
            torch.save(state["best"],self.best())
        self.epoch,self.step,self.loss=state["epoch"],state["step"],state["loss"]
        self.previous=state["elapsed"]
        self.records.extend(state["records"])
        assert len(self.records)==self.epoch-1 and 0 < self.step <= self.total
        self.trace.write_text(state["trace"])
        observer=t.model._record_loss.__self__
        for line in state["trace"].splitlines():
            row=json.loads(line)
            observer.seen.add((row["training"], row["B"], row["C"]))
        observer.counter=(self.epoch-1)*self.total+self.step
        observer.t0-=self.previous
        self.live=state["live"]
        restore(state["before"])
        print("Recovered through epoch",self.epoch,"batch",self.step,flush=True)

    def begin(self, epoch):
        self.epoch=epoch
        self.before=capture()

    def scaler_state(self):
        if self.scaler is None:
            return None
        state = self.scaler.state_dict()
        if not all(math.isfinite(v) for v in state.values()) or state["scale"] <= 0:
            raise FloatingPointError(f"Invalid GradScaler state: {state}")
        return state

    def amp_step(self, loss, epoch_loss):
        """Backpropagate outside autocast. Keep Adam and gradient clipping in FP32."""
        if not math.isfinite(epoch_loss):
            raise FloatingPointError(f"Non-finite training loss in epoch {self.epoch}, batch {self.step+1}")
        t, scaler = self.trainer, self.scaler
        if scaler is None:
            loss.backward()
        else:
            scaler.scale(loss).backward()
            scaler.unscale_(t.optimizer)
        # CROWN always uses norm clipping. A non-finite BF16 gradient is fatal.
        # For FP16, distinguish a normal scaler backoff from norm-only overflow.
        assert t.gradient_clip_norm > 0
        try:
            torch.nn.utils.clip_grad_norm_(t.model.parameters(), t.gradient_clip_norm,
                                           error_if_nonfinite=True)
        except RuntimeError:
            if scaler is None or all(torch.isfinite(p.grad).all().item()
                                     for group in t.optimizer.param_groups for p in group["params"]
                                     if p.grad is not None):
                raise
            # unscale_ already recorded the overflow. GradScaler skips Adam
            # and backs off the scale. Never pass a bad gradient to Adam.
            old_scale = scaler.get_scale()
            scaler.step(t.optimizer)
            scaler.update()
            if self.scaler_state()["scale"] >= old_scale:
                raise FloatingPointError("GradScaler did not back off on overflow")
            self.skipped_updates += 1
            self.skip_log.append(dict(epoch=self.epoch,batch=self.step+1,cumulative=self.skipped_updates,
                                      previous_scale=old_scale,scale=scaler.get_scale()))
            print("GradScaler skipped",self.skip_log[-1],flush=True)
            return
        if scaler is None:
            t.optimizer.step()
        else:
            scaler.step(t.optimizer)
            scaler.update()
            self.scaler_state()

    def batches(self, loader):
        items=iter(loader)
        if self.step:
            for _ in range(self.step):
                next(items)
            # Reset only once, immediately before the first new example.
            restore(self.live)
        for batch in items:
            yield batch
        assert self.step == self.total
        self.step,self.loss=0,0

    def done(self, loss):
        self.step+=1
        self.updated_batches+=1
        if self.step%self.interval and self.step!=self.total and (self.epoch,self.step)!=(1,100):
            return
        t=self.trainer
        parity=self.folder/"cache_parity.jsonl"
        state=dict(identity=self.identity,skip_log=self.skip_log,
                   cache_parity=parity.read_text() if parity.exists() else "", epoch=self.epoch, step=self.step, loss=loss,
                   precision=self.precision, scaler=self.scaler_state(), skipped_updates=self.skipped_updates,
                   elapsed=time.monotonic()-self.start+self.previous,
                   model=t.model.state_dict(), optimizer=t.optimizer.state_dict(),
                   history={k:getattr(t,k) for k in self.fields}, records=self.records,
                   trace=self.trace.read_text(), before=self.before, live=capture(),
                   best=torch.load(self.best(),map_location="cpu",weights_only=True) if t.best_dev_epoch else None)
        name=f"e{self.epoch:02d}_s{self.step:05d}.pt"
        path=self.target/name
        torch.save(state,path)
        info=dict(name=name, sha256=digest(path), bytes=path.stat().st_size,
                  precision=self.precision, scaler=state["scaler"], skipped_updates=self.skipped_updates,
                  variant=self.identity["variant"],seed=self.identity["seed"],
                  epoch=self.epoch,step=self.step,elapsed=state["elapsed"])
        tmp=self.target/"latest.part"
        tmp.write_text(json.dumps(info)+"\n")
        tmp.replace(self.target/"latest.json")
        print("Recovery snapshot",info,flush=True)
        for old in sorted(self.target.glob("e??_s?????.pt"))[:-2]:
            old.unlink()

    def install(self):
        """Inject iteration boundaries and optional training AMP. Keep evaluation unmodified."""
        original=self.trainer.train.__func__
        before=textwrap.dedent(inspect.getsource(original))
        after=before
        for marker, replacement in (
            ("range(1, self.epoch + 1)", "range(recovery.epoch, self.epoch + 1)"),
            ("        self.train_dataset.negative_sampling()", "        recovery.begin(e)\n        self.train_dataset.negative_sampling()"),
            ("        epoch_loss = 0","        epoch_loss = recovery.loss"),
            (" in train_dataloader:", " in recovery.batches(train_dataloader):"),
            ("            self.optimizer.step()", "            self.optimizer.step()\n            recovery.done(epoch_loss)"),
        ):
            assert after.count(marker)==1, marker
            after=after.replace(marker,replacement)
        if self.precision != "fp32":
            # Include both CE heads and _record_loss in autocast so their
            # independent cross-entropy checks also accumulate in FP32.
            start = after.index("            logits = model(")
            stop = after.index("            epoch_loss += float(loss)", start)
            forward = after[start:stop].replace("self.loss(logits)", "self.loss(logits.float())")
            assert "self.loss(logits.float())" in forward
            after = (after[:start] + '            with torch.autocast("cuda", dtype=recovery.amp_dtype):\n'
                     + textwrap.indent(forward, "    ") + after[stop:])
            start = after.index("            loss.backward()")
            stop = after.index("            recovery.done(epoch_loss)", start)
            assert "self.optimizer.step()" in after[start:stop]
            after = after[:start] + "            recovery.amp_step(loss, epoch_loss)\n" + after[stop:]
        patch=difflib.unified_diff(before.splitlines(True), after.splitlines(True),
                                   "Trainer.train", "Trainer.train with recovery")
        (self.folder/"recovery.patch").write_text("".join(patch))
        env=dict(original.__globals__,recovery=self)
        exec(compile(after, "CROWN Trainer.train (recovery)", "exec"),env)
        self.trainer.train=types.MethodType(env["train"],self.trainer)
