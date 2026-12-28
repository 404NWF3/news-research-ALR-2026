"""Monitor one named Colab VM. No assignment or deletion of unrelated runtimes."""
import argparse
import ast
import json
from pathlib import Path
import time

from r_colab import OUT, read_remote, remote, watch, watch_snapshots, sha

ROOT=OUT/"plan1"
TMP=ROOT/"transfer"


def collect(session, folder):
    for name in ("choice.json","rebuild.json","source_resources.json","env_and_patches.json",
                 "cache.json","source.json","glove.json","crown_phase2.patch","requirements.lock"):
        read_remote(session,TMP,"crown_r_work/archive/"+name,folder/name)
    for name in ("proceed","install","resources","cache"):
        if name=="install":
            continue  # pip -q can produce a zero-byte log
        read_remote(session,TMP,name+".log",folder/(name+".log"))
    proof=json.loads((folder/"rebuild.json").read_text())
    assert not proof["differences"] and proof["extra_split_calls"]==0
    assert proof["semantics"]==json.loads((OUT/"semantic_sha256.json").read_text())
    assert len(proof["semantics"])==15
    assert proof["split_sha256"]==sha(OUT/"split_manifest.json")
    assert proof["reference_sha256"]==sha(OUT/"cache.json")
    assert proof["rebuilt_sha256"]==sha(folder/"cache.json")
    assert sha(OUT/"source.json")==sha(folder/"source.json")
    assert sha(OUT/"crown_phase2.patch")==sha(folder/"crown_phase2.patch")
    choice=json.loads((folder/"choice.json").read_text())
    assert choice["settings"]==dict(R_CORE_SEEDS="1",R_DIAG_SEEDS="0",R_PRECISION="fp16",
                                    R_EVAL_CACHE="1",R_SAVE_INTERVAL="1500")
    assert choice["independent_dropout"] and choice["epoch"]==6 and choice["early_stopping_epoch"]==2
    if choice["resume"]:
        state=choice["resume"]
        assert state["seed"]==0 and state["variant"] in ("ATT","CROWN")
        if state["epoch"]==1 and state["variant"]=="ATT":
            assert state["sha256"]==sha(ROOT/"initial/ATT_0.pt")
    print("All 15 semantic hashes, source, patch, split and run settings verified.",flush=True)


def inspect(session, folder):
    remote(session, """
p=globals().get("job_proceed")
print("Supervisor",p.poll() if p else "no handle", "CUDA",os.popen("nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader").read().strip())
if not Path("deliveries/progress.json").exists():
    print(Path("proceed.log").read_text()[-250:])
    if Path("cache.log").exists():print(Path("cache.log").read_text(errors="ignore")[-140:])
    if (archive/"choice.json").exists():print("CACHE VERIFIED")
else:
    stamp=json.loads(Path("deliveries/progress.json").read_text())
    if stamp["state"]=="running":
        folder=archive/stamp["label"].split("_")[0]/"seed_0"
        print("phase",stamp["label"],"test" if (folder/"best.pt").exists() else "train/dev")
    else:print("Queue ended",stamp["state"])
""",timeout=60)
    if not (TMP/"progress.json").is_file():
        return
    stepfile=TMP/"progress.json"
    status=json.loads(stepfile.read_text())
    if status["state"]!="running":
        print(status["state"],str(status)[-460:])
        return
    label=status["label"]
    path=read_remote(session,TMP,"crown_r_work/"+label+".log",folder/(label+".log"),attempts=2)
    rows=path.read_text(errors="replace").splitlines()
    check=[ast.literal_eval(line.split("Recovery snapshot ")[1]) for line in rows if line.startswith("Recovery snapshot ")]
    snap=check[-1] if check else {}
    parts=[line for line in rows if line.startswith(("train batch ","Evaluation ","Validation begin","Recovered through","VERIFIED"))]
    ev=[ast.literal_eval(line.split("validated ")[1]) for line in rows if line.startswith("validated ")]
    local=OUT/"recovery"/(label+".json")
    latest=json.loads(local.read_text()) if local.is_file() else {}
    print(time.strftime("%F %T"),label,parts[-1] if parts else "loading",
          "GPU",snap.get("name"),"skips",snap.get("skipped_updates"),"host",latest.get("name"),
          "dev AUC",[round(a["validation"]["auc"],6) for a in ev],flush=True)
    if any("Traceback (most recent call last)" in x for x in rows):
        print(rows[-5:])
        raise RuntimeError("training failed")
    if time.time()-stepfile.stat().st_mtime>155 or time.time()-(TMP/"recovery_progress.json").stat().st_mtime>390:
        raise RuntimeError("Refresh sync watchers")
    if len(check)>1 and latest.get("sha256") not in {p["sha256"] for p in check[-2:]}:
        raise RuntimeError("Inspect local checkpoints")


def main():
    p=argparse.ArgumentParser()
    p.add_argument('session')
    p.add_argument('mode',choices=['collect','watch','snapshots','inspect'])
    args=p.parse_args()
    session=args.session
    assert session.startswith("q4p1-0ffb71-vm")
    folder=ROOT/"logs"/session.split("-")[2]
    assert json.loads((folder/"hardware.json").read_text())["session"]==session
    if args.mode=="watch":
        watch(session,TMP,core=1,diag=0)
    elif args.mode=="snapshots":
        watch_snapshots(session,TMP,OUT/"recovery")
    elif args.mode=="collect":
        collect(session,folder)
    else:
        inspect(session,folder)


if __name__=="__main__":
    main()
