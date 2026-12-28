"""Plan 1 only. Verify all 15 cached values before enabling training."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
WORK=Path("/content/crown_r_work")
OUT=WORK/"archive"


def execute(title, *args):
    log=Path("/content")/(title+".log")
    print("Start",title,flush=True)
    with log.open("xb") as f:
        ret=subprocess.run([sys.executable,"-u",*args],stdout=f,stderr=subprocess.STDOUT)
    if ret.returncode:
        print(log.read_text(errors="replace")[-1600:],flush=True)
        ret.check_returncode()
    print("Complete",title,flush=True)


def proceed():
    if not (OUT/"rebuild.json").is_file():
        execute("install","-m","pip","install","-q","torch_geometric==2.8.0")
        execute("resources",HERE/"r_rebuild.py","resources")
        while not Path("/content/inputs.ok").exists():
            time.sleep(3)
        execute("cache",HERE/"r_rebuild.py","cache")
    assert not json.loads((OUT/"rebuild.json").read_text())["differences"]
    assert not Path("/content/queue.log").exists()
    import torch
    resume=WORK/"reference/resume.json"
    if resume.exists():
        import hashlib
        state=json.loads(resume.read_text())
        while not Path("/content/resume.ok").exists():
            time.sleep(3)
        label=f'{state["variant"]}_{state["seed"]}'
        with open("/content/resume/"+label+".pt","rb") as handle:
            assert hashlib.file_digest(handle,"sha256").hexdigest()==state["sha256"]
        assert state["precision"]=="fp16" and state["seed"]==0
        assert state["variant"] in ("ATT","CROWN")
        print("Verified",label,state["epoch"],state["step"],flush=True)
    else:
        assert Path("/content/deliveries/ATT_0.json").is_file()
        state=None
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    assert len(json.loads((OUT/"rebuild.json").read_text())["semantics"])==15
    env=dict(R_CORE_SEEDS="1",R_DIAG_SEEDS="0",R_PRECISION="fp16",
             R_EVAL_CACHE="1",R_SAVE_INTERVAL="1500")
    os.environ.update(env)
    (OUT/"choice.json").write_text(json.dumps(dict(device=torch.cuda.get_device_name(),
        independent_dropout=True,resume=state,settings=env,epoch=6,
        early_stopping_epoch=2),indent=2,allow_nan=False)+"\n")
    print("Ready for Plan 1",env,flush=True)
    while not Path("/content/plan1.ok").exists():
        time.sleep(3)
    execute("queue",HERE/"r_queue.py","start")


if __name__=="__main__":
    proceed()
