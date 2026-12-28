"""Remote sequential queue. Publish checksummed chunks only after each subprocess exits."""
from pathlib import Path
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time

HERE = Path(__file__).resolve().parent
WORK = Path("/content/crown_r_work")
ROOT = WORK/"archive"
TRANSFER = Path("/content/deliveries")
CHUNK_SIZE = 48 * (1 << 20)


def receipt(path,obj):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)


def package(label, folder):
    TRANSFER.mkdir(exist_ok=True)
    packed = TRANSFER / (label+".tgz")
    with tarfile.open(packed,"w:gz",compresslevel=1) as arc:
        arc.add(folder,arcname=folder.relative_to(ROOT).as_posix())
    parts = {}
    with packed.open("rb") as src:
        while block:=src.read(CHUNK_SIZE):
            name=f"{label}_{len(parts):03d}.bin"
            (TRANSFER/name).write_bytes(block)
            parts[name]=hashlib.sha256(block).hexdigest()
    packed.unlink()
    receipt(TRANSFER/(label+".json"),dict(label=label,parts=parts,completed=time.time()))
    print("Published",label,len(parts),flush=True)


def run():
    assert (os.environ["R_CORE_SEEDS"],os.environ["R_DIAG_SEEDS"])==("1","0")
    assert (ROOT/"cache.json").exists() and (ROOT/"env_and_patches.json").exists()
    assert not json.loads((ROOT/"rebuild.json").read_text())["differences"]
    TRANSFER.mkdir(exist_ok=True)
    seed=0
    for model in ("ATT","CROWN"):
        folder=ROOT/model/f"seed_{seed}"
        label=f"{model}_{seed}"
        if (TRANSFER/(label+".json")).is_file():
            continue
        assert not folder.exists(), f"Incomplete existing run {folder}"
        log=WORK/(label+".log")
        receipt(TRANSFER/"progress.json",dict(state="running",label=label,t0=time.time()))
        with log.open("xb") as f:
            result=subprocess.run([sys.executable,"-u",str(HERE/"r_fit.py"),model,str(seed)],
                                  stdout=f,stderr=subprocess.STDOUT)
        if result.returncode:
            receipt(TRANSFER/"progress.json",dict(state="error",label=label,code=result.returncode,
                                                 log=log.read_text(errors="replace")[-3500:]))
            result.check_returncode()
        shutil.copyfile(log,folder/"train.log")
        package(label,folder)
    receipt(TRANSFER/"progress.json",dict(state="done",finished=time.time()))


if __name__=="__main__":
    run()
