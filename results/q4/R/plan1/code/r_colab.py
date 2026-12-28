"""Host-side commands for the dedicated Phase 2 VM. Only pass its own session ID."""
from pathlib import Path
import hashlib
import json
import shutil
import subprocess
import tarfile
import time

OUT = Path("results/q4/R")
CODE = Path(__file__).resolve().parent


def cli(session, action, *args, **kwargs):
    return subprocess.run(["colab", action, "-s", session, *map(str,args)], check=True, **kwargs)


def remote(session, code, timeout=600):
    cli(session, "exec", "--timeout", timeout, input="""
import os,sys,subprocess,tarfile,json,time,hashlib
from pathlib import Path
os.chdir("/content")
rwork=Path("/content/crown_r_work")
archive=rwork/"archive"
env=dict(os.environ,OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1")
def spawn(name, args):
    with open(name+".log","xb") as dest:
        p=subprocess.Popen([sys.executable,"-u",*args],env=env,stdout=dest,stderr=subprocess.STDOUT,start_new_session=True)
    globals()["job_"+name]=p
    print("Started", name, p.pid,flush=True)
def unpack(name):
    with tarfile.open(name+".tgz") as arc:
        arc.extractall(filter="data")
""" + code, text=True)


def upload(session, file):
    cli(session, "upload", file, "/content/"+Path(file).name)


def send_code(session, tmp):
    with tarfile.open(tmp/"code.tgz","w:gz") as z:
        for p in sorted(CODE.glob("r_*.py")) + [CODE/"paper.json"]:
            z.add(p,arcname="runner/"+p.name)
    upload(session,tmp/"code.tgz")
    remote(session,'unpack("code")')


def status(session,name,wait=0):
    assert name.isidentifier()
    remote(session,f"""
p=globals()["job_{name}"]
end=time.monotonic()+{wait}
while p.poll() is None and time.monotonic()<end:
    time.sleep(min(20,max(0,end-time.monotonic())))
    print(Path("{name}.log").read_text(errors="replace")[-250:],flush=True)
print("{name}",p.poll(),Path("{name}.log").read_text(errors="replace")[-2000:])
""",timeout=wait+120)


def read_remote(session, tmp, name, destination=None, attempts=4):
    """Download via file service rather than the long-running kernel websocket."""
    path = destination or tmp / Path(name).name
    pending = path.with_suffix(path.suffix+".download")
    for retry in range(attempts):
        try:
            pending.unlink(missing_ok=True)
            cli(session,"download","/content/"+name,pending,capture_output=True,timeout=300)
            assert pending.exists() and pending.stat().st_size
            pending.replace(path)
            return path
        except (subprocess.SubprocessError, AssertionError):
            if retry+1==attempts:
                raise
            time.sleep(5)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def receive(session, tmp, label, out=OUT):
    receipt=read_remote(session,tmp,f"deliveries/{label}.json")
    info=json.loads(receipt.read_text())
    assert info["label"]==label and info["parts"]
    bundle=tmp/(label+".tgz")
    with bundle.open("wb") as result:
        for n,(name,digest) in enumerate(info["parts"].items()):
            assert name==f"{label}_{n:03d}.bin"
            file=tmp/name
            if not file.is_file() or sha(file)!=digest:
                read_remote(session,tmp,"deliveries/"+name)
            assert sha(file)==digest
            with file.open("rb") as src:
                shutil.copyfileobj(src,result)
    out.mkdir(parents=True,exist_ok=True)
    with tarfile.open(bundle) as archive:
        archive.extractall(out,filter="data")
    if label=="preparation":
        assert sha(out/"split_keys.csv")==json.loads((out/"split_manifest.json").read_text())["author_map_sha256"]
    elif label=="frozen":
        for file, field in [("cache.json","files"),("source.json","staged_sha256")]:
            hashes=json.loads((out/file).read_text())[field]
            assert all(sha(out/"frozen/crown"/p)==digest for p,digest in hashes.items())
    else:
        model,seed=label.rsplit("_",1)
        folder=out/model/("seed_"+seed)
        check=json.loads((folder/"verification.json").read_text())
        assert check["all_ranks_verified"] and check["max_abs_error"]<=1e-10
        for file,digest in check["sha256"].items():
            assert sha(folder/file)==digest
        assert sha(folder/"best.pt")==json.loads((folder/"trajectory.json").read_text())["checkpoint_sha256"]
        print(label,json.loads((folder/"test.json").read_text()),flush=True)
    (out/"transfer").mkdir(exist_ok=True)
    shutil.copy(receipt,out/"transfer"/receipt.name)
    print("Synced",label,time.strftime("%F %T"),flush=True)
    bundle.unlink()
    for name in info["parts"]:
        (tmp/name).unlink()


def watch(session,tmp,out=OUT,core=1,diag=0):
    assert (core,diag)==(1,0)
    labels=["ATT_0","CROWN_0"]
    previous=None
    while True:
        status=json.loads(read_remote(session,tmp,"deliveries/progress.json",attempts=20 if previous is None else 4).read_text())
        if previous!=status:
            print(status,flush=True)
            previous=status
        count=labels.index(status["label"]) if status["state"]!="done" else len(labels)
        for label in labels[:count]:
            if not (out/"transfer"/(label+".json")).is_file():
                receive(session,tmp,label,out)
        if status["state"]=="done":
            break
        if status["state"]=="error":
            raise RuntimeError(status)
        time.sleep(25)


def snapshot(session, tmp, label, target):
    """Mirror just the newest committed Adam snapshot, without discarding the previous one on failure."""
    record = read_remote(session, tmp, f"recovery/{label}/latest.json", tmp/f"{label}_latest.json", attempts=1)
    info = json.loads(record.read_text())
    assert label == f'{info["variant"]}_{info["seed"]}'
    assert info["name"] == f'e{info["epoch"]:02d}_s{info["step"]:05d}.pt'
    target.mkdir(parents=True, exist_ok=True)
    meta = target / (label+".json")
    path = target / (label+".pt")
    if meta.exists() and json.loads(meta.read_text()) == info and path.exists() and sha(path)==info["sha256"]:
        return info
    pending=target/(label+".new")
    read_remote(session, tmp, f'recovery/{label}/{info["name"]}', pending, attempts=2)
    assert pending.stat().st_size==info["bytes"] and sha(pending)==info["sha256"]
    pending.replace(path)
    pending_meta=meta.with_suffix(".json.new")
    shutil.copyfile(record,pending_meta)
    pending_meta.replace(meta)
    with (target/"plan1_snapshots.jsonl").open("a") as f:
        print(json.dumps(dict(session=session,synced_utc_seconds=time.time(),**info)),file=f)
    print("Synced Adam snapshot",info,flush=True)
    return info


def watch_snapshots(session,tmp,target):
    """Run alongside watch() during long single-GPU runs."""
    while True:
        progress=json.loads(read_remote(session,tmp,"deliveries/progress.json",tmp/"recovery_progress.json",attempts=20).read_text())
        if progress["state"]!="running":
            return
        label=progress["label"]
        try:
            snapshot(session,tmp,label,target)
        except (subprocess.SubprocessError, AssertionError) as e:
            if time.time()-progress["t0"] > 180:
                print(label,"snapshot not available",str(e),flush=True)
        time.sleep(60)


def send_parts(session,tmp,filename,mb=12):
    """Upload verified parts to handle slow connections, avoiding a single large JSON PUT."""
    from concurrent.futures import ThreadPoolExecutor
    file=tmp/filename
    parts={}
    with file.open("rb") as f:
        while block:=f.read(mb<<20):
            name=filename+".part%03d"%len(parts)
            (tmp/name).write_bytes(block)
            parts[name]=hashlib.sha256(block).hexdigest()
    def send(name):
        for attempt in range(3):
            try:
                cli(session,"upload",tmp/name,"/content/"+name,capture_output=True,timeout=240)
                print("Uploaded",name,flush=True)
                return
            except subprocess.SubprocessError:
                if attempt==2:
                    raise
                time.sleep(4)
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(send,parts))
    remote(session,f"""
parts={parts!r}
dest=Path({filename!r})
with dest.with_suffix('.joining').open("wb") as stream:
    for part,expected in parts.items():
        chunk=Path(part).read_bytes()
        assert hashlib.sha256(chunk).hexdigest()==expected
        stream.write(chunk)
with dest.with_suffix('.joining').open("rb") as stream:
    assert hashlib.file_digest(stream,'sha256').hexdigest()=={sha(file)!r}
dest.with_suffix('.joining').replace(dest)
print("Verified",dest,dest.stat().st_size)
""")


def launch_rebuild(session,tmp,resume=None):
    """No vector or graph uploads. Start the official mirror download while sending original inputs."""
    with tarfile.open(tmp/"small.tgz","w:gz") as z:
        for p in sorted(CODE.glob("r_*.py"))+[CODE/"paper.json"]:
            z.add(p,arcname="runner/"+p.name)
        for name in ("split_keys.csv","split_manifest.json","source.json","cache.json","semantic_sha256.json"):
            z.add(OUT/name,arcname="crown_r_work/reference/"+name)
        if resume:
            z.add(OUT/"recovery"/(resume+".json"),arcname="crown_r_work/reference/resume.json")
        for ticket in sorted((OUT/"transfer").glob("*_0.json")):
            model,seed=ticket.stem.rsplit("_",1)
            assert model in ("ATT","CROWN")
            assert (OUT/model/("seed_"+seed)/"verification.json").exists()
            z.add(ticket,arcname="deliveries/"+ticket.name)
    upload(session,tmp/"small.tgz")
    remote(session, """
assert not rwork.exists()
unpack("small")
spawn("proceed",["runner/r_proceed.py"])
""")
    send_inputs(session,tmp)
    if resume:
        send_resume(session,tmp,resume)


def send_inputs(session,tmp):
    with tarfile.open(tmp/"mind.tgz") as z:
        split=json.loads((OUT/"split_manifest.json").read_text())
        for name,h in split["original_sha256"].items():
            f=z.extractfile("data/MINDsmall_"+name)
            assert hashlib.file_digest(f,"sha256").hexdigest()==h
    upload(session,tmp/"mind.tgz")
    remote(session,f"""
with open("mind.tgz","rb") as f:
    assert hashlib.file_digest(f,"sha256").hexdigest()=={sha(tmp/"mind.tgz")!r}
unpack("mind")
Path("inputs.ok").touch()
print(Path("proceed.log").read_text()[-500:])
""")

def send_resume(session,tmp,label):
    info=json.loads((OUT/"recovery"/(label+".json")).read_text())
    path=OUT/"recovery"/(label+".pt")
    assert sha(path)==info["sha256"] and info["precision"]=="fp16"
    shutil.copyfile(path,tmp/path.name)
    send_parts(session,tmp,path.name,mb=16)
    remote(session,f"""
Path("resume").mkdir(exist_ok=True)
Path("{path.name}").replace("resume/{path.name}")
Path("resume.ok").touch()
print("Ready",Path("resume/{path.name}").stat().st_size)
""")
