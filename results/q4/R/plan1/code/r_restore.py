"""Restore the sealed split and shared CROWN cache on a fresh VM without resampling.

Run on Colab only, after mounting the original package copies at /content/data
and placing the archive's preparation files under /content/crown_r_work/archive.
The frozen/crown directory contains only artifacts generated on our own VM.
"""
import csv
import json
from pathlib import Path
import shutil

from r_runner import adapt, sha, COMMIT
from r_resources import WORK, PUBLIC


def restore():
    source = json.loads((PUBLIC/"source.json").read_text())
    split = json.loads((PUBLIC/"split_manifest.json").read_text())
    cache = json.loads((PUBLIC/"cache.json").read_text())
    assert source["commit"] == split["commit"] == COMMIT
    assert source["entity_context_bypass"] and split["split_calls"] == 1
    assert sha(PUBLIC/"split_keys.csv") == split["author_map_sha256"]
    assert sha(PUBLIC/"split_manifest.json") == cache["split_sha256"]
    for table in (source["staged_sha256"], cache["files"]):
        assert all(sha(PUBLIC/"frozen/crown"/rel)==digest for rel,digest in table.items())
    root = WORK/"MIND-small"
    assert not root.exists() and not (WORK/"crown").exists()
    originals(root, split)
    shutil.copytree(PUBLIC/"frozen/crown", WORK/"crown")
    shutil.copyfile(PUBLIC/"source.json",WORK/"source.json")
    print("Restored the sealed split and cache. All file digests match.")


def originals(root,split):
    for name,digest in split["original_sha256"].items():
        src=Path("/content/data")/("MINDsmall_"+name)
        dest=root/"download"/name
        assert sha(src)==digest
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(src,dest)
        dest.chmod(0o444)
    with (PUBLIC/"split_keys.csv").open(newline="") as f:
        keys=list(csv.DictReader(f))
    for src,parts in (("train",("train","dev")),("dev",("test",))):
        with (root/"download"/src/"behaviors.tsv").open("rb") as handle:
            raw=[line for line in handle if line.strip()]
        for part in parts:
            target=root/part
            target.mkdir()
            shutil.copyfile(root/"download"/src/"news.tsv",target/"news.tsv")
            n=0
            with (target/"behaviors.tsv").open("xb") as f:
                for row in keys:
                    if row["split"]!=part:
                        continue
                    n+=1
                    assert row["source"]==src and int(row["author_row"])==n
                    i=int(row["source_row"])-1
                    line=raw[i]
                    assert line.partition(b"\t")[0].decode()==row["impression_id"]
                    f.write(adapt(line))
                    raw[i]=None
            assert n==split["counts"][part]
        assert all(line is None for line in raw)
    assert all(sha(root/name)==digest for name,digest in split["sha256"].items())


if __name__=="__main__":
    restore()
