"""Rebuild typed cache values on a fresh VM. Never rerun the author's random split."""
import json
from pathlib import Path
import shutil
import sys
import time

from r_resources import WORK, PUBLIC, resources
from r_runner import sha, save, COMMIT
from r_prepare import patch_code, cache
from r_restore import originals


def rebuild():
    from r_fingerprint import fingerprint
    ref=WORK/"reference"
    for name in ("split_manifest.json","split_keys.csv"):
        shutil.copyfile(ref/name,PUBLIC/name)
    split=json.loads((PUBLIC/"split_manifest.json").read_text())
    initial=json.loads((ref/"cache.json").read_text())
    assert sha(PUBLIC/"split_manifest.json")==initial["split_sha256"]
    assert sha(PUBLIC/"split_keys.csv")==split["author_map_sha256"]
    assert split["split_calls"]==1 and split["commit"]==COMMIT
    if not (WORK/"crown").exists():
        patch_code()
    assert sha(PUBLIC/"source.json")==sha(ref/"source.json")
    root=WORK/"MIND-small"
    if not root.exists():
        originals(root,split)
    if not (PUBLIC/"cache.json").exists():
        cache()
    current=json.loads((PUBLIC/"cache.json").read_text())
    assert current["config"]==initial["config"] and current["split_sha256"]==initial["split_sha256"]
    actual=fingerprint(WORK/"crown",current["files"])
    expected=json.loads((ref/"semantic_sha256.json").read_text())
    differences=[name for name in expected if actual.get(name)!=expected[name]]
    receipt=dict(commit=COMMIT,split_sha256=current["split_sha256"],reference_sha256=sha(ref/"cache.json"),
                 rebuilt_sha256=sha(PUBLIC/"cache.json"),semantics=actual,differences=differences,
                 extra_split_calls=0)
    save(PUBLIC/"rebuild.json",receipt)
    assert actual==expected, differences
    print("All rebuilt tensor, graph, vocabulary and truth values match the sealed cache",flush=True)


if __name__=="__main__":
    if sys.argv[1]=="resources":
        resources()
    else:
        rebuild()
