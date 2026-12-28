"""Phase 2 preparation. The split guard is durable even if corpus caching is retried."""
from pathlib import Path
from collections import Counter
import difflib
import gzip
import json
import os
import random
import shutil
import sys
import subprocess
import time
import torch

from r_resources import WORK, PUBLIC
from r_runner import (stage, sha, save, verify_splits, pinned_workdir, config_for, COMMIT)
from r_synthetic import environment

ROOT = WORK / "MIND-small"
CODE = WORK / "crown"


def patch_code():
    wiki = WORK / "wikidata-graph.tsv"
    info = json.loads((PUBLIC/"source_resources.json").read_text())
    assert wiki.is_file() or info.get("wikidata_unavailable")
    ref = WORK / "upstream"
    meta = stage(WORK, ref, bypass=not wiki.is_file())
    corpus = CODE / "corpus.py"
    src = corpus.read_text()
    assert src.count("from torchtext.vocab import GloVe") == 1
    corpus.write_text(src.replace("from torchtext.vocab import GloVe", "from r_glove import GloVe"))
    # Observe unrounded test logits before the author's stable rank conversion.
    util = CODE / "util.py"
    src = util.read_text()
    anchor = "    scores = scores.tolist()"
    assert src.count(anchor) == 1
    util.write_text(src.replace(anchor, """    if mode == 'test' and os.environ.get('R_SCORE_PATH'):
        import numpy as np
        np.save(os.environ['R_SCORE_PATH'], scores.detach().cpu().numpy(), allow_pickle=False)
""" + anchor))
    diff = []
    for name, digest in meta["upstream_sha256"].items():
        assert sha(ref / name) == digest
        diff.extend(difflib.unified_diff((ref/name).read_text().splitlines(True),
                                         (CODE/name).read_text().splitlines(True),
                                         "a/"+name, "b/"+name))
    final = PUBLIC / "crown_phase2.patch"
    final.write_text("".join(diff))
    meta.update(patch_sha256=sha(final), staged_sha256={s: sha(CODE/s) for s in meta["staged_sha256"]})
    save(WORK/"source.json", meta)
    save(PUBLIC/"source.json", meta)
    shutil.copyfile(CODE/"paper.json", PUBLIC/"paper.json")
    return meta


def inspect_records(mode):
    counts = Counter()
    with (ROOT / mode / "behaviors.tsv").open("rb") as fh:
        for line in fh:
            key, reader, date, hist, candidates, empty = line.rstrip(b"\r\n").split(b"\t")
            assert empty == b""
            labels = [int(t.rsplit(b"-", 1)[1]) for t in candidates.split()]
            assert labels and set(labels) <= {0, 1}
            k = sum(labels)
            counts.update(rows=1, candidates=len(labels), clicks=k, scorable=int(0 < k < len(labels)),
                          zero_click=int(k == 0), positive_rows_no_negatives=k if k == len(labels) else 0,
                          empty_history=int(not hist), histories_over_50=int(len(hist.split()) > 50))
    return dict(counts)


def split():
    assert not ROOT.exists() and not (PUBLIC/"split_manifest.json").exists()
    meta = patch_code()
    source_hashes = {}
    for source in ("train", "dev"):
        src = Path("/content/data") / ("MINDsmall_"+source)
        dest = ROOT / "download" / source
        dest.mkdir(parents=True)
        for p in sorted(src.iterdir()):
            if not p.is_file() or p.name.startswith("."):
                continue
            copy = dest / p.name
            shutil.copyfile(p, copy)
            copy.chmod(0o444)
            assert sha(p) == sha(copy)
            source_hashes[source+"/"+p.name] = sha(copy)
    wiki = WORK/"wikidata-graph.tsv"
    if wiki.exists():
        dest = ROOT/"download/wikidata-graph"
        dest.mkdir()
        shutil.copyfile(wiki, dest/wiki.name)
    with pinned_workdir(WORK):
        import prepare_dataset
        with (WORK/"split.started").open("x") as flag:
            flag.write(str(time.time()))
        random.seed(0)
        prepare_dataset.preprocess_MIND_small()
        # Each original (package, ID) is removed exactly once. Test order must match.
        counts = verify_splits(ROOT, WORK)
        if wiki.exists():
            prepare_dataset.generate_knowledge_entity_embedding("small")
    mapping = PUBLIC/"split_keys.csv"
    shutil.copyfile(WORK/"split_keys.csv", mapping)
    stats = {k: inspect_records(k) for k in ("train", "dev", "test")}
    assert counts == {k: stats[k]["rows"] for k in stats}
    assert counts["train"] + counts["dev"] == 156965 and counts["test"] == 73152
    assert all(stats[k]["scorable"] == counts[k] for k in ("dev", "test"))
    train = stats["train"]
    manifest = dict(commit=COMMIT, counts=counts, split_seed=0, split_calls=1,
                    disjoint=True, union_verified=True, official_train=156965,
                    byte_exact_first_five=True, test_order_verified=True,
                    original_sha256=source_hashes, author_map_sha256=sha(mapping),
                    author_map="split_keys.csv", author_row_base=1, stats=stats,
                    test_scorable=stats["test"]["scorable"], test_candidates=stats["test"]["candidates"],
                    dev_candidates=stats["dev"]["candidates"],
                    train_samples=train["clicks"]-train["positive_rows_no_negatives"],
                    skipped_positive_rows=train["positive_rows_no_negatives"],
                    sha256={str(p.relative_to(ROOT)): sha(p) for p in sorted(ROOT.rglob("*")) if p.is_file()})
    save(PUBLIC/"split_manifest.json", manifest)
    print("Split verified", counts, stats, flush=True)


def cache():
    receipt = json.loads((PUBLIC/"split_manifest.json").read_text())
    assert not (PUBLIC/"cache.json").exists()
    assert all(sha(ROOT / f) == digest for f, digest in receipt["sha256"].items())
    env = environment("cuda")
    with pinned_workdir(WORK):
        from corpus import Corpus
        config = config_for("ATT", 0)
        assert (config.tokenizer,config.word_threshold,config.max_title_length,config.max_abstract_length,
                config.word_embedding_dim) == ("MIND",3,32,128,300)
        Corpus.preprocess(config)
        files = []
        for pattern in ("*.json", "*.pkl", "*.pkl.gz", "*/ref/truth-mind.txt"):
            files.extend(CODE.glob(pattern))
        hashes = {str(p.relative_to(CODE)):sha(p) for p in sorted(files)}
        for phase in ("dev","test"):
            with (CODE/phase/"ref/truth-mind.txt").open("rb") as src, gzip.open(PUBLIC/(phase+"_truth.txt.gz"), "wb") as dst:
                shutil.copyfileobj(src,dst)
        for p in files:
            if p.suffix == ".json" and p.name != "paper.json":
                shutil.copy(p, PUBLIC / p.name)
        save(PUBLIC/"cache.json", dict(seed=0, files=hashes, split_sha256=sha(PUBLIC/"split_manifest.json"),
                                      config=config.attribute_dict))
    (PUBLIC/"requirements.lock").write_bytes(subprocess.check_output([sys.executable,"-m","pip","freeze"]))
    save(PUBLIC/"env_and_patches.json", dict(environment=env,
            upstream_readme=dict(python="3.10.16",torch="2.0.1",torchtext="0.15.2"),
            source=json.loads((PUBLIC/"source.json").read_text()),
            glove=json.loads((PUBLIC/"glove.json").read_text()),
            resources=json.loads((PUBLIC/"source_resources.json").read_text()),
            diagnostic="Only R-bypass replaces GraphSAGE output by its 66-slot input via a forward hook.",
            text="Author tokenizer, thresholds and word counting unchanged. Initial table shared across all seeds.",
            monitoring="Trainer records auxiliary loss before backward. Test scores saved before sorting."))
    print("Corpus cached",len(hashes),flush=True)


if __name__ == "__main__":
    assert torch.cuda.is_available() and __debug__
    {"split":split,"cache":cache}[sys.argv[1]]()
