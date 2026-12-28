"""Read-only audit of a downloaded Phase 2 archive. Uses only the Python standard library.

    python3 analysis/q4/r_verify.py results/q4/R

By default require five seeds per encoder. --reduced permits only a declared
three-seed R-bypass run. No upstream code, model unpickling or MIND input needed.
"""
import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
from collections import Counter


METRICS = ("auc", "mrr", "ndcg5", "ndcg10")
HISTORY = ("0", "1-5", "6-20", "21-49", "50", ">50 truncated")
PAPER = {"ATT": (.6736, .3236, .3601, .4208), "CROWN": (.6857, .3405, .3783, .4384),
         "CROWN-ATT": (.0121, .0169, .0182, .0176)}
PAIRS = [("CROWN", "ATT"), ("CROWN", "R-bypass"), ("R-bypass", "ATT")]
CONFIG = dict(dataset="mind", news_encoder="CROWN", batch_size=16, lr=.00005,
              early_stopping_epoch=5, epoch=16, dev_criterion="auc", world_size=1,
              weight_decay=0, gradient_clip_norm=4, dropout_rate=.2, alpha=.3,
              word_threshold=3, tokenizer="MIND", word_embedding_dim=300, negative_sample_num=4,
              max_title_length=32, max_abstract_length=128, max_history_num=50)
COMMIT = "d50aa15c4df65012d9ae9a265d5b13a75cc2b5d7"


def read(path):
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def sha(path):
    with path.open("rb") as f:
        digest = hashlib.sha256()
        for part in iter(lambda: f.read(1 << 20), b""):
            digest.update(part)
        return digest.hexdigest()


def close(value, expected, tol=1e-10):
    if expected is None:
        assert value in (None, ""), (value, expected)
    else:
        assert math.isfinite(float(value)) and abs(float(value) - expected) <= tol, (value, expected)


def verify_manifest(root):
    entries = read(root / "manifest.json")["artifacts"]
    for name, digest in entries.items():
        path = root / name
        assert path.resolve().is_relative_to(root.resolve()) and sha(path) == digest, name
    files = {p.relative_to(root).as_posix() for p in root.rglob("*")
             if p.is_file() and p.name != ".DS_Store"}
    missing = files - {"manifest.json", "verification.txt"} - set(entries)
    assert not missing, ("Files outside manifest", sorted(missing))
    assert (root / "crown_phase2.patch").stat().st_size > 0
    env = read(root / "env_and_patches.json")
    source = read(root / "source.json")
    assert env["source"] == source and source["commit"] == COMMIT
    assert source["patch_sha256"] == entries["crown_phase2.patch"]
    assert read(root / "paper.json") == {k: CONFIG[k] for k in ("batch_size", "lr", "early_stopping_epoch")}
    glove, resources = read(root / "glove.json"), read(root / "source_resources.json")
    assert env["glove"] == glove and env["resources"] == resources
    assert resources["commit"] == COMMIT
    assert source["entity_context_bypass"] == bool(resources.get("wikidata_unavailable"))
    assert glove["shape"] == [2196018, 300] and glove["all_finite"] and glove["torchtext"] == "0.15.2"
    assert glove["text_rows"] == 2196018 and glove["last_token"] == "<unk>"
    assert resources["zip_sha256"] == resources["published_sha256"]
    assert all(glove["fixture"][k] for k in ("exact_vectors", "exact_token_indices", "exact_mean"))
    assert glove["sample_max_abs_error"] == 0 and len(glove["sample_indices"]) >= 10
    assert glove["zip_crc_matches"] and resources["zip_crc_passed"]
    for field, key in (("archive_sha256", "zip_sha256"), ("text_sha256", "txt_sha256"),
                       ("text_crc32", "txt_crc32"), ("wheel_sha256", "torchtext_wheel_sha256")):
        assert glove[field] == resources[key]
    cache = read(root / "cache.json")
    assert cache["seed"] == 0 and cache["split_sha256"] == entries["split_manifest.json"]
    for path, digest in cache["files"].items():
        if path.endswith(".json"):
            assert digest == entries[path]
    for phase in ("dev", "test"):
        digest = hashlib.sha256()
        with gzip.open(root / f"{phase}_truth.txt.gz", "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                digest.update(block)
        assert cache["files"][f"{phase}/ref/truth-mind.txt"] == digest.hexdigest()
    print(f"PASS SHA-256 of {len(entries)} files, pinned upstream commit and archived patch")
    print("PASS GloVe load receipts, wheel and ZIP digests, shared vocabulary and truth hashes")
    return entries


def verify_split(root):
    split = read(root / "split_manifest.json")
    assert split["split_seed"] == 0 and split["disjoint"] and split["union_verified"]
    assert split["commit"] == COMMIT and split["split_calls"] == 1 and split["test_order_verified"]
    assert split["official_train"] == 156965
    for path, digest in split["original_sha256"].items():
        assert split["sha256"]["download/" + path] == digest
    train = split["stats"]["train"]
    assert split["skipped_positive_rows"] == train["positive_rows_no_negatives"]
    assert split["train_samples"] == train["clicks"] - split["skipped_positive_rows"]
    assert split["byte_exact_first_five"] and split["author_map_sha256"] == sha(root / "split_keys.csv")
    assert split["counts"] == dict(train=149116, dev=7849, test=73152)
    assert split["test_scorable"] == split["counts"]["test"]
    # Replay the exact two shuffles and sampling step on row numbers, independent of IDs.
    rng = random.Random(0)
    shuffled, indices = list(range(1, 156966)), list(range(156965))
    rng.shuffle(shuffled)
    rng.shuffle(indices)
    selected = set(rng.sample(indices, int(.95 * len(indices))))
    expected = {"train": [], "dev": [], "test": range(1, 73153)}
    for i, row in enumerate(shuffled):
        expected["train" if i in selected else "dev"].append(row)
    seen, ids, counts = set(), [], Counter()
    with (root / "split_keys.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            part, source, key = row["split"], row["source"], row["impression_id"]
            assert source == ("dev" if part == "test" else "train")
            assert key and (source, key) not in seen
            seen.add((source, key))
            i = counts[part]
            assert int(row["author_row"]) == i + 1
            assert int(row["source_row"]) == expected[part][i], (part, i + 1)
            counts[part] += 1
            if part == "test":
                ids.append(key)
    assert counts == split["counts"]
    print("PASS author order and unique source keys, seed 0, 149116 train + 7849 valid,",
          len(ids), "scorable test rows, byte-exact adapter recorded")
    return split, ids


def check_trace(rows, model, sizes):
    observed = {phase: set() for phase in ("train", "dev", "test")}
    classes = set()
    for row in rows:
        phase, b, c = row["phase"], row["B"], row["C"]
        assert 1 <= b <= 16 and c == (5 if phase == "train" else 1)
        assert row["training"] == (phase == "train")
        assert row["scores"] == [b, c] and row["user_output"] == [b, c, 900]
        lengths = row["valid_history_lengths"]
        assert len(lengths) == b and all(0 <= h <= 50 for h in lengths)
        candidate, history = row["news_calls"]
        for call, site, width in [(candidate, "candidate", c), (history, "history", 50)]:
            assert call["site"] == site and call["output"] == [b, width, 900]
            assert call["category_logits"][0] == b * width
            classes.add(call["category_logits"][1])
            close(call["weighted"], .3 * call["L_cat"], 1e-5)
        if phase == "train":
            train = row["trainer"]
            assert train["source"] == "history" and train["additions"] == 1 and train["shape"] == []
            close(train["auxiliary"], history["weighted"])
            close(train["total"], train["primary"] + train["auxiliary"], 1e-5)
        if model != "ATT":
            graph = row["graph"]
            assert graph["input"] == graph["output"] == [b, 66, 900]
            assert graph["edge_index"] == [2, b * 50]
            assert graph["source_range"] == [0, b - 1] and graph["target_range"] == [0, 49]
        else:
            assert "graph" not in row
        observed[phase].add(b)
    assert len(classes) == 1 and min(classes) > 1
    for phase, batches in observed.items():
        assert 16 in batches, (phase, batches)
        if sizes[phase] is not None:
            assert batches == {16, sizes[phase] % 16 or 16}, (phase, batches, sizes[phase])


def metrics_from_order(labels):
    # In rank order, compare every clicked/nonclicked reciprocal-rank pair.
    pos = [i for i, y in enumerate(labels, 1) if y]
    neg = [i for i, y in enumerate(labels, 1) if not y]
    assert pos and neg
    def dcg(positions, k):
        return sum(1 / math.log2(i + 1) for i in positions if i <= k)
    def ndcg(k):
        return dcg(pos, k) / dcg(range(1, len(pos) + 1), k)
    return dict(auc=sum(1/p > 1/n for p in pos for n in neg) / (len(pos) * len(neg)),
                mrr=statistics.fmean(1/i for i in pos), ndcg5=ndcg(5), ndcg10=ndcg(10))


def check_sample(records, impression, labels):
    scores, ranks, news = [], [], []
    for j in range(int(impression["candidates"])):
        row = next(records)
        assert row["source"] == "dev" and row["impression_id"] == impression["impression_id"]
        assert int(row["candidate_index"]) == j and row["news_id"]
        scores.append(float(row["score"]))
        ranks.append(int(row["rank"]))
        news.append(row["news_id"])
    assert all(map(math.isfinite, scores))
    order = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
    assert [ranks[j] for j in order] == list(range(1, len(scores)+1))
    if labels is not None:
        assert len(labels) == len(scores) and sum(labels) == int(impression["clicks"])
        for key, actual in metrics_from_order([labels[j] for j in order]).items():
            close(impression[key], actual)
    return news


def check_records(folder, ids, report, truth):
    totals = {name: Counter() for name in HISTORY}
    sample = []
    with gzip.open(folder / "per_impression.csv.gz", "rt", newline="") as f, \
            gzip.open(folder / "predictions.csv.gz", "rt", newline="") as p:
        records = csv.DictReader(p)
        for i, (key, row) in enumerate(zip(ids, csv.DictReader(f), strict=True), 1):
            assert row["source"] == "dev" and row["impression_id"] == key and int(row["author_row"]) == i
            h = int(row["history_length"])
            assert h >= 0 and int(row["valid_slots"]) == min(50, h)
            assert int(row["pad_slots"]) == max(0, 50 - h)
            group = HISTORY[sum(h > t for t in (0, 5, 20, 49, 50))]
            assert group == row["history_group"]
            stats = totals[group]
            stats["impressions"] += 1
            for field in ("candidates", "clicks", "valid_slots", "pad_slots"):
                stats[field] += int(row[field])
            assert 0 < int(row["clicks"]) < int(row["candidates"])
            for metric in METRICS:
                value = float(row[metric])
                assert 0 <= value <= 1
                stats[metric] += value
            if i <= 128:
                sample.append(check_sample(records, row, truth.get(i)))
    for group, stats in totals.items():
        stored = report["groups"][group]
        for field in ("impressions", "candidates", "clicks", "valid_slots", "pad_slots"):
            assert stored[field] == stats[field]
        for metric in METRICS:
            close(stored["metrics"][metric], stats[metric] / stats["impressions"] if stats["impressions"] else None)
    assert sum(t["candidates"] for t in totals.values()) == report["candidates"]
    for metric in METRICS:
        mean = sum(t[metric] for t in totals.values()) / len(ids)
        close(report["metrics"][metric], mean)
        close(report["author_metrics"][metric], mean)
    return sample


def check_fit(folder, model, seed, split, ids, truth, entries):
    config = read(folder / "config.json")["effective"]
    expected = dict(CONFIG, seed=seed, user_encoder="ATT" if model == "ATT" else "CROWN")
    for key, value in expected.items():
        assert config[key] == value, (folder, key, config[key], value)
    test = read(folder / "test.json")
    assert test["variant"] == model and test["seed"] == seed
    assert test["seconds"] > 0 and test["peak_cuda_bytes"] > 0
    assert (folder / "best.pt").stat().st_size > 0
    trail = read(folder / "trajectory.json")
    if "checkpoint_sha256" in trail:
        assert trail["checkpoint_sha256"] == entries[f"{model}/seed_{seed}/best.pt"]
    auc = trail["validation"]["auc"]
    assert 1 <= len(auc) <= 16
    for key in METRICS:
        seq = trail["validation"][key]
        assert len(seq) == len(auc) and all(0 <= v <= 1 for v in seq)
    best = 1
    for epoch, value in enumerate(auc, 1):
        assert epoch - best <= 5, (folder, "past patience")
        if value >= auc[best - 1]:
            best = epoch
    assert len(auc) == min(best + 5, 16), (folder, best, len(auc))
    assert best == test["best_epoch"] == trail["best_epoch"]
    report = read(folder / "verification.json")
    assert report["all_ranks_verified"] and report["max_abs_error"] <= 1e-10
    assert report["impressions"] == report["scorable"] == len(ids)
    for file in ("per_impression.csv.gz", "predictions.csv.gz"):
        assert report["sha256"][file] == entries[f"{model}/seed_{seed}/{file}"]
    for key in METRICS:
        close(test["metrics"][key], report["metrics"][key])
    sizes = dict(train=split["train_samples"], dev=split["dev_candidates"], test=report["candidates"])
    assert split["test_candidates"] == sizes["test"]
    assert split["sha256"]["test/behaviors.tsv"] == report["test_behaviors_sha256"]
    traces = [json.loads(line) for line in (folder / "runtime.jsonl").read_text().splitlines()]
    check_trace(traces, model, sizes)
    sample = check_records(folder, ids, report, truth)
    print(f"PASS {model} seed {seed}: epoch {best}/{len(auc)}, test nDCG@10 {test['metrics']['ndcg10']:.8f}, "
          f"max independent error {report['max_abs_error']:.2g}")
    return test, report, sample, traces


def table_index(root, filename, keys, mirror=None):
    with (root / filename).open(newline="") as f:
        rows = list(csv.DictReader(f))
    if mirror is not None:
        # The JSON and CSV exports must contain the same values, including blanks.
        for row, json_row in zip(rows, mirror, strict=True):
            assert row.keys() == json_row.keys(), filename
            for field, value in json_row.items():
                if isinstance(value, str):
                    assert row[field] == value
                else:
                    close(row[field], value)
    index = {tuple(row[k] for k in keys): row for row in rows}
    assert len(index) == len(rows), ("duplicate table key", filename)
    return index


def verify_tables(root, runs, seeds, reference):
    summary = read(root / "summary_table_a.json")
    assert summary["test_impressions"] == reference["impressions"]
    assert summary["test_candidates"] == reference["candidates"]
    by_seed = table_index(root, "per_seed_metrics.csv", ("model", "seed"), summary["per_seed"])
    deltas = table_index(root, "paired_deltas.csv", ("comparison", "seed"), summary["paired_deltas"])
    table = table_index(root, "summary_table_a.csv", ("model_or_contrast", "metric"), summary["rows"])
    history = table_index(root, "history_length_diagnostic.csv", ("model_or_contrast", "history_group"))
    assert len(by_seed) == len(runs) and len(deltas) == 5 + 2 * len(seeds["R-bypass"])
    assert len(table) == 6 * len(METRICS) and len(history) == 6 * len(HISTORY)
    for (name, seed), (test, report) in runs.items():
        row = by_seed[name, str(seed)]
        for key in METRICS:
            close(row[key], test["metrics"][key])
        for key in ("best_epoch", "seconds", "peak_cuda_bytes"):
            close(row[key], test[key])
        for key in ("impressions", "candidates", "max_abs_error"):
            close(row[key], report[key])

    def value(model, seed, metric, group):
        test, report = runs[model, seed]
        container = test if group is None else report["groups"][group]
        return container["metrics"][metric]

    primary = summary["primary"]
    for a, b in [(m, None) for m in seeds] + PAIRS:
        name = a if b is None else f"{a}-{b}"
        paired = [s for s in seeds[a] if not b or s in seeds[b]]
        for group in (None, *HISTORY):
            if group is not None:
                row = history[name, group]
                support = reference["groups"][group]
                for field in ("impressions", "candidates", "clicks", "readers", "pad_slots", "valid_slots"):
                    close(row[field], support[field])
                n = support["impressions"]
                close(row["mean_pad_slots"], support["pad_slots"] / n if n else None)
                close(row["seeds"], len(paired))
                if not n:
                    for key in METRICS:
                        close(row[key], None)
                        close(row[key + "_sample_std"], None)
                    continue
            for j, key in enumerate(METRICS):
                values = [value(a, s, key, group) - (value(b, s, key, group) if b else 0) for s in paired]
                mean = math.fsum(values) / len(values)
                sd = math.sqrt(math.fsum((v - mean) ** 2 for v in values) / (len(values) - 1))
                if group is not None:
                    close(row[key], mean)
                    close(row[key + "_sample_std"], sd)
                    continue
                row = table[name, key]
                paper = PAPER[name][j] if name in PAPER else None
                close(row["seeds"], len(paired))
                close(row["paper"], paper)
                close(row["repro_minus_paper"], mean - paper if paper is not None else None)
                close(row["mean"], mean)
                close(row["sample_std"], sd)
                positive = sum(v > 0 for v in values)
                close(row["positive_seeds"], positive if b else None)
                for s, result in zip(paired, values, strict=True):
                    close(row[f"seed_{s}"], result)
                    if b:
                        close(deltas[name, str(s)][key], result)
                for s in set(range(5)) - set(paired):
                    close(row[f"seed_{s}"], None)
                if (name, key) == ("CROWN-ATT", "ndcg10"):
                    close(primary["d_bar"], mean)
                    close(primary["d_bar_minus_0_0176"], mean - .0176)
                    assert primary["direction_reproduced"] == (mean > 0)
                    assert primary["positive_seeds"] == positive
                    for reported, actual in zip(primary["per_seed"], values, strict=True):
                        close(reported, actual)
    print("PASS all four metrics, Table A, paired deltas, sample standard deviations, six history bins")
    print("Hybrid minus ATT, nDCG@10", json.dumps(primary, sort_keys=True))


def verify(root, reduced=False):
    if not __debug__:
        raise RuntimeError("Validation requires assertions. Remove -O or PYTHONOPTIMIZE.")
    root = Path(root)
    entries = verify_manifest(root)
    split, ids = verify_split(root)
    with gzip.open(root / "test_truth.txt.gz", "rt") as f:
        truth = {}
        for i, line in enumerate(f, 1):
            key, labels = line.split(maxsplit=1)
            assert int(key) == i
            if i <= 128:
                truth[i] = json.loads(labels)
        assert i == len(ids)
    seeds = {m: range(5) for m in ("ATT", "CROWN", "R-bypass")}
    if reduced and not (root / "R-bypass/seed_3").exists():
        seeds["R-bypass"] = range(3)
    runs = {}
    reference = first_sample = None
    hooks = Counter()
    for model, required in seeds.items():
        assert {p.name for p in (root / model).glob("seed_*")} == {f"seed_{s}" for s in required}
        for seed in required:
            folder = root / model / f"seed_{seed}"
            test, report, sample, traces = check_fit(folder, model, seed, split, ids, truth, entries)
            if reference is None:
                reference, first_sample = report, sample
            assert sample == first_sample, ("unpaired candidate order", folder)
            for k in ("impressions", "candidates", "readers", "test_behaviors_sha256"):
                assert report[k] == reference[k]
            for group in HISTORY:
                for field, v in reference["groups"][group].items():
                    if field != "metrics":
                        assert report["groups"][group][field] == v
            runs[model, seed] = test, report
            for row in traces:
                hooks[json.dumps(dict(row, variant=model, seed=seed), sort_keys=True)] += 1
    with (root / "runtime_hooks.jsonl").open() as f:
        combined = Counter(json.dumps(json.loads(line), sort_keys=True) for line in f)
    assert hooks == combined, "Combined runtime traces differ from run folders"
    print("PASS paired test keys, history support, observed shapes, auxiliary loss and edge bounds")
    print("PASS stable ranks and label-based metric reconstruction on first 128 impressions per fit")
    verify_tables(root, runs, seeds, reference)
    print(f"PASS {len(runs)} runs, {len(ids)} test impressions, {reference['candidates']} candidates per fit")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=Path("results/q4/R"))
    parser.add_argument("--reduced", action="store_true", help="Permit three seeds for R-bypass")
    args = parser.parse_args()
    verify(args.root, args.reduced)
