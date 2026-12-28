"""Plan 1 only: ATT and CROWN, paired seed 0, full MIND-small dev.

python -B results/q4/R/plan1/code/plan1_analysis.py results/q4/R \
    --data data/MINDsmall_dev/behaviors.tsv

Requires Python 3.10+ and NumPy 1.22+. Reads completed, independently
verified run outputs. No prediction or fitting is performed.
"""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


METRICS = ("auc", "mrr", "ndcg5", "ndcg10")
MODELS = ("ATT", "CROWN")
PAPER = {
    "ATT": (0.6736, 0.3236, 0.3601, 0.4208),
    "CROWN": (0.6857, 0.3405, 0.3783, 0.4384),
    "CROWN-ATT": (0.0121, 0.0169, 0.0182, 0.0176),
}
HISTORY = ("0", "1-5", "6-20", "21-49", "50", ">50")
SEED = 20261226
DRAWS = 10_000
TOL = 1e-10


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_dev(path, split):
    """Reconstruct reader mapping only from the verified original 5-column file."""
    require(sha256(path) == split["original_sha256"]["dev/behaviors.tsv"],
            "The input is not the frozen official dev file")
    ids, users, lengths, counts, clicks = [], [], [], [], []
    with path.open(encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            key, uid, _, history, candidates = line.rstrip("\r\n").split("\t")
            items = candidates.split()
            k = sum(token.endswith("-1") for token in items)
            require(key and uid and 0 < k < len(items), f"Invalid test row {i}")
            ids.append(key)
            users.append(uid)
            lengths.append(len(history.split()))
            counts.append(len(items))
            clicks.append(k)
    require(len(ids) == len(set(ids)) == split["counts"]["test"] == split["test_scorable"],
            "Duplicate or incomplete test keys")
    require(sum(counts) == split["test_candidates"], "Candidate total differs from split")
    readers, clusters = np.unique(users, return_inverse=True)
    return dict(ids=ids, clusters=clusters.reshape(-1), users=len(readers),
                h=np.array(lengths), n=np.array(counts), k=np.array(clicks))


def read_run(root, name, dev, split):
    folder = root / name / "seed_0"
    test = load(folder / "test.json")
    check = load(folder / "verification.json")
    path = folder / "per_impression.csv.gz"
    require(test["variant"] == name and test["seed"] == 0, f"Wrong model or seed in {folder}")
    require(1 <= test["best_epoch"] <= test["epochs"] <= 6, f"Invalid epochs for {name}")
    require(check["all_ranks_verified"] and check["max_abs_error"] <= TOL,
            f"Rank or metric verification failed for {name}")
    require(check["test_behaviors_sha256"] == split["sha256"]["test/behaviors.tsv"],
            f"Wrong adapted test file for {name}")
    require(check["impressions"] == check["scorable"] == len(dev["ids"])
            and check["readers"] == dev["users"] and check["candidates"] == split["test_candidates"],
            f"Wrong test support for {name}")
    require(sha256(path) == check["sha256"][path.name], f"Corrupt per-impression file for {name}")

    scores = np.empty((len(dev["ids"]), len(METRICS)), dtype=np.float64)
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        for i, (key, row) in enumerate(zip(dev["ids"], csv.DictReader(f), strict=True)):
            h = dev["h"][i]
            require(row["source"] == "dev" and row["impression_id"] == key
                    and int(row["author_row"]) == i + 1, f"Wrong test key at {name} row {i+1}")
            require(int(row["history_length"]) == h and int(row["valid_slots"]) == min(h, 50)
                    and int(row["pad_slots"]) == max(50-h, 0) and int(row["candidates"]) == dev["n"][i]
                    and int(row["clicks"]) == dev["k"][i], f"Wrong metadata at {name} row {i+1}")
            scores[i] = [float(row[k]) for k in METRICS]
    require(np.all((scores >= 0) & (scores <= 1)), f"Invalid per-impression scores for {name}")
    means = scores.mean(axis=0)
    for source in (test["metrics"], check["metrics"], check["author_metrics"]):
        reference = [source[k] for k in METRICS]
        require(np.allclose(means, reference, atol=TOL, rtol=0), f"Inconsistent {name} test means")
    return scores, dict(model=name, seed=0, best_epoch=test["best_epoch"],
                        total_epochs=test["epochs"], metrics={k: test["metrics"][k] for k in METRICS},
                        per_impression_sha256=check["sha256"][path.name])


def bootstrap(clusters, differences):
    """Draw G readers with replacement. A selected reader contributes every impression.

    Aggregate differences and counts per reader first. The denominator in
    each replicate is the drawn total number of impressions, not fixed at N.
    """
    counts = np.bincount(clusters)
    g = len(counts)
    totals = np.zeros((g, 1 + differences.shape[1]), dtype=np.float64)
    totals[:, 0] = counts
    np.add.at(totals[:, 1:], clusters, differences)
    rng = np.random.Generator(np.random.PCG64(SEED))
    replicates = np.empty((DRAWS, differences.shape[1]), dtype=np.float64)
    for start in range(0, DRAWS, 32):
        part = replicates[start:start+32]
        draws = rng.integers(0, g, size=(len(part), g), dtype=np.int64)
        mult = np.array([np.bincount(row, minlength=g) for row in draws], dtype=np.float64)
        sums = np.einsum("ij,jk->ik", mult, totals)
        part[:] = sums[:, 1:] / sums[:, :1]
    return np.quantile(replicates, [0.025, 0.975], axis=0, method="linear")


def history_rows(dev, scores):
    # Use original history length, before the author's last-50 slice.
    group = np.searchsorted([0, 5, 20, 49, 50], dev["h"], side="left")
    rows = []
    for i, label in enumerate(HISTORY):
        keep = group == i
        n = int(keep.sum())
        pads = np.maximum(50-dev["h"][keep], 0)
        row = dict(history_group=label, impressions=n, share=n/len(group),
                   readers=int(np.unique(dev["clusters"][keep]).size),
                   candidates=int(dev["n"][keep].sum()), clicks=int(dev["k"][keep].sum()),
                   mean_pad_slots=float(pads.mean()) if n else None)
        for model, matrix in scores.items():
            avg = matrix[keep].mean(axis=0).tolist() if n else [None]*len(METRICS)
            row.update({f"{model}_{k}": v for k, v in zip(METRICS, avg, strict=True)})
        rows.append(row)
    require(sum(r["impressions"] for r in rows) == len(group), "Incomplete history groups")
    return rows


def write_table(root, filename, report):
    rows = report["rows"]
    with (root / f"{filename}.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (root / f"{filename}.json").write_text(
        json.dumps(report, indent=2, allow_nan=False, ensure_ascii=False) + "\n", encoding="utf-8")


def summarize(root, data):
    root = Path(root)
    split = load(root / "split_manifest.json")
    dev = read_dev(Path(data), split)
    scores, models = {}, {}
    for name in MODELS:
        scores[name], models[name] = read_run(root, name, dev, split)
    diff = scores["CROWN"] - scores["ATT"]
    scores["CROWN-ATT"] = diff
    lo, hi = bootstrap(dev["clusters"], diff)
    rows = []
    for name, paper_values in PAPER.items():
        info = models.get(name, {})
        for j, key in enumerate(METRICS):
            paired = name == "CROWN-ATT"
            value = float(diff[:, j].mean()) if paired else info["metrics"][key]
            paper = paper_values[j]
            rows.append(dict(model_or_contrast=name, metric=key, seed=0,
                             best_epoch=info.get("best_epoch"), total_epochs=info.get("total_epochs"),
                             paper=paper, repro=value, repro_minus_paper=value-paper,
                             ci_lower=float(lo[j]) if paired else None,
                             ci_upper=float(hi[j]) if paired else None))
    primary = next(r for r in rows if r["model_or_contrast"] == "CROWN-ATT" and r["metric"] == "ndcg10")
    common = dict(scope="Plan 1, paired seed 0 only", names={"CROWN": "Hybrid", "ATT": "ATT"},
                  test_impressions=len(dev["ids"]), test_readers=dev["users"],
                  test_candidates=int(dev["n"].sum()), unit="equally weighted test impressions",
                  dev_sha256=split["original_sha256"]["dev/behaviors.tsv"])
    summary = dict(**common, paper="CROWN, WWW 2025, Table 6", models=models, rows=rows,
                   primary=dict(delta=primary["repro"], paper_delta=primary["paper"],
                                gap_vs_paper=primary["repro_minus_paper"],
                                ci_lower=primary["ci_lower"], ci_upper=primary["ci_upper"]),
                   bootstrap=dict(unit="original user_ID", order="lexicographic", seed=SEED,
                                  draws=DRAWS, rng="NumPy PCG64", numpy=np.__version__,
                                  method="paired cluster percentile, linear quantiles",
                                  quantiles=[0.025, 0.975],
                                  interpretation="Reader sampling conditional on the fitted pair. "
                                                 "Does not estimate variation across training seeds."))
    diagnostic = dict(**common, rows=history_rows(dev, scores),
                      history="Original length before suffix truncation. Share = group impressions "
                              "/ all test impressions. Reader counts can overlap between groups.",
                      interpretation="Comparisons by length do not identify a causal padding effect.")
    write_table(root, "summary_table_a", summary)
    write_table(root, "history_length_diagnostic", diagnostic)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--data", type=Path, required=True, help="Original five-column dev behaviors.tsv")
    cli = parser.parse_args()
    print(json.dumps(summarize(cli.root, cli.data)["primary"], indent=2))
