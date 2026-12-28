"""Route R readback, paired Table 6 comparisons, and padding diagnostics.

Use evaluate_run after each test immediately, then run this file with the R
output directory as its sole argument. Summary generation needs only stdlib.
"""
from collections import Counter
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys


METRICS = ("auc", "mrr", "ndcg5", "ndcg10")
PAPER = {
    "ATT": (0.6736, 0.3236, 0.3601, 0.4208),
    "CROWN": (0.6857, 0.3405, 0.3783, 0.4384),
    "CROWN-ATT": (0.0121, 0.0169, 0.0182, 0.0176),
}
MODELS = ("ATT", "CROWN", "R-bypass")
PAIRS = (("CROWN", "ATT"), ("CROWN", "R-bypass"), ("R-bypass", "ATT"))
BINS = ("0", "1-5", "6-20", "21-49", "50", ">50 truncated")
TOL = 1e-10
DISCOUNTS = [1.0 / math.log2(i + 1) for i in range(1, 11)]
IDEAL = [math.fsum(DISCOUNTS[:k]) for k in range(11)]


def _dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _bin(h):
    return BINS[sum(h > t for t in (0, 5, 20, 49, 50))]


def _metrics(labels, ranks):
    """Rank one is best. Stable tie resolution makes reciprocal ranks unique."""
    n = len(labels)
    hit = [r for y, r in zip(labels, ranks, strict=True) if y]
    k = len(hit)
    if k == 0 or k == n:
        raise ValueError("Single-class impression: upstream AUC undefined, cannot claim exact parity")
    # 1/r_pos > 1/r_neg iff r_pos < r_neg. Remove the k choose 2
    # wins over other positives from all rank-based wins.
    auc = (n * k - sum(hit) - k * (k - 1) // 2) / (k * (n - k))
    mrr = math.fsum(1 / r for r in hit) / k

    def ndcg(cut):
        return math.fsum(DISCOUNTS[r-1] for r in hit if r <= cut) / IDEAL[min(k, cut)]

    return (auc, mrr, ndcg(5), ndcg(10))


def _means(values):
    if not values:
        return {k: None for k in METRICS}
    return {k: statistics.fmean(col) for k, col in zip(METRICS, zip(*values), strict=True)}


def evaluate_run(folder, behaviors, raw_scores, ranks, author_metrics):
    """Reconstruct every rank from raw logits and verify the author's unrounded means.

    behaviors is the adapted six-column R-test file, raw_scores a flat .npy
    in the same candidate order as util.compute_scores, ranks the author's
    one-based submission text. All three inputs are read-only.
    """
    import numpy as np
    folder, behaviors, raw_scores, ranks = map(Path, (folder, behaviors, raw_scores, ranks))
    folder.mkdir(parents=True, exist_ok=True)
    scores = np.load(raw_scores, mmap_mode="r", allow_pickle=False)
    if scores.ndim != 1 or scores.dtype.kind != "f" or not np.isfinite(scores).all():
        raise ValueError("Expected finite flat logits")
    precision = ".9g" if scores.dtype.itemsize <= 4 else ".17g"
    predictions, impressions = folder / "predictions.csv.gz", folder / "per_impression.csv.gz"
    values = {key: [] for key in BINS}
    support = {key: Counter() for key in BINS}
    readers = {key: set() for key in BINS}
    seen = set()
    offset = ties = 0
    with (behaviors.open(encoding="utf-8") as b, ranks.open(encoding="utf-8") as r,
          gzip.open(predictions, "wt", newline="", compresslevel=2) as pf,
          gzip.open(impressions, "wt", newline="", compresslevel=2) as imf):
        candidates, rows = csv.writer(pf), csv.writer(imf)
        candidates.writerow(["source", "impression_id", "candidate_index", "news_id", "score", "rank"])
        rows.writerow(["source", "impression_id", "author_row", "history_length", "valid_slots",
                       "pad_slots", "history_group", "candidates", "clicks", *METRICS])
        for i, (line, result) in enumerate(zip(b, r, strict=True), 1):
            key, reader, _, history, items, _ = line.rstrip("\r\n").split("\t")
            if not key or key in seen:
                raise ValueError(f"Invalid impression ID at test row {i}")
            seen.add(key)
            tokens = [token.rsplit("-", 1) for token in items.split()]
            if not tokens or any(not news or label not in ("0", "1") for news, label in tokens):
                raise ValueError(f"Missing or invalid labels in R-test row {i}")
            labels = [int(label) for _, label in tokens]
            n, h = len(tokens), len(history.split())
            row = scores[offset:offset+n].tolist()
            if len(row) != n:
                raise ValueError(f"Insufficient raw scores at row {i}")
            offset += n
            ties += int(len(set(row)) != n)
            # Explicit presentation index as secondary key, independent of the
            # sorting implementation used by the upstream prediction writer.
            order = sorted(range(n), key=lambda j: (-row[j], j))
            rank = [0] * n
            for pos, j in enumerate(order, 1):
                rank[j] = pos
            index, text = result.strip().split(maxsplit=1)
            if index != str(i) or rank != json.loads(text):
                raise ValueError(f"Author rank mismatch at test row {i} ({key})")
            candidates.writerows(("dev", key, j, news, format(row[j], precision), rank[j])
                                 for j, (news, _) in enumerate(tokens))
            name = _bin(h)
            metrics = _metrics(labels, rank)
            clicks, valid = sum(labels), min(50, h)
            rows.writerow(["dev", key, i, h, valid, 50-valid, name, n, clicks, *metrics])
            values[name].append(metrics)
            readers[name].add(reader)
            support[name].update(impressions=1, candidates=n, clicks=clicks,
                                 valid_slots=valid, pad_slots=50-valid)

    if not seen or offset != len(scores):
        raise ValueError(f"Candidate accounting failed, reconstructed {offset} of {len(scores)}")
    independent = _means([m for group in values.values() for m in group])
    author = {k: float(author_metrics[k]) for k in METRICS}
    error = {k: abs(author[k] - independent[k]) for k in METRICS}
    if any(not math.isfinite(e) or e > TOL for e in error.values()):
        raise ValueError(f"Independent metric mismatch {error}")
    groups = {}
    for name in BINS:
        count = support[name]
        groups[name] = {k: count[k] for k in ("impressions", "candidates", "clicks",
                                             "valid_slots", "pad_slots")}
        groups[name].update(readers=len(readers[name]), metrics=_means(values[name]))
    summary = dict(metrics=independent, author_metrics=author, max_abs_error=max(error.values()),
                   abs_errors=error, tolerance=TOL, all_ranks_verified=True, groups=groups,
                   impressions=len(seen), scorable=len(seen), candidates=offset,
                   readers=len(set().union(*readers.values())), tied_impressions=ties,
                   test_behaviors_sha256=_sha(behaviors), author_ranks_sha256=_sha(ranks),
                   raw_scores_sha256=_sha(raw_scores), candidate_index_base=0, rank_base=1,
                   sha256={p.name: _sha(p) for p in (predictions, impressions)})
    _dump(folder / "verification.json", summary)
    return summary


def _comparison(runs, a, b, seed, group=None):
    def get(model):
        record = runs[model, seed]
        return record["metrics"] if group is None else record["groups"][group]["metrics"]
    left = get(a)
    if not b:
        return left
    right = get(b)
    return {k: left[k] - right[k] for k in METRICS}


def summarize(out, *, interim_seeds=None, destination=None):
    """Table A and diagnostics. Reduced interim exports must be explicitly requested and isolated."""
    out = Path(out)
    target = out
    if interim_seeds is not None:
        interim_seeds = tuple(interim_seeds)
        if interim_seeds not in ((0,), (0, 1, 2)) or destination is None:
            raise ValueError("Interim summaries require paired seed 0 or seeds 0–2 and a separate directory")
        target = Path(destination)
        if target.resolve() == out.resolve():
            raise ValueError("Interim output must not replace the full Table A")
    elif destination is not None:
        raise ValueError("Use destination only with explicit interim_seeds")
    per_seed, paired, table, diagnostic = [], [], [], []
    runs, seeds = {}, {}
    reference = None
    for model in MODELS:
        selected = range(5) if interim_seeds is None else interim_seeds
        seeds[model] = [s for s in selected if (out / model / f"seed_{s}/test.json").is_file()]
        required = len(selected) if interim_seeds is not None else (3 if model == "R-bypass" else 5)
        if seeds[model][:required] != list(range(required)):
            raise ValueError(f"Missing required seeds for {model}: got {seeds[model]}")
        for seed in seeds[model]:
            folder = out / model / f"seed_{seed}"
            test = json.loads((folder / "test.json").read_text())
            check = json.loads((folder / "verification.json").read_text())
            if (not check["all_ranks_verified"] or check["max_abs_error"] > TOL
                    or check["impressions"] != check["scorable"]):
                raise ValueError(f"Verification incomplete for {folder}")
            for k in METRICS:
                value = test["metrics"][k]
                if (not 0 <= value <= 1 or abs(value - check["metrics"][k]) > TOL
                        or abs(value - check["author_metrics"][k]) > TOL):
                    raise ValueError(f"Test score inconsistent with {folder} readback, {k}")
            support = {g: {k: v for k, v in check["groups"][g].items() if k != "metrics"}
                       for g in BINS}
            identity = (check["test_behaviors_sha256"], check["impressions"], check["candidates"], support)
            if reference is None:
                reference = identity
            if identity != reference:
                raise ValueError(f"Unpaired test set or support in {folder}")
            runs[model, seed] = dict(metrics=test["metrics"], groups=check["groups"])
            per_seed.append(dict(model=model, seed=seed, **{k: test["metrics"][k] for k in METRICS},
                                 best_epoch=test["best_epoch"], seconds=test["seconds"],
                                 peak_cuda_bytes=test["peak_cuda_bytes"], impressions=check["impressions"],
                                 candidates=check["candidates"], max_abs_error=check["max_abs_error"]))

    for a, b in [(m, None) for m in MODELS] + list(PAIRS):
        name = a if b is None else f"{a}-{b}"
        ids = [s for s in seeds[a] if not b or s in seeds[b]]
        values = {s: _comparison(runs, a, b, s) for s in ids}
        if b:
            paired.extend(dict(comparison=name, seed=s, **values[s]) for s in ids)
        for j, key in enumerate(METRICS):
            data = [v[key] for v in values.values()]
            mean = statistics.fmean(data)
            paper = PAPER[name][j] if name in PAPER else None
            table.append(dict(model_or_contrast=name, metric=key, seeds=len(data), paper=paper,
                              mean=mean, sample_std=statistics.stdev(data) if len(data) > 1 else None,
                              repro_minus_paper=mean-paper if paper is not None else None,
                              positive_seeds=sum(v > 0 for v in data) if b else None,
                              **{f"seed_{s}": values[s][key] if s in ids else None for s in range(5)}))
        for group in BINS:
            group_support = reference[3][group]
            n = group_support["impressions"]
            record = dict(history_group=group, model_or_contrast=name, **group_support, seeds=len(ids),
                          mean_pad_slots=group_support["pad_slots"]/n if n else None)
            grouped = [_comparison(runs, a, b, s, group) for s in ids] if n else []
            for key in METRICS:
                scores = [v[key] for v in grouped]
                record[key] = statistics.fmean(scores) if n else None
                record[key + "_sample_std"] = statistics.stdev(scores) if len(scores) > 1 else None
            diagnostic.append(record)

    primary = next(row for row in table
                   if row["model_or_contrast"] == "CROWN-ATT" and row["metric"] == "ndcg10")
    summary = dict(paper="CROWN WWW 2025 Table 6", names={"CROWN": "Hybrid", "ATT": "ATT",
                   "R-bypass": "Candidate queries on unpropagated history"},
                   primary=dict(d_bar=primary["mean"], d_bar_minus_0_0176=primary["repro_minus_paper"],
                                positive_seeds=primary["positive_seeds"], direction_reproduced=primary["mean"] > 0,
                                per_seed=[row["ndcg10"] for row in paired if row["comparison"] == "CROWN-ATT"]),
                   test_impressions=reference[1], test_candidates=reference[2],
                   rows=table, paired_deltas=paired, per_seed=per_seed,
                   history_note="Bins use original lengths before suffix truncation. Padding is 50 minus "
                                "valid slots. Comparisons across bins do not isolate a causal masking effect.")
    if interim_seeds is not None:
        n = len(interim_seeds)
        scope = f"interim_{n}_of_5_paired_seeds"
        for collection in (table, per_seed, paired, diagnostic):
            for row in collection:
                row["scope"] = scope
        summary.update(scope=scope, paired_seeds=list(interim_seeds), full_reproduction=False,
                       sample_std_defined=n > 1)
        summary["primary"]["direction_positive_in_subset"] = summary["primary"]["direction_reproduced"]
        summary["primary"]["direction_reproduced"] = None
        target.mkdir(parents=True, exist_ok=True)
    _csv(target / "summary_table_a.csv", table)
    _csv(target / "per_seed_metrics.csv", per_seed)
    _csv(target / "paired_deltas.csv", paired)
    _csv(target / "history_length_diagnostic.csv", diagnostic)
    _dump(target / "summary_table_a.json", summary)
    return summary


if __name__ == "__main__":
    print(json.dumps(summarize(Path(sys.argv[1]))["primary"], indent=2))
