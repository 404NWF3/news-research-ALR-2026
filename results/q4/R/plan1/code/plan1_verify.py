"""Verify Plan 1 from both seed-0 score exports and the original MIND-small dev rows.

    python -B results/q4/R/plan1/code/plan1_verify.py results/q4/R \
        --data data/MINDsmall_dev/behaviors.tsv

Use the fit environment's NumPy and scikit-learn versions for bit-exact comparison.
This program does not import the trainer, r_metrics, or the author's scoring code.
"""
import argparse
from contextlib import ExitStack
import csv
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import platform
import tempfile

import numpy as np
import sklearn
from sklearn.metrics import roc_auc_score


METRICS = ("auc", "mrr", "ndcg5", "ndcg10")
MODELS = ("ATT", "CROWN")
BINS = ("0", "1-5", "6-20", "21-49", "50", ">50 truncated")
COUNTS = {"train": 149116, "dev": 7849, "test": 73152}
CANDIDATES = 2740998
COMMIT = "d50aa15c4df65012d9ae9a265d5b13a75cc2b5d7"
LEGACY_TOL = 1e-10
PRED_HEADER = ["source", "impression_id", "candidate_index", "news_id", "score", "rank"]


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path, *, decompress=False):
    h = hashlib.sha256()
    with (gzip.open if decompress else open)(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def parse_array(line, i):
    index, payload = line.split()
    values = json.loads(payload)
    require(index == str(i) and type(values) is list and all(type(v) is int for v in values),
            f"Invalid truth/rank record at author row {i}")
    return values


def metric_row(labels, ranks):
    """Match evaluate.py dtypes, cutoffs and reduction order, from rebuilt stable ranks."""
    y = np.asarray(labels, dtype=np.float32)
    reciprocal = [1.0 / rank for rank in ranks]
    auc = roc_auc_score(y, reciprocal)
    # Unique ranks make stable ascending rank equivalent to descending reciprocal rank.
    ordered = y[np.argsort(ranks)]
    positions = np.arange(len(ordered)) + 1
    mrr = np.sum(ordered / positions) / np.sum(ordered)
    ideal = np.sort(y)[::-1]
    def ndcg(k):
        gains = 2 ** ordered[:k] - 1
        ideal_gains = 2 ** ideal[:k] - 1
        discounts = np.log2(np.arange(len(gains)) + 2)
        return np.sum(gains / discounts) / np.sum(ideal_gains / discounts)

    return auc, mrr, ndcg(5), ndcg(10)


def errors(a, b):
    diff = {k: abs(float(a[k]) - float(b[k])) for k in METRICS}
    require(all(math.isfinite(x) for x in diff.values()), "Nonfinite metric")
    return diff


def prepare(root, data):
    split, cache = load(root / "split_manifest.json"), load(root / "cache.json")
    names = ("split_manifest.json", "split_keys.csv", "cache.json", "test_truth.txt.gz")
    hashes = {name: sha(root / name) for name in names}
    hashes["MINDsmall_dev/behaviors.tsv"] = sha(data)
    hashes["test_truth_uncompressed"] = sha(root / "test_truth.txt.gz", decompress=True)
    require(split["commit"] == COMMIT and split["split_seed"] == 0 and split["counts"] == COUNTS,
            "Expected the locked seed-0 split")
    require(split["test_scorable"] == COUNTS["test"] and split["test_candidates"] == CANDIDATES
            and split["test_order_verified"] and split["byte_exact_first_five"], "Unexpected test support")
    require(hashes["split_manifest.json"] == cache["split_sha256"], "Split manifest changed")
    require(hashes["split_keys.csv"] == split["author_map_sha256"], "Author mapping changed")
    require(hashes["MINDsmall_dev/behaviors.tsv"] == split["original_sha256"]["dev/behaviors.tsv"],
            "Official MIND-small dev checksum mismatch")
    require(hashes["test_truth_uncompressed"] == cache["files"]["test/ref/truth-mind.txt"],
            "Test truth checksum mismatch")
    return split, hashes


def originals(root, data, adapted):
    """Yield each source record once, aligned with its author number and cache truth."""
    with (data.open("rb") as raw, (root / "split_keys.csv").open(newline="") as keys,
          gzip.open(root / "test_truth.txt.gz", "rt", encoding="utf-8") as truth):
        mappings = (row for row in csv.DictReader(keys) if row["split"] == "test")
        seen = set()
        for i, (line, mapping, record) in enumerate(zip(raw, mappings, truth, strict=True), 1):
            row = line.rstrip(b"\r\n")
            adapted.update(row + b"\t\n")
            key, reader, _, history, candidates = row.decode("utf-8").split("\t")
            require(key and key not in seen and mapping["source"] == "dev"
                    and mapping["author_row"] == mapping["source_row"] == str(i)
                    and mapping["impression_id"] == key, f"Source key mismatch at row {i}")
            seen.add(key)
            news, bits = zip(*(s.rsplit("-", 1) for s in candidates.split()))
            require(all(news) and set(bits) == {"0", "1"}, f"Unscorable impression {key}")
            labels = list(map(int, bits))
            require(labels == parse_array(record, i), f"Truth mismatch in impression {key}")
            yield i, key, reader, len(history.split()), news, labels


class Fit:
    def __init__(self, stack, root, model, split):
        self.model = model
        folder = root / model / "seed_0"
        test = load(folder / "test.json")
        self.export = report = load(folder / "verification.json")
        self.author = test["metrics"]
        require((test["variant"], test["seed"]) == (model, 0), f"Wrong model/seed in {folder}")
        require(test["test_candidates"] == report["candidates"] == CANDIDATES
                and report["scorable"] == report["impressions"] == COUNTS["test"]
                and report["all_ranks_verified"] and report["candidate_index_base"] == 0
                and report["rank_base"] == 1, f"Incomplete score archive in {folder}")
        require(report["test_behaviors_sha256"] == split["sha256"]["test/behaviors.tsv"],
                f"Wrong behavior split in {folder}")
        require(self.author == report["author_metrics"] and set(self.author) == set(METRICS),
                f"Author metric records disagree for {model}")
        names = ("test.json", "verification.json", "author_ranks.txt.gz",
                 "predictions.csv.gz", "per_impression.csv.gz")
        self.hashes = {name: sha(folder / name) for name in names}
        for name in ("predictions.csv.gz", "per_impression.csv.gz"):
            require(self.hashes[name] == report["sha256"][name], f"File changed: {folder / name}")
        digest = sha(folder / "author_ranks.txt.gz", decompress=True)
        require(digest == test["author_ranks_sha256"] == report["author_ranks_sha256"],
                f"Author ranks changed for {model}")
        self.hashes["author_ranks_uncompressed"] = digest

        def stream(name):
            return stack.enter_context(gzip.open(folder / name, "rt", encoding="utf-8", newline=""))

        self.ranks = stream("author_ranks.txt.gz")
        self.predictions = csv.reader(stream("predictions.csv.gz"))
        require(next(self.predictions) == PRED_HEADER, f"Unexpected prediction header for {model}")
        self.rows = csv.DictReader(stream("per_impression.csv.gz"))
        self.scores = np.empty(CANDIDATES, dtype="<f4")
        self.values = np.empty((4, COUNTS["test"]), dtype=np.float64)
        self.old_values = np.empty_like(self.values)
        self.i = self.offset = self.ties = 0
        self.worst_row = dict.fromkeys(METRICS, 0.0)

    def consume(self, i, key, h, news, labels):
        n = len(news)
        where = f"{self.model} author row {i}, original dev key {key}"
        record = next(self.rows, None)
        require(record and record["source"] == "dev" and record["impression_id"] == key
                and record["author_row"] == str(i), f"Impression order mismatch at {where}")
        require(int(record["history_length"]) == h and int(record["valid_slots"]) == min(50, h)
                and int(record["pad_slots"]) == max(0, 50 - h)
                and record["history_group"] == BINS[sum(h > j for j in (0, 5, 20, 49, 50))]
                and int(record["candidates"]) == n and int(record["clicks"]) == sum(labels),
                f"Impression support mismatch at {where}")
        saved = []
        scores = self.scores[self.offset:self.offset+n]
        require(len(scores) == n, f"Candidate overflow at {where}")
        for j, news_id in enumerate(news):
            row = next(self.predictions, None)
            require(row and row[:4] == ["dev", key, str(j), news_id] and len(row) == 6,
                    f"Candidate order mismatch at {where}, index {j}")
            scores[j] = float(row[4])
            saved.append(int(row[5]))
        require(np.isfinite(scores).all(), f"Nonfinite score at {where}")
        floats = scores.tolist()
        self.ties += int(len(set(floats)) != n)
        order = sorted(range(n), key=floats.__getitem__, reverse=True)
        ranks = [0] * n
        for rank, idx in enumerate(order, 1):
            ranks[idx] = rank
        require(saved == ranks == parse_array(self.ranks.readline(), i),
                f"Stable rank mismatch at {where}")
        computed = metric_row(labels, ranks)
        for j, (name, score) in enumerate(zip(METRICS, computed, strict=True)):
            old = float(record[name])
            diff = abs(float(score) - old)
            require(diff <= LEGACY_TOL, f"Per-impression {name} mismatch at {where}")
            self.values[j, i-1] = score
            self.old_values[j, i-1] = old
            self.worst_row[name] = max(self.worst_row[name], diff)
        self.i = i
        self.offset += n

    def finish(self):
        require(self.i == COUNTS["test"] and self.offset == CANDIDATES
                and self.ties == self.export["tied_impressions"], f"Wrong support for {self.model}")
        for stream in (self.rows, self.predictions, self.ranks):
            require(next(stream, None) is None, f"Extra rows in {self.model} export")
        # .9g is sufficient to reconstruct the original FP32 NumPy file, including ties.
        payload = io.BytesIO()
        np.save(payload, self.scores, allow_pickle=False)
        digest = hashlib.sha256(payload.getbuffer()).hexdigest()
        require(digest == self.export["raw_scores_sha256"], f"FP32 score hash mismatch for {self.model}")
        self.hashes["reconstructed_raw_scores_npy"] = digest
        means = {k: float(np.mean(x)) for k, x in zip(METRICS, self.values, strict=True)}
        legacy = {k: math.fsum(x) / self.i for k, x in zip(METRICS, self.old_values, strict=True)}
        require(legacy == self.export["metrics"], f"Historical export means mismatch for {self.model}")
        old_errors = errors(self.author, legacy)
        require(old_errors == self.export["abs_errors"]
                and max(old_errors.values()) == self.export["max_abs_error"] <= LEGACY_TOL,
                f"Historical export residuals mismatch for {self.model}")
        residuals = errors(self.author, means)
        maximum = max(residuals.values())
        return dict(variant=self.model, seed=0, impressions=self.i, candidates=self.offset,
                    tied_impressions=self.ties, all_ranks_verified=True, all_candidate_keys_verified=True,
                    raw_scores_verified=True, sha256=self.hashes, author_metrics=self.author,
                    recomputed_metrics=means, abs_errors=residuals, max_abs_error=maximum,
                    exact_match=maximum == 0.0, legacy_fsum_metrics=legacy, legacy_abs_errors=old_errors,
                    legacy_per_impression_max_abs_errors=self.worst_row, legacy_tolerance=LEGACY_TOL)


def verify(root, data):
    """Read-only full replay. A nonzero aggregate residual is preserved and fails exact_match."""
    root, data = Path(root), Path(data)
    split, hashes = prepare(root, data)
    adapted = hashlib.sha256()
    readers = set()
    clicks = n = total = 0
    with ExitStack() as stack:
        fits = [Fit(stack, root, model, split) for model in MODELS]
        for n, key, reader, h, news, labels in originals(root, data, adapted):
            readers.add(reader)
            total += len(news)
            clicks += sum(labels)
            for fit in fits:
                fit.consume(n, key, h, news, labels)
            if n % 10000 == 0:
                print(f"Verified both models through row {n:,} and candidate {total:,}", flush=True)
        require(n == COUNTS["test"] and total == CANDIDATES and clicks == split["stats"]["test"]["clicks"],
                "Unexpected test support")
        hashes["reconstructed_adapted_test"] = adapted.hexdigest()
        require(adapted.hexdigest() == split["sha256"]["test/behaviors.tsv"], "Adapter mismatch")
        require(all(len(readers) == fit.export["readers"] for fit in fits), "Reader count mismatch")
        runs = {fit.model: fit.finish() for fit in fits}
    maximum = max(r["max_abs_error"] for r in runs.values())
    delta = {k: runs["CROWN"]["recomputed_metrics"][k] - runs["ATT"]["recomputed_metrics"][k]
             for k in METRICS}
    return dict(route="R", plan=1, paired_seeds=[0], full_five_seed_reproduction=False,
                commit=COMMIT, source="MINDsmall_dev", impressions=n, candidates=total,
                clicks=clicks, readers=len(readers), all_labels_verified=True, all_source_keys_verified=True,
                inputs_sha256=hashes, models=runs, crown_minus_att=delta, max_abs_error=maximum,
                exact_match=maximum == 0.0,
                environment=dict(python=platform.python_version(), machine=platform.machine(),
                                 numpy=np.__version__, sklearn=sklearn.__version__),
                method="Stable descending FP32 score, original index for ties, reciprocal-rank AUC, "
                       "mean reciprocal rank of all clicks, binary nDCG, NumPy mean in original row order. "
                       "Exact comparison to unrounded test.json. Separate legacy math.fsum residuals.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.root, args.data)
    destination = args.root / "plan1" / "readback.json"
    with tempfile.NamedTemporaryFile("w", dir=destination.parent, delete=False, encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    Path(f.name).replace(destination)
    print(json.dumps(result, indent=2))
    if not result["exact_match"]:
        raise SystemExit("Nonzero exact metric residual. Check the scorer environment and readback.json.")


if __name__ == "__main__":
    main()
