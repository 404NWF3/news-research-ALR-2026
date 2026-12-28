"""Small synthetic readback tests. Run with -B. No MIND files or training required."""
from contextlib import redirect_stdout
import csv
import gzip
from importlib.util import module_from_spec, spec_from_file_location
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
PLAN = HERE.parents[1]
sys.path.insert(0, str(PLAN / "code"))
import plan1_verify as audit
import r_metrics as export

spec = spec_from_file_location("upstream_synthetic_test", PLAN.parent / "frozen/crown/evaluate.py")
author = module_from_spec(spec)
spec.loader.exec_module(author)


def dump(path, obj):
    path.write_text(json.dumps(obj, allow_nan=False) + "\n", encoding="utf-8")


def fixture(root):
    rng = np.random.default_rng(20261227)
    lengths = [2, 5, 7, 8, 9, 10, 11, 13, 17, 31, 64, 77, 129, 133, 256, 385]
    total = sum(lengths)
    n = len(lengths)
    (root / "plan1").mkdir()
    raw = root / "original.tsv"
    adapted = root / "adapted.tsv"
    truth = []
    with (raw.open("wb") as data, adapted.open("wb") as work,
          (root / "split_keys.csv").open("w", newline="") as keys):
        rows = csv.writer(keys)
        rows.writerow(["split", "author_row", "source", "impression_id", "source_row"])
        rows.writerow(["train", 1, "train", "key42", 1])
        for i, size in enumerate(lengths, 1):
            labels = rng.integers(0, 2, size).tolist()
            labels[:2] = [1, 0]
            truth.append(labels)
            key = f"key{41+i}"
            h = [0, 1, 5, 6, 20, 21, 49, 50, 51, 150][(i-1) % 10]
            items = " ".join(f"N{j % 9}-{v}" for j, v in enumerate(labels))
            history = " ".join(["N4"] * h)
            line = f"{key}\treader{i % 3}\ttime\t{history}\t{items}".encode()
            data.write(line + b"\r\n")
            work.write(line + b"\t\n")
            rows.writerow(["test", i, "dev", key, i])
    truth_text = "\n".join(f"{i} {json.dumps(y, separators=(',', ':'))}" for i, y in enumerate(truth, 1))
    with gzip.open(root / "test_truth.txt.gz", "wt") as f:
        f.write(truth_text)
    split = dict(commit=audit.COMMIT, split_seed=0, counts=dict(train=1, dev=0, test=n),
                 test_scorable=n, test_candidates=total, test_order_verified=True,
                 byte_exact_first_five=True, author_map_sha256=audit.sha(root / "split_keys.csv"),
                 original_sha256={"dev/behaviors.tsv": audit.sha(raw)},
                 sha256={"test/behaviors.tsv": audit.sha(adapted)},
                 stats={"test": {"clicks": sum(map(sum, truth))}})
    dump(root / "split_manifest.json", split)
    dump(root / "cache.json", dict(split_sha256=audit.sha(root / "split_manifest.json"),
         files={"test/ref/truth-mind.txt": audit.sha(root / "test_truth.txt.gz", decompress=True)}))
    for model in audit.MODELS:
        folder = root / model / "seed_0"
        folder.mkdir(parents=True)
        scores = rng.normal(size=total).astype(np.float32)
        scores[:5] = [-0., 0., 0.3, 0.3, 0.30000004]
        saved = root / "scores.npy"
        np.save(saved, scores)
        ranks = root / "ranks.txt"
        offset = 0
        lines = []
        for i, size in enumerate(lengths, 1):
            order = np.argsort(-scores[offset:offset+size], kind="stable")
            rank = np.argsort(order) + 1
            lines.append(f"{i} {json.dumps(rank.tolist(), separators=(',', ':'))}")
            offset += size
        ranks.write_text("\n".join(lines))
        with gzip.open(folder / "author_ranks.txt.gz", "wb") as gz:
            gz.write(ranks.read_bytes())
        values = author.scoring(io.StringIO(truth_text), io.StringIO(ranks.read_text()))
        metrics = dict(zip(audit.METRICS, map(float, values)))
        dump(folder / "test.json", dict(variant=model, seed=0, test_candidates=total,
             author_ranks_sha256=audit.sha(ranks), metrics=metrics))
        export.evaluate_run(folder, adapted, saved, ranks, metrics)
    return raw, split["counts"], total


class Readback(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=HERE)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.data, counts, candidates = fixture(self.root)
        config = patch.multiple(audit, COUNTS=counts, CANDIDATES=candidates)
        config.start()
        self.addCleanup(config.stop)

    def cli(self):
        with patch.object(sys, "argv", ["verify", str(self.root), "--data", str(self.data)]), \
                redirect_stdout(io.StringIO()):
            audit.main()

    def test_exact_author_reduction(self):
        self.cli()
        result = audit.load(self.root / "plan1/readback.json")
        self.assertTrue(result["exact_match"])
        self.assertEqual(result["max_abs_error"], 0.0)
        self.assertEqual(result["candidates"], audit.CANDIDATES)
        for model in audit.MODELS:
            record = result["models"][model]
            self.assertEqual(record["author_metrics"], record["recomputed_metrics"])
            self.assertGreaterEqual(record["tied_impressions"], 2)
            self.assertTrue(record["raw_scores_verified"])

    def test_detect_one_ulp_difference(self):
        folder = self.root / "ATT/seed_0"
        test = audit.load(folder / "test.json")
        verification = audit.load(folder / "verification.json")
        test["metrics"]["auc"] = math.nextafter(test["metrics"]["auc"], 1.0)
        verification["author_metrics"] = test["metrics"]
        verification["abs_errors"] = audit.errors(test["metrics"], verification["metrics"])
        verification["max_abs_error"] = max(verification["abs_errors"].values())
        dump(folder / "test.json", test)
        dump(folder / "verification.json", verification)
        with self.assertRaises(SystemExit):
            self.cli()
        result = audit.load(self.root / "plan1/readback.json")
        self.assertFalse(result["exact_match"])
        self.assertGreater(result["max_abs_error"], 0.0)

    def test_detect_candidate_or_rank_tampering(self):
        folder = self.root / "CROWN/seed_0"
        path = folder / "predictions.csv.gz"
        with gzip.open(path, "rt") as f:
            rows = list(csv.reader(f))
        for index, value, reason in [(3, "wrong-news", "Candidate order"), (5, "2", "Stable rank"),
                                     (4, "0.0", "FP32 score hash")]:
            with self.subTest(check=reason):
                original = rows[1][index]
                rows[1][index] = value
                with gzip.open(path, "wt", newline="") as f:
                    csv.writer(f).writerows(rows)
                report = audit.load(folder / "verification.json")
                report["sha256"][path.name] = audit.sha(path)
                dump(folder / "verification.json", report)
                with self.assertRaisesRegex(ValueError, reason):
                    self.cli()
                rows[1][index] = original


if __name__ == "__main__":
    unittest.main()
