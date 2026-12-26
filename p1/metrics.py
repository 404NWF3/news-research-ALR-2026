"""Exact impression-level ranking evaluation and reader-clustered bootstrap CIs."""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np


def evaluate_impression_exact(scores: np.ndarray, labels: np.ndarray) -> Tuple[float, float, float, float]:
    """Compute exact expected (AUC, MRR, nDCG@5, nDCG@10) under uniform random tie-breaking."""
    n = len(scores)
    n_pos = int(labels.sum())
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return (0.5, 0.0, 0.0, 0.0)

    order = np.argsort(-scores, kind="mergesort")
    s_sorted = scores[order]
    y_sorted = labels[order]

    auc_num = 0.0
    dcg5 = 0.0
    dcg10 = 0.0
    mrr = 0.0
    prob_no_pos_before = 1.0
    pos_seen_before = 0

    idx = 0
    while idx < n:
        j = idx + 1
        sv = s_sorted[idx]
        while j < n and s_sorted[j] == sv:
            j += 1
        g_size = j - idx
        g_pos = int(y_sorted[idx:j].sum())
        g_neg = g_size - g_pos

        negs_after = n_neg - (idx - pos_seen_before) - g_neg
        auc_num += g_pos * (negs_after + 0.5 * g_neg)

        if g_pos > 0:
            avg_rel = g_pos / g_size
            if idx < 5:
                ranks = np.arange(idx, min(j, 5), dtype=np.float64)
                dcg5 += avg_rel * np.sum(1.0 / np.log2(ranks + 2.0))
            if idx < 10:
                ranks = np.arange(idx, min(j, 10), dtype=np.float64)
                dcg10 += avg_rel * np.sum(1.0 / np.log2(ranks + 2.0))

            if prob_no_pos_before > 0.0:
                surv = 1.0
                for k in range(g_size):
                    rem = g_size - k
                    if rem < g_pos:
                        break
                    p_first = surv * (g_pos / rem)
                    mrr += prob_no_pos_before * p_first / (idx + k + 1.0)
                    surv *= (rem - g_pos) / rem
                prob_no_pos_before = 0.0

        pos_seen_before += g_pos
        idx = j

    idcg5 = float(np.sum(1.0 / np.log2(np.arange(min(n_pos, 5), dtype=np.float64) + 2.0)))
    idcg10 = float(np.sum(1.0 / np.log2(np.arange(min(n_pos, 10), dtype=np.float64) + 2.0)))
    return (
        auc_num / (n_pos * n_neg),
        mrr,
        dcg5 / idcg5 if idcg5 > 0 else 0.0,
        dcg10 / idcg10 if idcg10 > 0 else 0.0,
    )


def reader_clustered_bootstrap_ci(
    values: np.ndarray,
    user_ids: List[str],
    mask: Optional[np.ndarray] = None,
    n_boot: int = 2000,
    seed: int = 20261226,
) -> Dict[str, float]:
    """Fast vectorized reader-clustered bootstrap 95% CI.

    Resamples readers with replacement, keeping all valid impressions of each sampled reader.
    """
    if mask is None:
        mask = np.ones(len(values), dtype=bool)
    else:
        mask = np.asarray(mask, dtype=bool)

    idx = np.flatnonzero(mask)
    vals = np.asarray(values[idx], dtype=np.float64)
    u_subset = [user_ids[i] for i in idx]

    point = float(vals.mean())

    # Aggregate sum and count per reader
    u_map: Dict[str, int] = {}
    u_codes = np.empty(len(vals), dtype=np.int32)
    for k, u in enumerate(u_subset):
        uid = u_map.get(u)
        if uid is None:
            uid = len(u_map)
            u_map[u] = uid
        u_codes[k] = uid

    n_users = len(u_map)
    u_sums = np.bincount(u_codes, weights=vals, minlength=n_users)
    u_cnts = np.bincount(u_codes, minlength=n_users).astype(np.float64)

    rng = np.random.default_rng(seed)
    # Chunked multinomial sampling to stay memory-friendly and super fast
    boot_means = np.empty(n_boot, dtype=np.float64)
    p_uniform = np.full(n_users, 1.0 / n_users, dtype=np.float64)
    chunk = 200
    for start in range(0, n_boot, chunk):
        end = min(start + chunk, n_boot)
        counts = rng.multinomial(n_users, p_uniform, size=end - start)  # (chunk, n_users)
        boot_means[start:end] = (counts @ u_sums) / (counts @ u_cnts)

    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "mean": point,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "se": float(boot_means.std(ddof=1)),
        "n_impressions": int(len(vals)),
        "n_readers": int(n_users),
    }


def reader_clustered_subgroup_diff_ci(
    values: np.ndarray,
    user_ids: List[str],
    group_a_mask: np.ndarray,
    group_b_mask: np.ndarray,
    n_boot: int = 2000,
    seed: int = 20261226,
) -> Dict[str, float]:
    """Bootstrap 95% CI for difference between two disjoint reader/impression subgroups (A - B)."""
    mask_a = np.asarray(group_a_mask, dtype=bool)
    mask_b = np.asarray(group_b_mask, dtype=bool)
    valid = mask_a | mask_b
    idx = np.flatnonzero(valid)

    u_map: Dict[str, int] = {}
    u_codes = np.empty(len(idx), dtype=np.int32)
    for k, i in enumerate(idx):
        u = user_ids[i]
        uid = u_map.get(u)
        if uid is None:
            uid = len(u_map)
            u_map[u] = uid
        u_codes[k] = uid

    n_users = len(u_map)
    vals = values[idx].astype(np.float64)
    is_a = mask_a[idx].astype(np.float64)
    is_b = mask_b[idx].astype(np.float64)

    sum_a = np.bincount(u_codes, weights=vals * is_a, minlength=n_users)
    cnt_a = np.bincount(u_codes, weights=is_a, minlength=n_users)
    sum_b = np.bincount(u_codes, weights=vals * is_b, minlength=n_users)
    cnt_b = np.bincount(u_codes, weights=is_b, minlength=n_users)

    point = float(sum_a.sum() / cnt_a.sum() - sum_b.sum() / cnt_b.sum())

    rng = np.random.default_rng(seed)
    boot_diffs = np.empty(n_boot, dtype=np.float64)
    p_uniform = np.full(n_users, 1.0 / n_users, dtype=np.float64)
    chunk = 200
    for start in range(0, n_boot, chunk):
        end = min(start + chunk, n_boot)
        counts = rng.multinomial(n_users, p_uniform, size=end - start)
        ma = (counts @ sum_a) / (counts @ cnt_a)
        mb = (counts @ sum_b) / (counts @ cnt_b)
        boot_diffs[start:end] = ma - mb

    lo, hi = np.percentile(boot_diffs, [2.5, 97.5])
    return {
        "diff": point,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "se": float(boot_diffs.std(ddof=1)),
    }
