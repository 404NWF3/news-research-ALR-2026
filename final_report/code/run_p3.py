"""Problem 3 complete experiment suite on GPU: Data Scaling (15%, 35%, 100%) & Small-Sample Adaptation.

Integrates the full Problem 2 spectrum (both raw supervised fine-tuning AND geometric isotropization +
subspace adaptation discovered in Problem 2):
  - L0_raw      (14 params, uncentered 384-d)
  - Center_384  (14 params, mean-centered 384-d)
  - PCA_128     (14 params, centered + top-128 effective-rank subspace)
  - PCA128_L1   (142 params, compact content prior in 128-d subspace)
  - PCA128_L2   (270 params, P2 best unified model: content prior + spectral diagonal in 128-d)
  - L2_raw      (782 params, raw 384-d spectral diagonal + content prior)
  - L3_res_r16  (12,690 params, raw 384-d residual low-rank adapter r=16)
  - L3_res_r64  (49,554 params, raw 384-d high-rank residual adapter r=64)

Strictly fulfills Problem 3:
  - Fixes Problem 2's validation set `dev_val` (11/13, 6,327 imps) + post-hoc read-only `dev_late` check.
  - Subsamples `dev_train` at the IMPRESSION level to 15% (2,898), 35% (6,762), and 100% (19,321).
  - 3 independent random subsampling seeds for 15% and 35% (1 run for 100%).
  - Recomputes mean_vec, covariance eigenbasis V, forward stats, and scaling ONLY on each retained subset.
  - Block 2 tests principled small-sample adjustments (Before vs. After with 2,000-resample reader-clustered CIs):
      - Adaptive shrinkage (stronger L2/Frobenius + dropout + tighter early stopping)
      - Structural simplification / rank reduction (L3_res -> PCA128_L2 -> PCA_128 / Center_384)
      - Bayesian popularity smoothing recalibration (smooth_news: 20 -> 60 at 15%, 40 at 35%).

Saves: p2_p3_work/results/p3_results.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

WORK_DIR = Path(__file__).resolve().parent
PROJ_DIR = WORK_DIR.parent
sys.path.insert(0, str(PROJ_DIR / "p1_work"))
sys.path.insert(0, str(WORK_DIR))

from data_utils import build_forward_stats, load_development_dataset, split_development_by_date
from metrics import reader_clustered_bootstrap_ci
from structured_models import (
    build_pca_embeddings,
    evaluate_structured,
    extract_features_with_custom_emb,
    fit_structured_model,
    fit_train_eigenbasis,
    pack_structured_data,
    standardize_feature_lists,
)

DATA_DIR = PROJ_DIR / "news-research-ALR-2026" / "data"
RES_DIR = WORK_DIR / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)

SEED = 20261226
N_BOOT = 2000
SUB_SEEDS = (20261226 + 101, 20261226 + 202, 20261226 + 303)


def subsample_impressions(dev_train, frac: float, seed: int):
    if frac >= 0.999:
        return list(dev_train)
    rng = np.random.default_rng(seed)
    n_keep = int(round(frac * len(dev_train)))
    idx = np.sort(rng.choice(len(dev_train), size=n_keep, replace=False))
    return [dev_train[i] for i in idx]


def build_bundles_for_subset(sub_train, dev_val, dev_late, ds, smooth_news: float = 20.0):
    """Build strictly leakage-free raw-384, Center-384, and PCA-128 bundles ONLY from `sub_train`."""
    mean_vec, evals, evecs = fit_train_eigenbasis(sub_train, ds.embeddings)
    snaps = build_forward_stats(sub_train, ds, eval_dates=(20191113, 20191114))

    def pack_for_emb(emb):
        X_tr_r = extract_features_with_custom_emb(sub_train, ds, snaps, custom_emb=emb, smooth_news=smooth_news)
        X_va_r = extract_features_with_custom_emb(dev_val, ds, snaps, custom_emb=emb, smooth_news=smooth_news)
        X_la_r = extract_features_with_custom_emb(dev_late, ds, snaps, custom_emb=emb, smooth_news=smooth_news)
        X_tr, (X_va, X_la), _, _ = standardize_feature_lists(X_tr_r, [X_va_r, X_la_r])
        return (
            pack_structured_data(sub_train, X_tr, emb),
            pack_structured_data(dev_val, X_va, emb),
            pack_structured_data(dev_late, X_la, emb),
        )

    emb_cen = build_pca_embeddings(ds.embeddings, mean_vec, evecs, 384)
    emb_128 = build_pca_embeddings(ds.embeddings, mean_vec, evecs, 128)
    eye_128 = np.eye(128, dtype=np.float32)

    raw_packs = pack_for_emb(ds.embeddings)
    cen_packs = pack_for_emb(emb_cen)
    p128_packs = pack_for_emb(emb_128)

    tr_users = {x.user_id for x in sub_train}
    tr_news = {int(n) for x in sub_train for n in x.cand_news}
    unseen_ratio = float(np.mean([x.user_id not in tr_users for x in dev_val]))
    cold_exp = sum(1 for x in dev_val for n in x.cand_news if int(n) not in tr_news)
    tot_exp = sum(len(x.cand_news) for x in dev_val)
    cold_clk = sum(1 for x in dev_val for n, y in zip(x.cand_news, x.cand_clicks) if y == 1 and int(n) not in tr_news)
    tot_clk = sum(int(x.cand_clicks.sum()) for x in dev_val)
    stats = {
        "n_train_imps": len(sub_train),
        "n_train_users": len(tr_users),
        "n_train_cand_news": len(tr_news),
        "val_unseen_reader_ratio": unseen_ratio,
        "val_cold_cand_exp_ratio": cold_exp / tot_exp,
        "val_cold_click_ratio": cold_clk / tot_clk,
        "train_eff_rank": float((evals.sum() ** 2) / np.sum(evals ** 2)),
    }
    return {
        "evecs": evecs,
        "emb_cen": emb_cen,
        "emb_128": emb_128,
        "eye_128": eye_128,
        "raw": raw_packs,
        "cen": cen_packs,
        "p128": p128_packs,
        "stats": stats,
    }


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Problem 3 Data Scaling (15% / 35% / 100%) & Small-Sample Adaptation | device={device} ===")

    p2 = json.loads((RES_DIR / "p2_results.json").read_text(encoding="utf-8"))
    p2g = json.loads((RES_DIR / "p2_geometry.json").read_text(encoding="utf-8"))

    # Inherit exact P2 hyperparameters
    lp_raw = float(p2["full_models"]["L1"]["lam_prior"])             # 0.01
    li_l2_raw = float(p2["full_models"]["L2"]["lam_int"])            # 0.0001
    li_r16 = float(p2["l3_res_ranks"]["L3_res_r16"]["lam_int"])      # 0.0005
    li_r64 = float(p2["l3_res_ranks"]["L3_res_r64"]["lam_int"])      # 0.002
    lp_128 = float(p2g["pca128_supervised"]["PCA128_L1"]["lam_prior"])  # 0.1
    li_128 = float(p2g["pca128_supervised"]["PCA128_L2"]["lam_int"])    # 0.003
    print(
        f"Inherited P2 locked HPs: lp_128={lp_128}, li_128={li_128}, "
        f"lp_raw={lp_raw}, li_l2_raw={li_l2_raw}, li_r16={li_r16}, li_r64={li_r64}"
    )

    ds = load_development_dataset(DATA_DIR)
    dev_train, dev_val, dev_late = split_development_by_date(ds.impressions)
    val_uids = [x.user_id for x in dev_val]
    late_uids = [x.user_id for x in dev_late]

    # Spectrum specs: (name, space, mode, rank, lp, li, ep, bs, lr, dr)
    spectrum = [
        ("L0_raw", "raw", "L0", 0, 0.0, 0.0, 15, 128, 1e-2, 0.0),
        ("Center_384", "cen", "L0", 0, 0.0, 0.0, 15, 128, 1e-2, 0.0),
        ("PCA_128", "p128", "L0", 0, 0.0, 0.0, 15, 128, 1e-2, 0.0),
        ("PCA128_L1", "p128", "L1", 0, lp_128, 0.0, 15, 128, 8e-3, 0.15),
        ("PCA128_L2", "p128", "L2", 0, lp_128, li_128, 15, 128, 8e-3, 0.15),
        ("L2_raw", "raw", "L2", 0, lp_raw, li_l2_raw, 15, 128, 8e-3, 0.15),
        ("L3_res_r16", "raw", "L3_res", 16, lp_raw, li_r16, 12, 64, 4e-3, 0.20),
        ("L3_res_r64", "raw", "L3_res", 64, lp_raw, li_r64, 12, 64, 4e-3, 0.20),
    ]

    # ------------------------------------------------------------------
    # BLOCK 1: Scaling across 15%, 35%, 100% (3 seeds for 15%/35%, 1 for 100%)
    # ------------------------------------------------------------------
    scaling_summary: Dict[str, dict] = {}
    subset_stats_all: Dict[str, list] = {}
    primary_val_arrs: Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray]]] = {}
    primary_late_arrs: Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray]]] = {}

    for frac_label, frac, seeds_use in [
        ("15pct", 0.15, SUB_SEEDS),
        ("35pct", 0.35, SUB_SEEDS),
        ("100pct", 1.00, (SEED,)),
    ]:
        print(f"\n[Block 1 | {frac_label}] Running 8-model spectrum across {len(seeds_use)} seed(s)...")
        scaling_summary[frac_label] = {}
        subset_stats_all[frac_label] = []
        primary_val_arrs[frac_label] = {}
        primary_late_arrs[frac_label] = {}
        per_model_runs: Dict[str, list] = {s[0]: [] for s in spectrum}

        for s_idx, s_seed in enumerate(seeds_use):
            sub_tr = subsample_impressions(dev_train, frac, s_seed)
            b = build_bundles_for_subset(sub_tr, dev_val, dev_late, ds, smooth_news=20.0)
            subset_stats_all[frac_label].append(b["stats"])
            if s_idx == 0:
                st = b["stats"]
                print(
                    f"  Subset (seed 0): n_train={st['n_train_imps']:,}, "
                    f"val_unseen={100*st['val_unseen_reader_ratio']:.1f}%, "
                    f"val_cold_exp={100*st['val_cold_cand_exp_ratio']:.1f}%, "
                    f"val_cold_clk={100*st['val_cold_click_ratio']:.1f}%"
                )

            bs_mult = 0.5 if frac <= 0.2 else 1.0
            for name, space, mode, r, lp, li, ep, bs, lr, dr in spectrum:
                if space == "raw":
                    emb_u, ev_u, (tr_p, va_p, la_p) = ds.embeddings, b["evecs"], b["raw"]
                elif space == "cen":
                    emb_u, ev_u, (tr_p, va_p, la_p) = b["emb_cen"], b["evecs"], b["cen"]
                else:
                    emb_u, ev_u, (tr_p, va_p, la_p) = b["emb_128"], b["eye_128"], b["p128"]

                bs_u = max(32, int(bs * bs_mult))
                m, info, n10_a, auc_a = fit_structured_model(
                    emb_u, ev_u, tr_p, va_p, mode, device,
                    rank=r, lam_prior=lp, lam_int=li, epochs=ep, batch_size=bs_u,
                    lr=lr, dropout=dr, patience=4, seed=s_seed,
                )
                la_n10, la_auc = None, None
                if s_idx == 0:
                    la_aucs, _, _, la_n10s, _ = evaluate_structured(m, la_p, device)
                    la_n10, la_auc = float(la_n10s.mean()), float(la_aucs.mean())
                    primary_val_arrs[frac_label][name] = (n10_a, auc_a)
                    primary_late_arrs[frac_label][name] = (la_n10s, la_aucs)

                per_model_runs[name].append(
                    {
                        "seed": s_seed,
                        "params": info["params"],
                        "best_epoch": info["best_epoch"],
                        "val_AUC": info["val"]["AUC"],
                        "val_MRR": info["val"]["MRR"],
                        "val_nDCG5": info["val"]["nDCG@5"],
                        "val_nDCG10": info["val"]["nDCG@10"],
                        "train_nDCG10": info["train_eval"]["nDCG@10"],
                        "gen_gap_nDCG10": info["train_eval"]["gen_gap_nDCG10"],
                        "late_nDCG10": la_n10,
                        "late_AUC": la_auc,
                    }
                )

        for name, runs in per_model_runs.items():
            n10s = [x["val_nDCG10"] for x in runs]
            aucs = [x["val_AUC"] for x in runs]
            mrrs = [x["val_MRR"] for x in runs]
            gaps = [x["gen_gap_nDCG10"] for x in runs]
            scaling_summary[frac_label][name] = {
                "params": runs[0]["params"],
                "val_nDCG10_mean": float(np.mean(n10s)),
                "val_nDCG10_std": float(np.std(n10s, ddof=1)) if len(n10s) > 1 else 0.0,
                "val_AUC_mean": float(np.mean(aucs)),
                "val_AUC_std": float(np.std(aucs, ddof=1)) if len(aucs) > 1 else 0.0,
                "val_MRR_mean": float(np.mean(mrrs)),
                "gen_gap_mean": float(np.mean(gaps)),
                "seed0_late_nDCG10": runs[0]["late_nDCG10"],
                "seed0_late_AUC": runs[0]["late_AUC"],
                "runs": runs,
            }
            print(
                f"  [{frac_label:<6} {name:<12}] AUC={np.mean(aucs):.4f}±{scaling_summary[frac_label][name]['val_AUC_std']:.4f} | "
                f"nDCG10={np.mean(n10s):.4f}±{scaling_summary[frac_label][name]['val_nDCG10_std']:.4f} | "
                f"gap={np.mean(gaps):+.4f} | late={runs[0]['late_nDCG10']:.4f}"
            )

    # ------------------------------------------------------------------
    # BLOCK 2: Small-Sample Method Adjustments (Before vs. After on 15% & 35%)
    # ------------------------------------------------------------------
    adjustments_out: Dict[str, dict] = {}
    for frac_label, frac in [("15pct", 0.15), ("35pct", 0.35)]:
        print(f"\n[Block 2 | {frac_label}] Small-Sample Adjustments (Before vs. After across 3 seeds)")
        reg_mult = 5.0 if frac <= 0.2 else 2.5
        smooth_adj = 60.0 if frac <= 0.2 else 40.0
        dr_adj = 0.35 if frac <= 0.2 else 0.25

        # Compare two "Before" baselines (P2's highest-capacity L3_res_r64 AND P2's final winner PCA128_L2)
        # against systematic small-sample adjustments:
        # (name, space, mode, rank, lp, li, dr, smooth, pat, lr)
        adj_configs = [
            ("Before_L3_r64", "raw", "L3_res", 64, lp_raw, li_r64, 0.20, 20.0, 4, 4e-3),
            ("Adj1_L3_StrongReg_r4", "raw", "L3_res", 4, lp_raw * reg_mult, li_r64 * reg_mult, dr_adj, smooth_adj, 3, 3e-3),
            ("Before_PCA128_L2", "p128", "L2", 0, lp_128, li_128, 0.15, 20.0, 4, 8e-3),
            ("Adj2_PCA128_L2_StrongReg", "p128", "L2", 0, lp_128 * reg_mult, li_128 * reg_mult, dr_adj, 20.0, 3, 6e-3),
            ("Adj3_PCA128_L2_SmoothPop", "p128", "L2", 0, lp_128, li_128, 0.15, smooth_adj, 4, 8e-3),
            ("Adj4_PCA128_L2_Combined", "p128", "L2", 0, lp_128 * reg_mult, li_128 * reg_mult, dr_adj, smooth_adj, 3, 6e-3),
            ("Adj5_StepDown_PCA128", "p128", "L0", 0, 0.0, 0.0, 0.0, smooth_adj, 3, 1e-2),
            ("Adj6_StepDown_Center384", "cen", "L0", 0, 0.0, 0.0, 0.0, smooth_adj, 3, 1e-2),
        ]

        adj_runs: Dict[str, list] = {c[0]: [] for c in adj_configs}
        s0_val: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        s0_late: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

        for s_idx, s_seed in enumerate(SUB_SEEDS):
            sub_tr = subsample_impressions(dev_train, frac, s_seed)
            b20 = build_bundles_for_subset(sub_tr, dev_val, dev_late, ds, smooth_news=20.0)
            bad = build_bundles_for_subset(sub_tr, dev_val, dev_late, ds, smooth_news=smooth_adj)

            for cname, space, mode, r, lp, li, dr, sm, pat, lr in adj_configs:
                b = b20 if sm == 20.0 else bad
                if space == "raw":
                    emb_u, ev_u, (tr_p, va_p, la_p) = ds.embeddings, b["evecs"], b["raw"]
                elif space == "cen":
                    emb_u, ev_u, (tr_p, va_p, la_p) = b["emb_cen"], b["evecs"], b["cen"]
                else:
                    emb_u, ev_u, (tr_p, va_p, la_p) = b["emb_128"], b["eye_128"], b["p128"]

                bs_u = 32 if (mode == "L3_res" and frac <= 0.2) else 64
                ep_u = 12 if mode == "L3_res" else 15
                m, info, n10_a, auc_a = fit_structured_model(
                    emb_u, ev_u, tr_p, va_p, mode, device,
                    rank=r, lam_prior=lp, lam_int=li, epochs=ep_u, batch_size=bs_u,
                    lr=lr, dropout=dr, patience=pat, seed=s_seed,
                )
                la_n10, la_auc = None, None
                if s_idx == 0:
                    la_aucs, _, _, la_n10s, _ = evaluate_structured(m, la_p, device)
                    la_n10, la_auc = float(la_n10s.mean()), float(la_aucs.mean())
                    s0_val[cname] = (n10_a, auc_a)
                    s0_late[cname] = (la_n10s, la_aucs)

                adj_runs[cname].append(
                    {
                        "seed": s_seed,
                        "params": info["params"],
                        "best_epoch": info["best_epoch"],
                        "val_AUC": info["val"]["AUC"],
                        "val_nDCG10": info["val"]["nDCG@10"],
                        "gen_gap_nDCG10": info["train_eval"]["gen_gap_nDCG10"],
                        "late_nDCG10": la_n10,
                        "late_AUC": la_auc,
                    }
                )

        summary_f = {}
        ref_l3_n10, ref_l3_auc = s0_val["Before_L3_r64"]
        ref_p2_n10, ref_p2_auc = s0_val["Before_PCA128_L2"]
        ref_l3_la, _ = s0_late["Before_L3_r64"]
        ref_p2_la, _ = s0_late["Before_PCA128_L2"]

        for cname, runs in adj_runs.items():
            n10s = [x["val_nDCG10"] for x in runs]
            aucs = [x["val_AUC"] for x in runs]
            gaps = [x["gen_gap_nDCG10"] for x in runs]
            ci_vs_l3 = reader_clustered_bootstrap_ci(s0_val[cname][0] - ref_l3_n10, val_uids, n_boot=N_BOOT, seed=SEED)
            ci_vs_p2 = reader_clustered_bootstrap_ci(s0_val[cname][0] - ref_p2_n10, val_uids, n_boot=N_BOOT, seed=SEED)
            ci_vs_l3_la = reader_clustered_bootstrap_ci(s0_late[cname][0] - ref_l3_la, late_uids, n_boot=N_BOOT, seed=SEED)
            ci_vs_p2_la = reader_clustered_bootstrap_ci(s0_late[cname][0] - ref_p2_la, late_uids, n_boot=N_BOOT, seed=SEED)
            summary_f[cname] = {
                "params": runs[0]["params"],
                "val_nDCG10_mean": float(np.mean(n10s)),
                "val_nDCG10_std": float(np.std(n10s, ddof=1)),
                "val_AUC_mean": float(np.mean(aucs)),
                "val_AUC_std": float(np.std(aucs, ddof=1)),
                "gen_gap_mean": float(np.mean(gaps)),
                "seed0_late_nDCG10": runs[0]["late_nDCG10"],
                "seed0_late_AUC": runs[0]["late_AUC"],
                "seed0_vs_BeforeL3_val_nDCG10": ci_vs_l3,
                "seed0_vs_BeforePCA128L2_val_nDCG10": ci_vs_p2,
                "seed0_vs_BeforeL3_late_nDCG10": ci_vs_l3_la,
                "seed0_vs_BeforePCA128L2_late_nDCG10": ci_vs_p2_la,
                "runs": runs,
            }
            print(
                f"  [{frac_label} {cname:<25}] AUC={np.mean(aucs):.4f}±{np.std(aucs,ddof=1):.4f} | "
                f"nDCG10={np.mean(n10s):.4f}±{np.std(n10s,ddof=1):.4f} | gap={np.mean(gaps):+.4f} | "
                f"late={runs[0]['late_nDCG10']:.4f} | s0_vs_L3={ci_vs_l3['mean']:+.4f} | s0_vs_P2={ci_vs_p2['mean']:+.4f}"
            )
        adjustments_out[frac_label] = summary_f

    # Paired bootstrap on primary seed at each scale: key models vs L0_raw AND vs PCA128_L2
    paired_by_scale = {}
    for frac_label in ("15pct", "35pct", "100pct"):
        paired_by_scale[frac_label] = {}
        l0_n10, l0_auc = primary_val_arrs[frac_label]["L0_raw"]
        p2_n10, p2_auc = primary_val_arrs[frac_label]["PCA128_L2"]
        for name in ("Center_384", "PCA_128", "PCA128_L1", "PCA128_L2", "L2_raw", "L3_res_r16", "L3_res_r64"):
            a_n10, a_auc = primary_val_arrs[frac_label][name]
            paired_by_scale[frac_label][f"{name}_minus_L0_raw"] = {
                "nDCG10": reader_clustered_bootstrap_ci(a_n10 - l0_n10, val_uids, n_boot=N_BOOT, seed=SEED),
                "AUC": reader_clustered_bootstrap_ci(a_auc - l0_auc, val_uids, n_boot=N_BOOT, seed=SEED),
            }
            if name != "PCA128_L2":
                paired_by_scale[frac_label][f"{name}_minus_PCA128_L2"] = {
                    "nDCG10": reader_clustered_bootstrap_ci(a_n10 - p2_n10, val_uids, n_boot=N_BOOT, seed=SEED),
                    "AUC": reader_clustered_bootstrap_ci(a_auc - p2_auc, val_uids, n_boot=N_BOOT, seed=SEED),
                }

    out_path = RES_DIR / "p3_results.json"
    out_path.write_text(
        json.dumps(
            {
                "subset_stats": subset_stats_all,
                "scaling_summary": scaling_summary,
                "paired_by_scale_seed0": paired_by_scale,
                "adjustments": adjustments_out,
                "elapsed_sec": time.time() - t0,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved Problem 3 results to {out_path} ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
