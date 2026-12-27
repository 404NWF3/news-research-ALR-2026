"""Problem 2 complete experiment suite on GPU.

Executes all required Problem 2 analyses strictly on `development`:
  - dev_train (11/09-11/12, 19,321 imps) -> training
  - dev_val   (11/13, 6,327 imps)        -> model selection, ablations, Full vs Last5, seen vs unseen
  - dev_late  (11/14, 6,049 imps)        -> strictly untouched during selection; one-shot temporal check!
  - E1 & E2   (11/15)                    -> NEVER accessed!

Blocks:
  1. Model Selection Spectrum on Full History (dev_val):
     - L0 (Listwise 14 params, matched loss baseline)
     - PCA-k (k in {16, 32, 64, 128}, Alternative Explanation 1: unsupervised denoising)
     - L1 (384-d global content prior + L2 grid, Alternative Explanation 2: topic bias vs interaction)
     - L2 (384-d spectral diagonal reweighting on dev_train eigenbasis + L1 + L2 grid)
     - L3_bilin(r) (residual low-rank bilinear Delta_W = U V^T, r in {4,8,16,32,64})
     - L3_res(r)   (zero-init residual low-rank adapter e' = norm(e + B A e) multi-granularity, r in {4,8,16,32,64})
  2. Full History vs Last-5 History (paired comparison across L0, PCA-32, L1, L2, L3_bilin*, L3_res*)
     with 2,000-resample reader-clustered bootstrap 95% CIs + subgroup breakdown (L<=5 vs L>5).
  3. Seen (75.8%) vs Unseen (24.2%) Readers + Cold-Start vs Warm-Only News + History Length Buckets
     with formal reader-clustered subgroup-difference 95% CIs.
  4. Spectral Diagnostic of L2 learned delta_k across principal axes 1..384 (linking back to P1 Fig. 3a!).
  5. Locked One-Shot Temporal Stability Check on Untouched `dev_late` (11/14, 6,049 imps):
     - Primary: 2-day-ahead locked models with dev_train snapshots (zero refit)
     - Sensitivity: same locked models with 1-day-refreshed (dev_train + dev_val) forward snapshots.

Saves: p2_p3_work/results/p2_results.json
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

from data_utils import (
    build_forward_stats,
    load_development_dataset,
    split_development_by_date,
)
from metrics import (
    reader_clustered_bootstrap_ci,
    reader_clustered_subgroup_diff_ci,
)
from structured_models import (
    build_pca_embeddings,
    evaluate_structured,
    extract_features_with_custom_emb,
    fit_structured_model,
    fit_train_eigenbasis,
    pack_structured_data,
    standardize_feature_lists,
    truncate_impressions_history,
)

DATA_DIR = PROJ_DIR / "news-research-ALR-2026" / "data"
RES_DIR = WORK_DIR / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)

SEED = 20261226
N_BOOT = 2000


def select_best_over_grid(
    label: str,
    embeddings: np.ndarray,
    evecs: np.ndarray,
    tr_packed,
    va_packed,
    mode: str,
    device: torch.device,
    grid: List[Tuple[int, float, float]],
    epochs: int = 14,
    batch_size: int = 128,
    lr: float = 8e-3,
    dropout: float = 0.15,
):
    best_model = None
    best_info = None
    best_n10_a = None
    best_auc_a = None
    grid_log = []
    for rank, lam_p, lam_i in grid:
        m, info, n10_a, auc_a = fit_structured_model(
            embeddings=embeddings,
            evecs=evecs,
            tr_packed=tr_packed,
            va_packed=va_packed,
            mode=mode,
            device=device,
            rank=rank,
            lam_prior=lam_p,
            lam_int=lam_i,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            dropout=dropout,
            patience=4,
            seed=SEED,
        )
        grid_log.append(
            {
                "rank": rank,
                "lam_prior": lam_p,
                "lam_int": lam_i,
                "best_epoch": info["best_epoch"],
                "val_AUC": info["val"]["AUC"],
                "val_MRR": info["val"]["MRR"],
                "val_nDCG5": info["val"]["nDCG@5"],
                "val_nDCG10": info["val"]["nDCG@10"],
                "train_nDCG10": info["train_eval"]["nDCG@10"],
                "gen_gap_nDCG10": info["train_eval"]["gen_gap_nDCG10"],
            }
        )
        if best_info is None or info["val"]["nDCG@10"] > best_info["val"]["nDCG@10"]:
            best_model, best_info, best_n10_a, best_auc_a = m, info, n10_a, auc_a
    print(
        f"  [{label:<20}] params={best_info['params']:>6,} | best=(r={best_info['rank']}, lp={best_info['lam_prior']}, li={best_info['lam_int']}, ep={best_info['best_epoch']}) | "
        f"AUC={best_info['val']['AUC']:.4f} MRR={best_info['val']['MRR']:.4f} "
        f"nDCG@5={best_info['val']['nDCG@5']:.4f} nDCG@10={best_info['val']['nDCG@10']:.4f} "
        f"(gap={best_info['train_eval']['gen_gap_nDCG10']:+.4f})"
    )
    best_info["grid_log"] = grid_log
    return best_model, best_info, best_n10_a, best_auc_a


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Problem 2 Structured High-Dimensional Model Selection | device={device} ===")

    ds = load_development_dataset(DATA_DIR)
    dev_train, dev_val, dev_late = split_development_by_date(ds.impressions)
    print(f"Split: dev_train={len(dev_train):,}, dev_val={len(dev_val):,}, dev_late={len(dev_late):,} (strictly locked during selection)")

    # Training eigenbasis strictly on dev_train news
    mean_vec, evals, evecs = fit_train_eigenbasis(dev_train, ds.embeddings)

    # Forward behavior snapshots:
    # - Primary locked snapshots (using ONLY dev_train 11/09-11/12) for dev_train, dev_val, AND dev_late (2-day-ahead!)
    snaps_locked = build_forward_stats(dev_train, ds, eval_dates=(20191113, 20191114))
    # - Sensitivity snapshots for dev_late ONLY using dev_train + dev_val (strictly < 11/14)
    snaps_late_refreshed = build_forward_stats(dev_train + dev_val, ds, eval_dates=(20191114,))

    # Build FULL history datasets
    X_tr_raw = extract_features_with_custom_emb(dev_train, ds, snaps_locked)
    X_va_raw = extract_features_with_custom_emb(dev_val, ds, snaps_locked)
    X_la_raw = extract_features_with_custom_emb(dev_late, ds, snaps_locked)
    X_la_ref_raw = extract_features_with_custom_emb(dev_late, ds, snaps_late_refreshed)
    X_tr, (X_va, X_la, X_la_ref), _, _ = standardize_feature_lists(X_tr_raw, [X_va_raw, X_la_raw, X_la_ref_raw])

    tr_pack = pack_structured_data(dev_train, X_tr, ds.embeddings)
    va_pack = pack_structured_data(dev_val, X_va, ds.embeddings)
    la_pack = pack_structured_data(dev_late, X_la, ds.embeddings)
    la_ref_pack = pack_structured_data(dev_late, X_la_ref, ds.embeddings)

    # Build LAST-5 history datasets (strictly truncated on train, val, and late!)
    tr_l5_imps = truncate_impressions_history(dev_train, 5)
    va_l5_imps = truncate_impressions_history(dev_val, 5)
    la_l5_imps = truncate_impressions_history(dev_late, 5)
    X_tr5_raw = extract_features_with_custom_emb(tr_l5_imps, ds, snaps_locked)
    X_va5_raw = extract_features_with_custom_emb(va_l5_imps, ds, snaps_locked)
    X_la5_raw = extract_features_with_custom_emb(la_l5_imps, ds, snaps_locked)
    X_tr5, (X_va5, X_la5), _, _ = standardize_feature_lists(X_tr5_raw, [X_va5_raw, X_la5_raw])

    tr5_pack = pack_structured_data(tr_l5_imps, X_tr5, ds.embeddings)
    va5_pack = pack_structured_data(va_l5_imps, X_va5, ds.embeddings)
    la5_pack = pack_structured_data(la_l5_imps, X_la5, ds.embeddings)

    # Subgroup masks on dev_val and dev_late
    train_users = {x.user_id for x in dev_train}
    train_news = {int(n) for x in dev_train for n in x.cand_news}
    val_uids = [x.user_id for x in dev_val]
    late_uids = [x.user_id for x in dev_late]

    val_seen = np.array([x.user_id in train_users for x in dev_val], dtype=bool)
    val_unseen = ~val_seen
    val_cold_click = np.array([any(int(n) not in train_news for n in x.cand_news[x.cand_clicks == 1]) for x in dev_val], dtype=bool)
    val_warm_only = ~val_cold_click
    val_hlens = np.array([len(x.history) for x in dev_val])

    late_seen = np.array([x.user_id in train_users for x in dev_late], dtype=bool)
    late_unseen = ~late_seen
    late_cold_click = np.array([any(int(n) not in train_news for n in x.cand_news[x.cand_clicks == 1]) for x in dev_late], dtype=bool)
    late_hlens = np.array([len(x.history) for x in dev_late])

    # ------------------------------------------------------------------
    # BLOCK 1: Full History Model Selection Spectrum (dev_val)
    # ------------------------------------------------------------------
    print("\n[Block 1] Full History Model Selection Spectrum (dev_train -> dev_val)")
    full_models: Dict[str, dict] = {}
    full_objs: Dict[str, torch.nn.Module] = {}
    full_n10: Dict[str, np.ndarray] = {}
    full_auc: Dict[str, np.ndarray] = {}

    # 1A. L0 (Listwise matched 14-param baseline)
    m_l0, info_l0, n10_l0, auc_l0 = select_best_over_grid(
        "L0_listwise", ds.embeddings, evecs, tr_pack, va_pack, "L0", device,
        grid=[(0, 0.0, 0.0)], epochs=15, lr=1e-2, dropout=0.0,
    )
    full_models["L0"] = info_l0; full_objs["L0"] = m_l0; full_n10["L0"] = n10_l0; full_auc["L0"] = auc_l0

    # 1B. Alternative Explanation 1: Unsupervised PCA-k truncation (k in {16, 32, 64, 128})
    pca_results = {}
    pca_packs_late = {}
    pca_models_obj = {}
    for k in (16, 32, 64, 128):
        emb_k = build_pca_embeddings(ds.embeddings, mean_vec, evecs, k)
        Xp_tr_r = extract_features_with_custom_emb(dev_train, ds, snaps_locked, custom_emb=emb_k)
        Xp_va_r = extract_features_with_custom_emb(dev_val, ds, snaps_locked, custom_emb=emb_k)
        Xp_la_r = extract_features_with_custom_emb(dev_late, ds, snaps_locked, custom_emb=emb_k)
        Xp_tr, (Xp_va, Xp_la), _, _ = standardize_feature_lists(Xp_tr_r, [Xp_va_r, Xp_la_r])
        pk_tr = pack_structured_data(dev_train, Xp_tr, emb_k)
        pk_va = pack_structured_data(dev_val, Xp_va, emb_k)
        pk_la = pack_structured_data(dev_late, Xp_la, emb_k)
        mk, ik, n10k, auck = select_best_over_grid(
            f"PCA-{k}", emb_k, evecs, pk_tr, pk_va, "L0", device,
            grid=[(0, 0.0, 0.0)], epochs=15, lr=1e-2, dropout=0.0,
        )
        pca_results[f"PCA_{k}"] = ik
        full_n10[f"PCA_{k}"] = n10k
        full_auc[f"PCA_{k}"] = auck
        pca_packs_late[f"PCA_{k}"] = pk_la
        pca_models_obj[f"PCA_{k}"] = mk

    # 1C. L1 (Global 384-d Content Prior + L2 penalty grid)
    lam_grid_l1 = [(0, lp, 0.0) for lp in (1e-4, 5e-4, 1e-3, 3e-3, 1e-2)]
    m_l1, info_l1, n10_l1, auc_l1 = select_best_over_grid(
        "L1_content_prior", ds.embeddings, evecs, tr_pack, va_pack, "L1", device,
        grid=lam_grid_l1, epochs=15, lr=8e-3, dropout=0.15,
    )
    full_models["L1"] = info_l1; full_objs["L1"] = m_l1; full_n10["L1"] = n10_l1; full_auc["L1"] = auc_l1
    best_lp = info_l1["lam_prior"]

    # 1D. L2 (Spectral Diagonal Reweighting on dev_train eigenbasis + L1)
    lam_grid_l2 = [(0, best_lp, li) for li in (1e-4, 5e-4, 1e-3, 3e-3, 1e-2)]
    m_l2, info_l2, n10_l2, auc_l2 = select_best_over_grid(
        "L2_spectral_diag", ds.embeddings, evecs, tr_pack, va_pack, "L2", device,
        grid=lam_grid_l2, epochs=15, lr=8e-3, dropout=0.15,
    )
    full_models["L2"] = info_l2; full_objs["L2"] = m_l2; full_n10["L2"] = n10_l2; full_auc["L2"] = auc_l2

    # Save L2 learned diagonal weights delta_k across principal axes 1..384 (for spectral plot!)
    l2_delta = m_l2.delta_diag.detach().cpu().numpy().tolist()

    # 1E. L3_bilin(r): Residual Low-Rank Bilinear Delta_W = U V_lr^T across r in {4,8,16,32,64}
    l3_bilin_ranks = {}
    best_l3b_key, best_l3b_val = None, -1.0
    for r in (4, 8, 16, 32, 64):
        grid_r = [(r, best_lp, li) for li in (5e-4, 2e-3, 1e-2)]
        mr, ir, n10r, aucr = select_best_over_grid(
            f"L3_bilin(r={r})", ds.embeddings, evecs, tr_pack, va_pack, "L3_bilin", device,
            grid=grid_r, epochs=15, lr=6e-3, dropout=0.2,
        )
        key = f"L3_bilin_r{r}"
        l3_bilin_ranks[key] = ir
        full_objs[key] = mr; full_n10[key] = n10r; full_auc[key] = aucr
        if ir["val"]["nDCG@10"] > best_l3b_val:
            best_l3b_val = ir["val"]["nDCG@10"]
            best_l3b_key = key

    # 1F. L3_res(r): Zero-init Residual Low-Rank Adapter e' = norm(e + B A e) with multi-granularity matching
    l3_res_ranks = {}
    best_l3r_key, best_l3r_val = None, -1.0
    for r in (4, 8, 16, 32, 64):
        grid_r = [(r, best_lp, li) for li in (5e-4, 2e-3, 1e-2)]
        mr, ir, n10r, aucr = select_best_over_grid(
            f"L3_res(r={r})", ds.embeddings, evecs, tr_pack, va_pack, "L3_res", device,
            grid=grid_r, epochs=12, batch_size=64, lr=4e-3, dropout=0.2,
        )
        key = f"L3_res_r{r}"
        l3_res_ranks[key] = ir
        full_objs[key] = mr; full_n10[key] = n10r; full_auc[key] = aucr
        if ir["val"]["nDCG@10"] > best_l3r_val:
            best_l3r_val = ir["val"]["nDCG@10"]
            best_l3r_key = key

    # Pick overall best structured model on dev_val strictly by nDCG@10
    cand_best = {
        "L0": full_models["L0"]["val"]["nDCG@10"],
        "L1": full_models["L1"]["val"]["nDCG@10"],
        "L2": full_models["L2"]["val"]["nDCG@10"],
        best_l3b_key: l3_bilin_ranks[best_l3b_key]["val"]["nDCG@10"],
        best_l3r_key: l3_res_ranks[best_l3r_key]["val"]["nDCG@10"],
    }
    winner_key = max(cand_best, key=cand_best.get)
    print(f"\n  >>> Selected Best Model on dev_val: {winner_key} (nDCG@10 = {cand_best[winner_key]:.4f}) <<<")

    # ------------------------------------------------------------------
    # BLOCK 2: Full History vs Last-5 History (dev_val)
    # ------------------------------------------------------------------
    print("\n[Block 2] Last-5 History Counterpart Models (dev_train_last5 -> dev_val_last5)")
    last5_models: Dict[str, dict] = {}
    last5_objs: Dict[str, torch.nn.Module] = {}
    last5_n10: Dict[str, np.ndarray] = {}
    last5_auc: Dict[str, np.ndarray] = {}

    # Fit matched models on Last-5 history using their selected hyperparameters from Block 1
    best_r_b = l3_bilin_ranks[best_l3b_key]["rank"]
    best_li_b = l3_bilin_ranks[best_l3b_key]["lam_int"]
    best_r_r = l3_res_ranks[best_l3r_key]["rank"]
    best_li_r = l3_res_ranks[best_l3r_key]["lam_int"]

    l5_specs = [
        ("L0", "L0", 0, 0.0, 0.0, 15, 128, 1e-2, 0.0),
        ("L1", "L1", 0, best_lp, 0.0, 15, 128, 8e-3, 0.15),
        ("L2", "L2", 0, best_lp, info_l2["lam_int"], 15, 128, 8e-3, 0.15),
        (best_l3b_key, "L3_bilin", best_r_b, best_lp, best_li_b, 15, 128, 6e-3, 0.2),
        (best_l3r_key, "L3_res", best_r_r, best_lp, best_li_r, 12, 64, 4e-3, 0.2),
    ]
    for name, mode, r, lp, li, ep, bs, lr, dr in l5_specs:
        m5, i5, n10_5, auc_5 = fit_structured_model(
            ds.embeddings, evecs, tr5_pack, va5_pack, mode, device,
            rank=r, lam_prior=lp, lam_int=li, epochs=ep, batch_size=bs, lr=lr, dropout=dr, patience=4, seed=SEED,
        )
        last5_models[name] = i5; last5_objs[name] = m5; last5_n10[name] = n10_5; last5_auc[name] = auc_5
        ci_fl = reader_clustered_bootstrap_ci(full_n10[name] - n10_5, val_uids, n_boot=N_BOOT, seed=SEED)
        i5["full_minus_last5_nDCG10"] = ci_fl
        print(
            f"  [{name:<18} Last5] AUC={i5['val']['AUC']:.4f} nDCG@10={i5['val']['nDCG@10']:.4f} | "
            f"Full-Last5 = {ci_fl['mean']:+.4f} [{ci_fl['ci_low']:+.4f}, {ci_fl['ci_high']:+.4f}]"
        )

    # ------------------------------------------------------------------
    # BLOCK 3: Paired Bootstrap Tests & Subgroup Decomposition on dev_val
    # ------------------------------------------------------------------
    print("\n[Block 3] Paired Bootstrap Tests & Seen/Unseen/Cold/History Decomposition (dev_val)")
    paired_val = {}
    compare_pairs = [
        ("PCA_32", "L0"),
        ("PCA_64", "L0"),
        ("L1", "L0"),
        ("L2", "L0"),
        ("L2", "L1"),
        (best_l3b_key, "L0"),
        (best_l3b_key, "L1"),
        (best_l3r_key, "L0"),
        (best_l3r_key, "L1"),
        (best_l3r_key, "L2"),
        (best_l3r_key, best_l3b_key),
    ]
    for a, b in compare_pairs:
        cn = reader_clustered_bootstrap_ci(full_n10[a] - full_n10[b], val_uids, n_boot=N_BOOT, seed=SEED)
        ca = reader_clustered_bootstrap_ci(full_auc[a] - full_auc[b], val_uids, n_boot=N_BOOT, seed=SEED)
        paired_val[f"{a}_minus_{b}"] = {"nDCG10": cn, "AUC": ca}
        print(
            f"  {a:<14} - {b:<14}: dAUC={ca['mean']:+.4f} [{ca['ci_low']:+.4f}, {ca['ci_high']:+.4f}] | "
            f"dnDCG@10={cn['mean']:+.4f} [{cn['ci_low']:+.4f}, {cn['ci_high']:+.4f}]"
        )

    # Detailed subgroup breakdown on dev_val for core models
    core_keys = ["L0", "L1", "L2", best_l3b_key, best_l3r_key]
    subgroups_val = {}
    val_masks = {
        "overall": np.ones(len(dev_val), dtype=bool),
        "seen": val_seen,
        "unseen": val_unseen,
        "cold_click": val_cold_click,
        "warm_only": val_warm_only,
        "hist_0": val_hlens == 0,
        "hist_1_5": (val_hlens >= 1) & (val_hlens <= 5),
        "hist_6_20": (val_hlens >= 6) & (val_hlens <= 20),
        "hist_gt20": val_hlens > 20,
        "hist_le5": val_hlens <= 5,
        "hist_gt5": val_hlens > 5,
    }
    for k in core_keys:
        subgroups_val[k] = {}
        for mname, msk in val_masks.items():
            subgroups_val[k][mname] = {
                "n": int(msk.sum()),
                "nDCG10": float(full_n10[k][msk].mean()),
                "AUC": float(full_auc[k][msk].mean()),
                "delta_vs_L0_nDCG10": reader_clustered_bootstrap_ci(
                    full_n10[k] - full_n10["L0"], val_uids, mask=msk, n_boot=N_BOOT, seed=SEED
                ) if k != "L0" else None,
            }

    # Formal subgroup-difference CIs for winner vs L0 (unseen - seen; cold - warm; Full-Last5 on L>5 vs L<=5)
    diff_winner = full_n10[winner_key] - full_n10["L0"]
    subgrp_diff_tests = {
        "winner_vs_L0_unseen_minus_seen": reader_clustered_subgroup_diff_ci(
            diff_winner, val_uids, val_unseen, val_seen, n_boot=N_BOOT, seed=SEED
        ),
        "winner_vs_L0_cold_minus_warm": reader_clustered_subgroup_diff_ci(
            diff_winner, val_uids, val_cold_click, val_warm_only, n_boot=N_BOOT, seed=SEED
        ),
        "winner_Full_minus_Last5_gt5_vs_le5": reader_clustered_subgroup_diff_ci(
            full_n10[winner_key] - last5_n10[winner_key], val_uids, val_hlens > 5, val_hlens <= 5, n_boot=N_BOOT, seed=SEED
        ),
    }
    print(f"  Subgroup diff ({winner_key}-L0) unseen - seen: {subgrp_diff_tests['winner_vs_L0_unseen_minus_seen']}")
    print(f"  Subgroup diff ({winner_key}-L0) cold   - warm: {subgrp_diff_tests['winner_vs_L0_cold_minus_warm']}")

    # ------------------------------------------------------------------
    # BLOCK 4: Locked One-Shot Temporal Stability Check on Untouched dev_late (11/14)
    # ------------------------------------------------------------------
    print("\n[Block 4] ONE-SHOT Locked Temporal Check on Untouched dev_late (11/14, N=6,049)")
    late_eval = {"locked_2day_ahead": {}, "refreshed_1day_ahead": {}, "last5_locked": {}}
    late_n10_locked: Dict[str, np.ndarray] = {}
    late_auc_locked: Dict[str, np.ndarray] = {}
    late_n10_last5: Dict[str, np.ndarray] = {}

    for k in core_keys:
        aucs, mrrs, n5s, n10s, vloss = evaluate_structured(full_objs[k], la_pack, device)
        late_n10_locked[k] = n10s; late_auc_locked[k] = aucs
        late_eval["locked_2day_ahead"][k] = {
            "AUC": float(aucs.mean()), "MRR": float(mrrs.mean()),
            "nDCG@5": float(n5s.mean()), "nDCG@10": float(n10s.mean()),
            "seen_nDCG10": float(n10s[late_seen].mean()),
            "unseen_nDCG10": float(n10s[late_unseen].mean()),
            "cold_nDCG10": float(n10s[late_cold_click].mean()),
            "warm_nDCG10": float(n10s[~late_cold_click].mean()),
        }
        # Sensitivity: 1-day-refreshed snapshots (dev_train + dev_val) on same locked weights
        aucs_r, mrrs_r, n5s_r, n10s_r, _ = evaluate_structured(full_objs[k], la_ref_pack, device)
        late_eval["refreshed_1day_ahead"][k] = {
            "AUC": float(aucs_r.mean()), "MRR": float(mrrs_r.mean()),
            "nDCG@5": float(n5s_r.mean()), "nDCG@10": float(n10s_r.mean()),
        }
        # Last-5 locked check on dev_late
        aucs_5, mrrs_5, n5s_5, n10s_5, _ = evaluate_structured(last5_objs[k], la5_pack, device)
        late_n10_last5[k] = n10s_5
        late_eval["last5_locked"][k] = {
            "AUC": float(aucs_5.mean()), "nDCG@10": float(n10s_5.mean()),
            "full_minus_last5": reader_clustered_bootstrap_ci(n10s - n10s_5, late_uids, n_boot=N_BOOT, seed=SEED),
        }
        print(
            f"  [dev_late {k:<14}] 2d-locked: AUC={aucs.mean():.4f} nDCG@10={n10s.mean():.4f} "
            f"(seen={n10s[late_seen].mean():.4f}, unseen={n10s[late_unseen].mean():.4f}) | "
            f"1d-refreshed: nDCG@10={n10s_r.mean():.4f} | Last5: {n10s_5.mean():.4f}"
        )

    # Paired bootstrap on dev_late (2-day locked)
    late_paired = {}
    for a, b in [("L1", "L0"), ("L2", "L0"), (best_l3b_key, "L0"), (best_l3r_key, "L0"), (best_l3r_key, "L1")]:
        cn = reader_clustered_bootstrap_ci(late_n10_locked[a] - late_n10_locked[b], late_uids, n_boot=N_BOOT, seed=SEED)
        ca = reader_clustered_bootstrap_ci(late_auc_locked[a] - late_auc_locked[b], late_uids, n_boot=N_BOOT, seed=SEED)
        late_paired[f"{a}_minus_{b}"] = {"nDCG10": cn, "AUC": ca}
        print(
            f"  [dev_late paired] {a:<12} - {b:<4}: "
            f"dAUC={ca['mean']:+.4f} [{ca['ci_low']:+.4f}, {ca['ci_high']:+.4f}] | "
            f"dnDCG@10={cn['mean']:+.4f} [{cn['ci_low']:+.4f}, {cn['ci_high']:+.4f}]"
        )

    payload = {
        "split_stats": {
            "dev_train_imps": len(dev_train),
            "dev_val_imps": len(dev_val),
            "dev_late_imps": len(dev_late),
            "dev_val_seen_ratio": float(val_seen.mean()),
            "dev_val_unseen_ratio": float(val_unseen.mean()),
            "dev_val_cold_click_imp_ratio": float(val_cold_click.mean()),
            "dev_late_seen_vs_train_ratio": float(late_seen.mean()),
            "dev_late_unseen_vs_train_ratio": float(late_unseen.mean()),
            "dev_late_cold_click_imp_ratio": float(late_cold_click.mean()),
        },
        "best_keys": {
            "best_l3_bilin": best_l3b_key,
            "best_l3_res": best_l3r_key,
            "overall_winner": winner_key,
        },
        "full_models": full_models,
        "pca_models": pca_results,
        "l3_bilin_ranks": l3_bilin_ranks,
        "l3_res_ranks": l3_res_ranks,
        "last5_models": last5_models,
        "paired_val": paired_val,
        "subgroups_val": subgroups_val,
        "subgrp_diff_tests_val": subgrp_diff_tests,
        "l2_spectral_delta": l2_delta,
        "dev_train_evals": evals.tolist(),
        "dev_late_eval": late_eval,
        "dev_late_paired": late_paired,
        "elapsed_sec": time.time() - t0,
    }
    out_path = RES_DIR / "p2_results.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved Problem 2 results to {out_path} ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
