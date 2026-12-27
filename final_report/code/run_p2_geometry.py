"""Problem 2 Deep-Dive: Geometric Decomposition (Mean-Centering vs. PCA-k Truncation)
and Unified Low-Dimensional Supervised Adaptation (PCA-128 + L1 / L2).

Tests strictly on dev_train -> dev_val (model selection) and locked one-shot dev_late (11/14):
  1. Pure Anisotropy Removal (Center-384: k=384) vs. Spectral Truncation (PCA-k for k in {16,32,64,96,128,192,256,384})
     showing exact peak near P1 effective rank = 123.3 / 384!
  2. Combining centered+denoised PCA-128 space with compact supervised adaptation:
     - PCA128_L0  (14 params)
     - PCA128_L1  (14 + 128 = 142 params: content prior in denoised 128-d subspace)
     - PCA128_L2  (14 + 128 + 128 = 270 params: content prior + spectral diagonal in 128-d subspace)
  3. Full vs. Last-5 history, Seen vs. Unseen readers, Cold vs. Warm news, and Locked One-Shot dev_late (11/14)!

Saves: p2_p3_work/results/p2_geometry.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

WORK_DIR = Path(__file__).resolve().parent
PROJ_DIR = WORK_DIR.parent
sys.path.insert(0, str(PROJ_DIR / "p1_work"))
sys.path.insert(0, str(WORK_DIR))

from data_utils import build_forward_stats, load_development_dataset, split_development_by_date
from metrics import reader_clustered_bootstrap_ci, reader_clustered_subgroup_diff_ci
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
SEED = 20261226
N_BOOT = 2000


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Problem 2 Geometric Decomposition & PCA-128 + L1/L2 | device={device} ===")

    ds = load_development_dataset(DATA_DIR)
    dev_train, dev_val, dev_late = split_development_by_date(ds.impressions)
    mean_vec, evals, evecs = fit_train_eigenbasis(dev_train, ds.embeddings)

    # Check anisotropy (average pairwise cosine of random news before vs after centering!)
    rng = np.random.default_rng(SEED)
    used_tr = sorted({int(n) for imp in dev_train for n in imp.cand_news})
    samp = rng.choice(used_tr, size=min(2000, len(used_tr)), replace=False)
    E_raw = ds.embeddings[samp]
    E_cen = build_pca_embeddings(ds.embeddings, mean_vec, evecs, 384)[samp]
    E_128 = build_pca_embeddings(ds.embeddings, mean_vec, evecs, 128)[samp]
    iu = np.triu_indices(len(samp), k=1)
    aniso = {
        "raw_384_mean_cos": float((E_raw @ E_raw.T)[iu].mean()),
        "raw_384_std_cos": float((E_raw @ E_raw.T)[iu].std()),
        "center_384_mean_cos": float((E_cen @ E_cen.T)[iu].mean()),
        "center_384_std_cos": float((E_cen @ E_cen.T)[iu].std()),
        "pca_128_mean_cos": float((E_128 @ E_128.T)[iu].mean()),
        "pca_128_std_cos": float((E_128 @ E_128.T)[iu].std()),
        "mean_vec_norm": float(np.linalg.norm(mean_vec)),
    }
    print(
        f"Anisotropy check: raw mean cos={aniso['raw_384_mean_cos']:.4f} (||mu||={aniso['mean_vec_norm']:.4f}) -> "
        f"center-384={aniso['center_384_mean_cos']:.4f}, pca-128={aniso['pca_128_mean_cos']:.4f}"
    )

    snaps_locked = build_forward_stats(dev_train, ds, eval_dates=(20191113, 20191114))
    snaps_late_ref = build_forward_stats(dev_train + dev_val, ds, eval_dates=(20191114,))

    train_users = {x.user_id for x in dev_train}
    train_news = {int(n) for x in dev_train for n in x.cand_news}
    val_uids = [x.user_id for x in dev_val]
    late_uids = [x.user_id for x in dev_late]
    val_seen = np.array([x.user_id in train_users for x in dev_val], dtype=bool)
    val_unseen = ~val_seen
    val_cold = np.array([any(int(n) not in train_news for n in x.cand_news[x.cand_clicks == 1]) for x in dev_val], dtype=bool)
    val_hlens = np.array([len(x.history) for x in dev_val])
    late_seen = np.array([x.user_id in train_users for x in dev_late], dtype=bool)
    late_unseen = ~late_seen
    late_cold = np.array([any(int(n) not in train_news for n in x.cand_news[x.cand_clicks == 1]) for x in dev_late], dtype=bool)

    # Raw L0 reference (uncentered 384)
    X0_tr_r = extract_features_with_custom_emb(dev_train, ds, snaps_locked)
    X0_va_r = extract_features_with_custom_emb(dev_val, ds, snaps_locked)
    X0_la_r = extract_features_with_custom_emb(dev_late, ds, snaps_locked)
    X0_lar_r = extract_features_with_custom_emb(dev_late, ds, snaps_late_ref)
    X0_tr, (X0_va, X0_la, X0_lar), _, _ = standardize_feature_lists(X0_tr_r, [X0_va_r, X0_la_r, X0_lar_r])
    p0_tr = pack_structured_data(dev_train, X0_tr, ds.embeddings)
    p0_va = pack_structured_data(dev_val, X0_va, ds.embeddings)
    p0_la = pack_structured_data(dev_late, X0_la, ds.embeddings)
    p0_lar = pack_structured_data(dev_late, X0_lar, ds.embeddings)
    m_l0, info_l0, n10_l0, auc_l0 = fit_structured_model(
        ds.embeddings, evecs, p0_tr, p0_va, "L0", device, epochs=15, lr=1e-2, dropout=0.0, seed=SEED
    )
    la_auc_l0, _, _, la_n10_l0, _ = evaluate_structured(m_l0, p0_la, device)
    lar_auc_l0, _, _, lar_n10_l0, _ = evaluate_structured(m_l0, p0_lar, device)
    print(f"  [Raw L0 (uncentered 384)] val: AUC={info_l0['val']['AUC']:.4f} nDCG10={info_l0['val']['nDCG@10']:.4f} | late2d: AUC={la_auc_l0.mean():.4f} nDCG10={la_n10_l0.mean():.4f} | late1d: {lar_n10_l0.mean():.4f}")

    # 1. Full PCA-k sweep: k in {16, 32, 64, 96, 128, 192, 256, 384 (Center-only)}
    print("\n[1] Geometric Sweep: Mean-Centering + Top-k Principal Subspace (14 params)")
    pca_sweep = {}
    val_arrs = {"L0_raw": (n10_l0, auc_l0)}
    late_arrs = {"L0_raw": (la_n10_l0, la_auc_l0)}
    late1d_arrs = {"L0_raw": (lar_n10_l0, lar_auc_l0)}

    emb_128_pack = None
    for k in (16, 32, 64, 96, 128, 192, 256, 384):
        emb_k = build_pca_embeddings(ds.embeddings, mean_vec, evecs, k)
        eye_k = np.eye(k, dtype=np.float32)  # already in principal-axis coordinates!
        Xk_tr_r = extract_features_with_custom_emb(dev_train, ds, snaps_locked, custom_emb=emb_k)
        Xk_va_r = extract_features_with_custom_emb(dev_val, ds, snaps_locked, custom_emb=emb_k)
        Xk_la_r = extract_features_with_custom_emb(dev_late, ds, snaps_locked, custom_emb=emb_k)
        Xk_lar_r = extract_features_with_custom_emb(dev_late, ds, snaps_late_ref, custom_emb=emb_k)
        Xk_tr, (Xk_va, Xk_la, Xk_lar), _, _ = standardize_feature_lists(Xk_tr_r, [Xk_va_r, Xk_la_r, Xk_lar_r])
        pk_tr = pack_structured_data(dev_train, Xk_tr, emb_k)
        pk_va = pack_structured_data(dev_val, Xk_va, emb_k)
        pk_la = pack_structured_data(dev_late, Xk_la, emb_k)
        pk_lar = pack_structured_data(dev_late, Xk_lar, emb_k)
        if k == 128:
            emb_128_pack = (emb_k, eye_k, pk_tr, pk_va, pk_la, pk_lar)

        mk, ik, n10k, auck = fit_structured_model(
            emb_k, eye_k, pk_tr, pk_va, "L0", device, epochs=15, lr=1e-2, dropout=0.0, seed=SEED
        )
        la_auck, la_mrrk, la_n5k, la_n10k, _ = evaluate_structured(mk, pk_la, device)
        lar_auck, _, _, lar_n10k, _ = evaluate_structured(mk, pk_lar, device)
        lbl = f"PCA_{k}" if k < 384 else "Center_384"
        val_arrs[lbl] = (n10k, auck)
        late_arrs[lbl] = (la_n10k, la_auck)
        late1d_arrs[lbl] = (lar_n10k, lar_auck)
        pca_sweep[lbl] = {
            "k": k,
            "var_explained": float(evals[:k].sum() / evals.sum()),
            "val": ik["val"],
            "gen_gap_nDCG10": ik["train_eval"]["gen_gap_nDCG10"],
            "late_2d": {"AUC": float(la_auck.mean()), "MRR": float(la_mrrk.mean()), "nDCG@5": float(la_n5k.mean()), "nDCG@10": float(la_n10k.mean())},
            "late_1d": {"AUC": float(lar_auck.mean()), "nDCG@10": float(lar_n10k.mean())},
        }
        print(
            f"  [{lbl:<12}] var={100*pca_sweep[lbl]['var_explained']:5.1f}% | "
            f"val: AUC={ik['val']['AUC']:.4f} MRR={ik['val']['MRR']:.4f} nDCG10={ik['val']['nDCG@10']:.4f} (gap={ik['train_eval']['gen_gap_nDCG10']:+.4f}) | "
            f"late2d: AUC={la_auck.mean():.4f} nDCG10={la_n10k.mean():.4f} | late1d: {lar_n10k.mean():.4f}"
        )

    # 2. Compact Supervised Adaptation ON TOP OF Centered + Denoised PCA-128!
    print("\n[2] Compact Supervised Adaptation in PCA-128 Subspace (142 & 270 params)")
    emb_128, eye_128, pk_tr, pk_va, pk_la, pk_lar = emb_128_pack
    pca128_sup = {}

    # PCA128 + L1 (14 + 128 = 142 params)
    best_l1_obj, best_l1_info, best_l1_n10, best_l1_auc = None, None, None, None
    for lp in (1e-3, 3e-3, 1e-2, 3e-2, 1e-1):
        m, info, n10a, auca = fit_structured_model(
            emb_128, eye_128, pk_tr, pk_va, "L1", device, lam_prior=lp, epochs=15, lr=8e-3, dropout=0.15, seed=SEED
        )
        if best_l1_info is None or info["val"]["nDCG@10"] > best_l1_info["val"]["nDCG@10"]:
            best_l1_obj, best_l1_info, best_l1_n10, best_l1_auc = m, info, n10a, auca
    la_a, la_m, la_5, la_10, _ = evaluate_structured(best_l1_obj, pk_la, device)
    lar_a, _, _, lar_10, _ = evaluate_structured(best_l1_obj, pk_lar, device)
    val_arrs["PCA128_L1"] = (best_l1_n10, best_l1_auc)
    late_arrs["PCA128_L1"] = (la_10, la_a)
    late1d_arrs["PCA128_L1"] = (lar_10, lar_a)
    pca128_sup["PCA128_L1"] = {
        "params": best_l1_info["params"], "lam_prior": best_l1_info["lam_prior"], "best_epoch": best_l1_info["best_epoch"],
        "val": best_l1_info["val"], "gen_gap_nDCG10": best_l1_info["train_eval"]["gen_gap_nDCG10"],
        "late_2d": {"AUC": float(la_a.mean()), "MRR": float(la_m.mean()), "nDCG@5": float(la_5.mean()), "nDCG@10": float(la_10.mean())},
        "late_1d": {"AUC": float(lar_a.mean()), "nDCG@10": float(lar_10.mean())},
    }
    print(
        f"  [PCA128_L1 ({best_l1_info['params']:>3}p, lp={best_l1_info['lam_prior']})] "
        f"val: AUC={best_l1_info['val']['AUC']:.4f} MRR={best_l1_info['val']['MRR']:.4f} nDCG10={best_l1_info['val']['nDCG@10']:.4f} (gap={best_l1_info['train_eval']['gen_gap_nDCG10']:+.4f}) | "
        f"late2d: AUC={la_a.mean():.4f} nDCG10={la_10.mean():.4f} | late1d: {lar_10.mean():.4f}"
    )

    # PCA128 + L2 (14 + 128 + 128 = 270 params: content prior + spectral diagonal along top 128 axes!)
    best_l2_obj, best_l2_info, best_l2_n10, best_l2_auc = None, None, None, None
    lp_use = best_l1_info["lam_prior"]
    for li in (1e-3, 3e-3, 1e-2, 3e-2, 1e-1):
        m, info, n10a, auca = fit_structured_model(
            emb_128, eye_128, pk_tr, pk_va, "L2", device, lam_prior=lp_use, lam_int=li, epochs=15, lr=8e-3, dropout=0.15, seed=SEED
        )
        if best_l2_info is None or info["val"]["nDCG@10"] > best_l2_info["val"]["nDCG@10"]:
            best_l2_obj, best_l2_info, best_l2_n10, best_l2_auc = m, info, n10a, auca
    la_a2, la_m2, la_52, la_102, _ = evaluate_structured(best_l2_obj, pk_la, device)
    lar_a2, _, _, lar_102, _ = evaluate_structured(best_l2_obj, pk_lar, device)
    val_arrs["PCA128_L2"] = (best_l2_n10, best_l2_auc)
    late_arrs["PCA128_L2"] = (la_102, la_a2)
    late1d_arrs["PCA128_L2"] = (lar_102, lar_a2)
    pca128_sup["PCA128_L2"] = {
        "params": best_l2_info["params"], "lam_prior": lp_use, "lam_int": best_l2_info["lam_int"], "best_epoch": best_l2_info["best_epoch"],
        "val": best_l2_info["val"], "gen_gap_nDCG10": best_l2_info["train_eval"]["gen_gap_nDCG10"],
        "late_2d": {"AUC": float(la_a2.mean()), "MRR": float(la_m2.mean()), "nDCG@5": float(la_52.mean()), "nDCG@10": float(la_102.mean())},
        "late_1d": {"AUC": float(lar_a2.mean()), "nDCG@10": float(lar_102.mean())},
        "delta_diag_128": best_l2_obj.delta_diag.detach().cpu().numpy().tolist(),
    }
    print(
        f"  [PCA128_L2 ({best_l2_info['params']:>3}p, li={best_l2_info['lam_int']})] "
        f"val: AUC={best_l2_info['val']['AUC']:.4f} MRR={best_l2_info['val']['MRR']:.4f} nDCG10={best_l2_info['val']['nDCG@10']:.4f} (gap={best_l2_info['train_eval']['gen_gap_nDCG10']:+.4f}) | "
        f"late2d: AUC={la_a2.mean():.4f} nDCG10={la_102.mean():.4f} | late1d: {lar_102.mean():.4f}"
    )

    # 3. Last-5 History for PCA_128, PCA128_L1, PCA128_L2 on dev_val AND dev_late
    print("\n[3] Last-5 History Counterpart for PCA-128 Family")
    tr5_i = truncate_impressions_history(dev_train, 5)
    va5_i = truncate_impressions_history(dev_val, 5)
    la5_i = truncate_impressions_history(dev_late, 5)
    X5_tr_r = extract_features_with_custom_emb(tr5_i, ds, snaps_locked, custom_emb=emb_128)
    X5_va_r = extract_features_with_custom_emb(va5_i, ds, snaps_locked, custom_emb=emb_128)
    X5_la_r = extract_features_with_custom_emb(la5_i, ds, snaps_locked, custom_emb=emb_128)
    X5_tr, (X5_va, X5_la), _, _ = standardize_feature_lists(X5_tr_r, [X5_va_r, X5_la_r])
    p5_tr = pack_structured_data(tr5_i, X5_tr, emb_128)
    p5_va = pack_structured_data(va5_i, X5_va, emb_128)
    p5_la = pack_structured_data(la5_i, X5_la, emb_128)

    last5_geo = {}
    for cname, mode, lp, li, dr in [
        ("PCA_128", "L0", 0.0, 0.0, 0.0),
        ("PCA128_L1", "L1", lp_use, 0.0, 0.15),
        ("PCA128_L2", "L2", lp_use, best_l2_info["lam_int"], 0.15),
    ]:
        m5, i5, n10_5, auc_5 = fit_structured_model(
            emb_128, eye_128, p5_tr, p5_va, mode, device, lam_prior=lp, lam_int=li, epochs=15, lr=8e-3, dropout=dr, seed=SEED
        )
        la_a5, _, _, la_n10_5, _ = evaluate_structured(m5, p5_la, device)
        ci_fl_val = reader_clustered_bootstrap_ci(val_arrs[cname][0] - n10_5, val_uids, n_boot=N_BOOT, seed=SEED)
        ci_fl_late = reader_clustered_bootstrap_ci(late_arrs[cname][0] - la_n10_5, late_uids, n_boot=N_BOOT, seed=SEED)
        last5_geo[cname] = {
            "val": i5["val"], "late_2d": {"AUC": float(la_a5.mean()), "nDCG@10": float(la_n10_5.mean())},
            "val_full_minus_last5": ci_fl_val, "late_full_minus_last5": ci_fl_late,
        }
        print(
            f"  [{cname:<10} Last5] val={i5['val']['nDCG@10']:.4f} (Full-L5={ci_fl_val['mean']:+.4f} [{ci_fl_val['ci_low']:+.4f},{ci_fl_val['ci_high']:+.4f}]) | "
            f"late={la_n10_5.mean():.4f} (Full-L5={ci_fl_late['mean']:+.4f})"
        )

    # 4. Paired Bootstrap CIs (dev_val AND dev_late) + Subgroup Breakdown!
    print("\n[4] Paired Bootstrap CIs (dev_val & dev_late)")
    paired_geo = {"val": {}, "late_2d": {}, "late_1d": {}}
    pairs = [
        ("Center_384", "L0_raw"),
        ("PCA_128", "L0_raw"),
        ("PCA_128", "Center_384"),
        ("PCA128_L1", "L0_raw"),
        ("PCA128_L1", "PCA_128"),
        ("PCA128_L2", "L0_raw"),
        ("PCA128_L2", "PCA_128"),
        ("PCA128_L2", "PCA128_L1"),
    ]
    for a, b in pairs:
        v_n = reader_clustered_bootstrap_ci(val_arrs[a][0] - val_arrs[b][0], val_uids, n_boot=N_BOOT, seed=SEED)
        v_a = reader_clustered_bootstrap_ci(val_arrs[a][1] - val_arrs[b][1], val_uids, n_boot=N_BOOT, seed=SEED)
        l_n = reader_clustered_bootstrap_ci(late_arrs[a][0] - late_arrs[b][0], late_uids, n_boot=N_BOOT, seed=SEED)
        l_a = reader_clustered_bootstrap_ci(late_arrs[a][1] - late_arrs[b][1], late_uids, n_boot=N_BOOT, seed=SEED)
        l1_n = reader_clustered_bootstrap_ci(late1d_arrs[a][0] - late1d_arrs[b][0], late_uids, n_boot=N_BOOT, seed=SEED)
        paired_geo["val"][f"{a}_minus_{b}"] = {"nDCG10": v_n, "AUC": v_a}
        paired_geo["late_2d"][f"{a}_minus_{b}"] = {"nDCG10": l_n, "AUC": l_a}
        paired_geo["late_1d"][f"{a}_minus_{b}"] = {"nDCG10": l1_n}
        print(
            f"  {a:<10} - {b:<10} | val: dAUC={v_a['mean']:+.4f} dnDCG10={v_n['mean']:+.4f} [{v_n['ci_low']:+.4f},{v_n['ci_high']:+.4f}] | "
            f"late2d: dAUC={l_a['mean']:+.4f} dnDCG10={l_n['mean']:+.4f} [{l_n['ci_low']:+.4f},{l_n['ci_high']:+.4f}]"
        )

    # Subgroups for PCA_128 and PCA128_L2 on dev_val and dev_late
    subgroups = {}
    for cname in ("L0_raw", "PCA_128", "PCA128_L1", "PCA128_L2"):
        vn, va = val_arrs[cname]
        ln, la = late_arrs[cname]
        subgroups[cname] = {
            "val_seen": float(vn[val_seen].mean()), "val_unseen": float(vn[val_unseen].mean()),
            "val_cold": float(vn[val_cold].mean()), "val_warm": float(vn[~val_cold].mean()),
            "val_hist0": float(vn[val_hlens == 0].mean()), "val_hist1_5": float(vn[(val_hlens >= 1) & (val_hlens <= 5)].mean()),
            "val_hist6_20": float(vn[(val_hlens >= 6) & (val_hlens <= 20)].mean()), "val_hist_gt20": float(vn[val_hlens > 20].mean()),
            "late_seen": float(ln[late_seen].mean()), "late_unseen": float(ln[late_unseen].mean()),
            "late_cold": float(ln[late_cold].mean()), "late_warm": float(ln[~late_cold].mean()),
        }
        if cname != "L0_raw":
            subgroups[cname]["val_vs_L0_unseen_minus_seen"] = reader_clustered_subgroup_diff_ci(
                vn - val_arrs["L0_raw"][0], val_uids, val_unseen, val_seen, n_boot=N_BOOT, seed=SEED
            )
            subgroups[cname]["val_vs_L0_cold_minus_warm"] = reader_clustered_subgroup_diff_ci(
                vn - val_arrs["L0_raw"][0], val_uids, val_cold, ~val_cold, n_boot=N_BOOT, seed=SEED
            )
            subgroups[cname]["late_vs_L0_unseen_minus_seen"] = reader_clustered_subgroup_diff_ci(
                ln - late_arrs["L0_raw"][0], late_uids, late_unseen, late_seen, n_boot=N_BOOT, seed=SEED
            )

    out_path = RES_DIR / "p2_geometry.json"
    out_path.write_text(
        json.dumps(
            {
                "anisotropy": aniso,
                "pca_sweep": pca_sweep,
                "pca128_supervised": pca128_sup,
                "last5_geo": last5_geo,
                "paired_geo": paired_geo,
                "subgroups": subgroups,
                "elapsed_sec": time.time() - t0,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved {out_path} ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
