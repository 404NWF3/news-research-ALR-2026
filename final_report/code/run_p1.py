"""Problem 1 complete analysis pipeline + publication-grade figures.

Outputs:
- p1_work/results/p1_results.json
- p1_work/figures/fig1_sample_and_coldstart.{png,pdf}
- p1_work/figures/fig2_content_click_eda.{png,pdf}
- p1_work/figures/fig3_embedding_spectrum.{png,pdf}
- p1_work/figures/fig4_p1_initial_models.{png,pdf}
"""
from __future__ import annotations

import json
import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore", category=FutureWarning)

from data_utils import (
    ALL_FEATURE_COLS,
    BEHAVIOR_COLS,
    EMB_COLS,
    STATIC_COLS,
    build_forward_stats,
    extract_impression_features,
    load_development_dataset,
    split_development_by_date,
)
from metrics import (
    evaluate_impression_exact,
    reader_clustered_bootstrap_ci,
    reader_clustered_subgroup_diff_ci,
)

# Paths
WORK_DIR = Path(__file__).resolve().parent
DATA_DIR = WORK_DIR.parent / "news-research-ALR-2026" / "data"
RES_DIR = WORK_DIR / "results"
FIG_DIR = WORK_DIR / "figures"
RES_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

SEED = 20261226
C_GRID = (0.001, 0.01, 0.1, 1.0)
N_BOOT = 2000

# Academic journal palette (matching reference main.tex muted slate/teal aesthetic)
C_NAVY = "#1F3B4D"
C_TEAL = "#2A7B88"
C_CORAL = "#C85A32"
C_GOLD = "#C9972C"
C_SLATE = "#6C7D87"
C_LIGHT = "#D6E2E8"
C_BG = "#FFFFFF"


def configure_matplotlib() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Microsoft YaHei", "Noto Sans SC", "SimHei", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "figure.facecolor": C_BG,
            "axes.facecolor": C_BG,
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "grid.color": "#E2E8EC",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "axes.axisbelow": True,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "axes.labelsize": 10.5,
            "axes.titlesize": 11.2,
            "legend.fontsize": 9.0,
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#D0D7DC",
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
        }
    )


def fit_pairwise_l2(
    diffs: np.ndarray,
    col_indices: List[int],
    c_val: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fit symmetric no-intercept L2 Logistic Regression on standardized pairwise differences."""
    x_pos = diffs[:, col_indices].astype(np.float64)
    scale = x_pos.std(axis=0)
    scale[scale < 1e-8] = 1.0
    x_pos_s = x_pos / scale

    # Symmetric +/- diffs with labels 1 / 0
    x_sym = np.vstack([x_pos_s, -x_pos_s])
    y_sym = np.concatenate([np.ones(len(x_pos_s), dtype=np.int8), np.zeros(len(x_pos_s), dtype=np.int8)])

    clf = LogisticRegression(
        C=c_val,
        fit_intercept=False,
        solver="lbfgs",
        max_iter=500,
    )
    clf.fit(x_sym, y_sym)
    w_std = clf.coef_[0]  # standardized weights (comparable magnitudes)
    w_raw = w_std / scale  # raw feature weights
    return w_raw, w_std


def main() -> None:
    t0 = time.time()
    configure_matplotlib()

    print("[1/6] Loading development dataset...")
    ds = load_development_dataset(DATA_DIR)
    dev_train, dev_val, dev_late = split_development_by_date(ds.impressions)

    # ------------------------------------------------------------------
    # 1. Sample scope, timeline, user overlap, cold-start news
    # ------------------------------------------------------------------
    print("[2/6] Computing sample scope & cold-start statistics...")
    daily_rows = []
    date_labels = {
        20191109: ("11/09 (六)", "dev_train"),
        20191110: ("11/10 (日)", "dev_train"),
        20191111: ("11/11 (一)", "dev_train"),
        20191112: ("11/12 (二)", "dev_train"),
        20191113: ("11/13 (三)", "dev_val"),
        20191114: ("11/14 (四)", "dev_late"),
    }
    for dt in sorted(date_labels.keys()):
        sub = [x for x in ds.impressions if x.date_key == dt]
        n_cands = sum(len(x.cand_news) for x in sub)
        n_clks = sum(int(x.cand_clicks.sum()) for x in sub)
        daily_rows.append(
            {
                "date_key": dt,
                "label": date_labels[dt][0],
                "split": date_labels[dt][1],
                "impressions": len(sub),
                "unique_users": len({x.user_id for x in sub}),
                "candidates": n_cands,
                "clicks": n_clks,
                "ctr": n_clks / n_cands,
            }
        )

    hist_lens = np.array([len(x.history) for x in ds.impressions])
    hist_buckets = {
        "0": int((hist_lens == 0).sum()),
        "1-5": int(((hist_lens >= 1) & (hist_lens <= 5)).sum()),
        "6-20": int(((hist_lens >= 6) & (hist_lens <= 20)).sum()),
        ">20": int((hist_lens > 20).sum()),
    }

    train_users = {x.user_id for x in dev_train}
    train_val_users = train_users | {x.user_id for x in dev_val}
    train_cand_news = {int(n) for x in dev_train for n in x.cand_news}

    val_seen_mask = np.array([x.user_id in train_users for x in dev_val], dtype=bool)
    val_unseen_mask = ~val_seen_mask
    late_seen_vs_tr = sum(1 for x in dev_late if x.user_id in train_users)
    late_seen_vs_trv = sum(1 for x in dev_late if x.user_id in train_val_users)

    val_cand_total = 0
    val_cand_cold = 0
    val_click_total = 0
    val_click_cold = 0
    val_has_cold_click = np.zeros(len(dev_val), dtype=bool)
    val_all_warm_click = np.zeros(len(dev_val), dtype=bool)

    for idx, imp in enumerate(dev_val):
        is_cold = np.array([int(n) not in train_cand_news for n in imp.cand_news], dtype=bool)
        val_cand_total += len(imp.cand_news)
        val_cand_cold += int(is_cold.sum())
        clicks = imp.cand_clicks == 1
        val_click_total += int(clicks.sum())
        c_cold = int((clicks & is_cold).sum())
        val_click_cold += c_cold
        if c_cold > 0:
            val_has_cold_click[idx] = True
        else:
            val_all_warm_click[idx] = True

    # ------------------------------------------------------------------
    # 2. Content vs click EDA (dev_train)
    # ------------------------------------------------------------------
    print("[3/6] Computing content-click EDA & 384-dim spectral analysis...")
    cat_exp = np.zeros(len(ds.cat_names), dtype=np.int64)
    cat_clk = np.zeros(len(ds.cat_names), dtype=np.int64)
    match_cat = [0, 0, 0, 0]  # match_exp, match_clk, nomatch_exp, nomatch_clk
    match_sub = [0, 0, 0, 0]
    abs_stat = [0, 0, 0, 0]  # has_exp, has_clk, no_exp, no_clk
    title_bins = np.zeros((4, 2), dtype=np.int64)  # <=8, 9-11, 12-14, >=15

    for imp in dev_train:
        c_news = imp.cand_news
        y = imp.cand_clicks
        c_cats = ds.cat_arr[c_news]
        c_subs = ds.sub_arr[c_news]
        np.add.at(cat_exp, c_cats, 1)
        np.add.at(cat_clk, c_cats, y)

        if len(imp.history) > 0:
            h_cats = set(ds.cat_arr[imp.history].tolist())
            h_subs = set(ds.sub_arr[imp.history].tolist())
            mc = np.array([int(c) in h_cats for c in c_cats], dtype=bool)
            ms = np.array([int(s) in h_subs for s in c_subs], dtype=bool)
            match_cat[0] += int(mc.sum())
            match_cat[1] += int(y[mc].sum())
            match_cat[2] += int((~mc).sum())
            match_cat[3] += int(y[~mc].sum())
            match_sub[0] += int(ms.sum())
            match_sub[1] += int(y[ms].sum())
            match_sub[2] += int((~ms).sum())
            match_sub[3] += int(y[~ms].sum())

        ha = ds.has_abs[c_news] == 1
        abs_stat[0] += int(ha.sum())
        abs_stat[1] += int(y[ha].sum())
        abs_stat[2] += int((~ha).sum())
        abs_stat[3] += int(y[~ha].sum())

        tw = ds.title_words[c_news]
        for bi, cond in enumerate([tw <= 8, (tw >= 9) & (tw <= 11), (tw >= 12) & (tw <= 14), tw >= 15]):
            title_bins[bi, 0] += int(cond.sum())
            title_bins[bi, 1] += int(y[cond].sum())

    tot_tr_exp = int(cat_exp.sum())
    cat_table = []
    for cid in np.argsort(-cat_exp):
        if cat_exp[cid] == 0:
            continue
        cat_table.append(
            {
                "category": ds.cat_names[cid],
                "exposures": int(cat_exp[cid]),
                "exp_share": float(cat_exp[cid] / tot_tr_exp),
                "clicks": int(cat_clk[cid]),
                "ctr": float(cat_clk[cid] / cat_exp[cid]),
            }
        )

    # ------------------------------------------------------------------
    # 3. 384-dim SVD spectral analysis + supervised click-signal spectrum!
    # ------------------------------------------------------------------
    used_train_news = sorted(
        {int(n) for imp in dev_train for n in imp.history}
        | {int(n) for imp in dev_train for n in imp.cand_news}
    )
    E_tr = ds.embeddings[used_train_news].astype(np.float64)
    E_mean = E_tr.mean(axis=0, keepdims=True)
    E_centered = E_tr - E_mean
    cov = (E_centered.T @ E_centered) / len(E_tr)
    evals, evecs = np.linalg.eigh(cov)
    # Sort descending
    order_ev = np.argsort(-evals)
    evals = np.maximum(evals[order_ev], 0.0)
    evecs = evecs[:, order_ev]  # (384, 384), columns are principal axes
    total_var = float(evals.sum())
    cum_var_ratio = np.cumsum(evals) / total_var
    eff_rank = float((total_var**2) / np.sum(evals**2))

    # Supervised click-signal alignment along the 384 principal axes (computed on dev_train):
    # For each impression with history>0, compute u_i = mean(history emb), d_i = mean(clicked emb) - mean(non-clicked emb)
    # Along axis k (v_k), dot product signal contribution is (u_i^T v_k) * (d_i^T v_k).
    # Note sum_{k=1..384} (u_i^T v_k)(d_i^T v_k) = u_i^T d_i = exact cos_full_mean difference!
    axis_signal_sum = np.zeros(384, dtype=np.float64)
    n_sig_imps = 0
    for imp in dev_train:
        if len(imp.history) == 0:
            continue
        pos = imp.cand_news[imp.cand_clicks == 1]
        neg = imp.cand_news[imp.cand_clicks == 0]
        if len(pos) == 0 or len(neg) == 0:
            continue
        u_vec = ds.embeddings[imp.history].mean(axis=0).astype(np.float64)
        d_vec = (
            ds.embeddings[pos].mean(axis=0).astype(np.float64)
            - ds.embeddings[neg].mean(axis=0).astype(np.float64)
        )
        u_proj = u_vec @ evecs  # (384,)
        d_proj = d_vec @ evecs  # (384,)
        axis_signal_sum += u_proj * d_proj
        n_sig_imps += 1
    axis_signal_mean = axis_signal_sum / n_sig_imps
    cum_signal_ratio = np.cumsum(axis_signal_mean) / np.sum(axis_signal_mean)

    # ------------------------------------------------------------------
    # 4. Strictly forward features + Pairwise L2 Logistic + C-grid
    # ------------------------------------------------------------------
    print("[4/6] Building forward features & fitting initial ranking models...")
    snapshots = build_forward_stats(dev_train, ds, eval_dates=(20191113,))

    # Build pairwise training diffs on dev_train (up to 5 random negs per pos)
    rng = np.random.default_rng(SEED)
    diff_chunks = []
    for imp in dev_train:
        pos_idx = np.flatnonzero(imp.cand_clicks == 1)
        neg_idx = np.flatnonzero(imp.cand_clicks == 0)
        if len(pos_idx) == 0 or len(neg_idx) == 0:
            continue
        feats = extract_impression_features(imp, ds, snapshots[imp.date_key])
        k_neg = min(5, len(neg_idx))
        for pi in pos_idx:
            chosen = rng.choice(neg_idx, size=k_neg, replace=False)
            diff_chunks.append(feats[pi] - feats[chosen])
    train_diffs = np.vstack(diff_chunks)
    print(f"      Pairwise training pairs: {len(train_diffs):,}")

    # Precompute dev_val features once
    val_feats_list = [extract_impression_features(imp, ds, snapshots[20191113]) for imp in dev_val]
    val_user_ids = [imp.user_id for imp in dev_val]
    val_hist_lens = np.array([len(imp.history) for imp in dev_val])
    val_has_hist = val_hist_lens > 0

    # Within-impression paired differences on dev_val
    paired_feature_names = [
        ("pop_logit", 0, False),
        ("hist_cat_frac", 4, True),
        ("hist_sub_frac", 5, True),
        ("cos_full_mean", 9, True),
        ("cos_last5_mean", 10, True),
        ("cos_last1", 11, True),
        ("cos_max5", 12, True),
        ("cos_max_full", 13, True),
    ]
    paired_diffs_val = {}
    paired_raw_arrays = {}
    for fname, cidx, need_hist in paired_feature_names:
        arr = np.zeros(len(dev_val), dtype=np.float64)
        valid = np.zeros(len(dev_val), dtype=bool)
        for i, (imp, f) in enumerate(zip(dev_val, val_feats_list)):
            if need_hist and len(imp.history) == 0:
                continue
            pos = imp.cand_clicks == 1
            neg = imp.cand_clicks == 0
            if pos.any() and neg.any():
                arr[i] = f[pos, cidx].mean() - f[neg, cidx].mean()
                valid[i] = True
        paired_raw_arrays[fname] = (arr, valid)
        paired_diffs_val[fname] = reader_clustered_bootstrap_ci(arr, val_user_ids, mask=valid, n_boot=N_BOOT, seed=SEED)

    # Evaluate zero-param baselines + C-grid learned models on dev_val
    def eval_scores_all(score_fn) -> np.ndarray:
        out = np.empty((len(dev_val), 4), dtype=np.float64)
        for i, (imp, f) in enumerate(zip(dev_val, val_feats_list)):
            out[i] = evaluate_impression_exact(score_fn(f), imp.cand_clicks)
        return out

    model_metrics_per_imp: Dict[str, np.ndarray] = {}
    model_summary: Dict[str, dict] = {}
    c_sensitivity: Dict[str, Dict[str, float]] = {}

    # Zero-parameter baselines
    zero_models = [
        ("M0_popularity", "前向平滑流行度（无个性化）", 0),
        ("M1b_cos_last5_mean", "零参数：末 5 条历史 384 维均值余弦", 10),
        ("M1c_cos_max_full", "零参数：全历史 384 维最大余弦", 13),
        ("M1a_cos_full_mean", "零参数：全历史 384 维均值余弦", 9),
    ]
    for mkey, desc, cidx in zero_models:
        mat = eval_scores_all(lambda f, ci=cidx: f[:, ci])
        model_metrics_per_imp[mkey] = mat
        model_summary[mkey] = {
            "desc": desc,
            "best_C": None,
            "n_params": 0,
            "AUC": float(mat[:, 0].mean()),
            "MRR": float(mat[:, 1].mean()),
            "nDCG@5": float(mat[:, 2].mean()),
            "nDCG@10": float(mat[:, 3].mean()),
        }

    # Learned pairwise L2 models with C-grid selection
    learned_specs = [
        ("M1d_emb_5feat", "纯语义 5 项相似度（成对 L2）", list(range(9, 14))),
        ("M2_behavior", "纯行为 9 项特征（成对 L2）", list(range(0, 9))),
        ("M3a_beh_plus_cosmean", "行为 + 单一均值余弦（10 项）", list(range(0, 9)) + [9]),
        ("M3b_beh_plus_emb5", "初始主模型：行为 + 5 项语义相似度（14 项）", list(range(0, 14))),
        ("M3c_beh_emb5_static", "扩展对照：行为 + 语义 + 静态文本（17 项）", list(range(0, 17))),
    ]
    m3b_std_weights = None
    m3c_std_weights = None
    for mkey, desc, cols in learned_specs:
        best_c = None
        best_ndcg10 = -1.0
        best_mat = None
        best_wstd = None
        c_curve = {}
        for c_val in C_GRID:
            w_raw, w_std = fit_pairwise_l2(train_diffs, cols, c_val)
            mat = eval_scores_all(lambda f, cc=cols, wr=w_raw: f[:, cc] @ wr)
            ndcg10 = float(mat[:, 3].mean())
            c_curve[str(c_val)] = ndcg10
            if ndcg10 > best_ndcg10:
                best_ndcg10 = ndcg10
                best_c = c_val
                best_mat = mat
                best_wstd = w_std
        c_sensitivity[mkey] = c_curve
        model_metrics_per_imp[mkey] = best_mat
        model_summary[mkey] = {
            "desc": desc,
            "best_C": best_c,
            "n_params": len(cols),
            "AUC": float(best_mat[:, 0].mean()),
            "MRR": float(best_mat[:, 1].mean()),
            "nDCG@5": float(best_mat[:, 2].mean()),
            "nDCG@10": float(best_mat[:, 3].mean()),
            "c_span_ndcg10": float(max(c_curve.values()) - min(c_curve.values())),
        }
        if mkey == "M3b_beh_plus_emb5":
            m3b_std_weights = {ALL_FEATURE_COLS[c]: float(best_wstd[i]) for i, c in enumerate(cols)}
        if mkey == "M3c_beh_emb5_static":
            m3c_std_weights = {ALL_FEATURE_COLS[c]: float(best_wstd[i]) for i, c in enumerate(cols)}

    # ------------------------------------------------------------------
    # 5. Reader-clustered paired CIs & mechanism subgroup diagnostics
    # ------------------------------------------------------------------
    print("[5/6] Running 2,000-resample reader-clustered bootstrap diagnostics...")
    ndcg_m3c = model_metrics_per_imp["M3c_beh_emb5_static"][:, 3]
    ndcg_m2 = model_metrics_per_imp["M2_behavior"][:, 3]
    ndcg_m1a = model_metrics_per_imp["M1a_cos_full_mean"][:, 3]
    ndcg_m3a = model_metrics_per_imp["M3a_beh_plus_cosmean"][:, 3]
    ndcg_m3b = model_metrics_per_imp["M3b_beh_plus_emb5"][:, 3]

    gain_m3b_m2 = ndcg_m3b - ndcg_m2
    gain_m3b_m1a = ndcg_m3b - ndcg_m1a
    gain_m3b_m3a = ndcg_m3b - ndcg_m3a
    gain_m3c_m3b = ndcg_m3c - ndcg_m3b

    paired_comparisons = {
        "M3b_minus_M2_overall": reader_clustered_bootstrap_ci(gain_m3b_m2, val_user_ids, n_boot=N_BOOT, seed=SEED),
        "M3b_minus_M1a_overall": reader_clustered_bootstrap_ci(gain_m3b_m1a, val_user_ids, n_boot=N_BOOT, seed=SEED + 1),
        "M3b_minus_M3a_multiagg": reader_clustered_bootstrap_ci(gain_m3b_m3a, val_user_ids, n_boot=N_BOOT, seed=SEED + 2),
        "M3c_minus_M3b_static": reader_clustered_bootstrap_ci(gain_m3c_m3b, val_user_ids, n_boot=N_BOOT, seed=SEED + 3),
        "M3b_minus_M2_seen": reader_clustered_bootstrap_ci(gain_m3b_m2, val_user_ids, mask=val_seen_mask, n_boot=N_BOOT, seed=SEED + 4),
        "M3b_minus_M2_unseen": reader_clustered_bootstrap_ci(gain_m3b_m2, val_user_ids, mask=val_unseen_mask, n_boot=N_BOOT, seed=SEED + 5),
        "M3b_minus_M2_unseen_minus_seen": reader_clustered_subgroup_diff_ci(
            gain_m3b_m2, val_user_ids, val_unseen_mask, val_seen_mask, n_boot=N_BOOT, seed=SEED + 6
        ),
        "M3b_minus_M2_cold_click_imps": reader_clustered_bootstrap_ci(
            gain_m3b_m2, val_user_ids, mask=val_has_cold_click, n_boot=N_BOOT, seed=SEED + 7
        ),
        "M3b_minus_M2_warm_only_click_imps": reader_clustered_bootstrap_ci(
            gain_m3b_m2, val_user_ids, mask=val_all_warm_click, n_boot=N_BOOT, seed=SEED + 8
        ),
        "M3b_minus_M2_cold_minus_warm": reader_clustered_subgroup_diff_ci(
            gain_m3b_m2, val_user_ids, val_has_cold_click, val_all_warm_click, n_boot=N_BOOT, seed=SEED + 9
        ),
    }

    # Subgroup absolute nDCG@10 for M2 vs M3b across history length & cold/warm
    hist_subgroups = {}
    for label, cond in [
        ("0", val_hist_lens == 0),
        ("1-5", (val_hist_lens >= 1) & (val_hist_lens <= 5)),
        ("6-20", (val_hist_lens >= 6) & (val_hist_lens <= 20)),
        (">20", val_hist_lens > 20),
    ]:
        hist_subgroups[label] = {
            "n_impressions": int(cond.sum()),
            "M2_nDCG10": float(ndcg_m2[cond].mean()),
            "M1a_nDCG10": float(ndcg_m1a[cond].mean()),
            "M3b_nDCG10": float(ndcg_m3b[cond].mean()),
            "gain_M3b_M2": reader_clustered_bootstrap_ci(gain_m3b_m2, val_user_ids, mask=cond, n_boot=N_BOOT, seed=SEED + 20),
        }

    # Save structured JSON
    results = {
        "sample_scope": {
            "development_impressions": len(ds.impressions),
            "development_users": len({x.user_id for x in ds.impressions}),
            "avg_candidates_per_imp": float(np.mean([len(x.cand_news) for x in ds.impressions])),
            "avg_clicks_per_imp": float(np.mean([x.cand_clicks.sum() for x in ds.impressions])),
            "overall_ctr": float(
                sum(int(x.cand_clicks.sum()) for x in ds.impressions)
                / sum(len(x.cand_news) for x in ds.impressions)
            ),
            "daily": daily_rows,
            "history_buckets": hist_buckets,
            "dev_train_users": len(train_users),
            "dev_train_cand_news": len(train_cand_news),
            "dev_val_seen_imps": int(val_seen_mask.sum()),
            "dev_val_unseen_imps": int(val_unseen_mask.sum()),
            "dev_val_seen_users": len({dev_val[i].user_id for i in np.flatnonzero(val_seen_mask)}),
            "dev_val_unseen_users": len({dev_val[i].user_id for i in np.flatnonzero(val_unseen_mask)}),
            "dev_late_seen_vs_train": late_seen_vs_tr,
            "dev_late_seen_vs_trainval": late_seen_vs_trv,
            "dev_val_cold_news_exp_share": float(val_cand_cold / val_cand_total),
            "dev_val_cold_news_click_share": float(val_click_cold / val_click_total),
            "dev_val_cold_click_imps": int(val_has_cold_click.sum()),
            "dev_val_warm_only_click_imps": int(val_all_warm_click.sum()),
            "dev_val_M2_cold_ndcg10": float(ndcg_m2[val_has_cold_click].mean()),
            "dev_val_M3b_cold_ndcg10": float(ndcg_m3b[val_has_cold_click].mean()),
            "dev_val_M2_warm_ndcg10": float(ndcg_m2[val_all_warm_click].mean()),
            "dev_val_M3b_warm_ndcg10": float(ndcg_m3b[val_all_warm_click].mean()),
        },
        "content_eda": {
            "category_match_ctr": match_cat[1] / match_cat[0],
            "category_nomatch_ctr": match_cat[3] / match_cat[2],
            "subcategory_match_ctr": match_sub[1] / match_sub[0],
            "subcategory_nomatch_ctr": match_sub[3] / match_sub[2],
            "has_abstract_ctr": abs_stat[1] / abs_stat[0],
            "no_abstract_ctr": abs_stat[3] / abs_stat[2],
            "abstract_missing_rate": abs_stat[2] / (abs_stat[0] + abs_stat[2]),
            "title_word_bins": [
                {"bin": lbl, "exposures": int(title_bins[i, 0]), "ctr": float(title_bins[i, 1] / title_bins[i, 0])}
                for i, lbl in enumerate(["<=8词", "9-11词", "12-14词", ">=15词"])
            ],
            "top_categories": cat_table[:15],
            "within_impression_paired_val": paired_diffs_val,
        },
        "embedding_spectrum": {
            "n_train_news": len(used_train_news),
            "total_variance": total_var,
            "effective_rank": eff_rank,
            "top10_evals": [float(x) for x in evals[:10]],
            "cum_var_at_k": {str(k): float(cum_var_ratio[k - 1]) for k in [1, 5, 10, 16, 32, 64, 100, 128, 256]},
            "cum_click_signal_at_k": {
                str(k): float(cum_signal_ratio[k - 1]) for k in [1, 5, 10, 16, 32, 64, 100, 128, 256]
            },
        },
        "models_val": model_summary,
        "c_sensitivity": c_sensitivity,
        "m3b_standardized_weights": m3b_std_weights,
        "m3c_standardized_weights": m3c_std_weights,
        "paired_comparisons_val": paired_comparisons,
        "history_subgroups_val": hist_subgroups,
    }

    with (RES_DIR / "p1_results.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # ------------------------------------------------------------------
    # 6. Generate 4 publication-grade multi-panel figures
    # ------------------------------------------------------------------
    print("[6/6] Generating 4 publication-grade figures...")

    # --- Figure 1: Sample split timeline + Cold-start & History length ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.1), gridspec_kw={"width_ratios": [1.25, 1.0]})
    days = [r["label"] for r in daily_rows]
    counts = [r["impressions"] for r in daily_rows]
    bar_colors = [C_NAVY if r["split"] == "dev_train" else (C_TEAL if r["split"] == "dev_val" else C_GOLD) for r in daily_rows]
    bars = ax1.bar(days, counts, color=bar_colors, width=0.62, edgecolor="none")
    for b, v in zip(bars, counts):
        ax1.text(b.get_x() + b.get_width() / 2, v + 140, f"{v:,}", ha="center", va="bottom", fontsize=8.5, color="#222222")
    ax1.set_ylim(0, 9700)
    ax1.set_ylabel("展示次数（Impressions）")
    ax1.set_title("（a）开发样本按自然日切分方案（共 31,697 次展示）", pad=8, fontweight="bold")
    from matplotlib.patches import Patch
    ax1.legend(
        handles=[
            Patch(color=C_NAVY, label="训练集 dev_train（19,321，61.0%）"),
            Patch(color=C_TEAL, label="固定验证集 dev_val（6,327，20.0%）"),
            Patch(color=C_GOLD, label="开发内较晚检验 dev_late（6,049，19.1%）"),
        ],
        loc="upper left",
        fontsize=8.3,
    )
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel (b): Cold-start news & History truncation structure
    categories_b = ["验证集候选曝光\n冷启动新闻占比", "验证集真实点击\n冷启动新闻占比", "验证集展示\n未见读者占比", "开发集展示\n历史>5条占比"]
    vals_b = [
        100 * val_cand_cold / val_cand_total,
        100 * val_click_cold / val_click_total,
        100 * val_unseen_mask.mean(),
        100 * (hist_buckets["6-20"] + hist_buckets[">20"]) / len(ds.impressions),
    ]
    cols_b = [C_CORAL, "#A63A1F", C_TEAL, C_NAVY]
    y_pos = np.arange(len(categories_b))
    bars2 = ax2.barh(y_pos, vals_b, color=cols_b, height=0.56)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(categories_b, fontsize=9.0)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 100)
    ax2.set_xlabel("占比（%）")
    ax2.set_title("（b）冷启动新闻、未见读者与长历史结构", pad=8, fontweight="bold")
    for b, v in zip(bars2, vals_b):
        ax2.text(v + 1.5, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", ha="left", fontsize=9.0, fontweight="bold", color="#222222")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    plt.tight_layout(w_pad=2.2)
    fig.savefig(FIG_DIR / "fig1_sample_and_coldstart.png")
    fig.savefig(FIG_DIR / "fig1_sample_and_coldstart.pdf")
    plt.close(fig)

    # --- Figure 2: Content vs Click EDA ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.3), gridspec_kw={"width_ratios": [1.3, 1.0]})
    top10 = cat_table[:10]
    cat_labels = [r["category"] for r in top10]
    exp_shares = [100 * r["exp_share"] for r in top10]
    ctrs = [100 * r["ctr"] for r in top10]
    x = np.arange(len(cat_labels))
    ax1_twin = ax1.twinx()
    b_exp = ax1.bar(x, exp_shares, width=0.58, color=C_LIGHT, edgecolor=C_SLATE, linewidth=0.7, label="曝光占比（%，左轴）")
    l_ctr = ax1_twin.plot(x, ctrs, color=C_CORAL, marker="o", linewidth=2.0, markersize=6, label="点击率 CTR（%，右轴）")
    ax1.axhline(0, color="#333333", linewidth=0.5)
    ax1_twin.axhline(100 * results["sample_scope"]["overall_ctr"], color=C_CORAL, linestyle=":", linewidth=1.1, alpha=0.75)
    ax1.set_xticks(x)
    ax1.set_xticklabels(cat_labels, rotation=32, ha="right", fontsize=8.8)
    ax1.set_ylabel("曝光占比（%）", color=C_NAVY)
    ax1_twin.set_ylabel("点击率 CTR（%）", color=C_CORAL)
    ax1.set_ylim(0, 35)
    ax1_twin.set_ylim(0, 8.2)
    ax1.set_title("（a）前十大新闻类别的曝光占比与点击率分化", pad=8, fontweight="bold")
    ax1.spines["top"].set_visible(False)
    ax1_twin.spines["top"].set_visible(False)
    ax1_twin.grid(False)
    h1, lb1 = ax1.get_legend_handles_labels()
    h2, lb2 = ax1_twin.get_legend_handles_labels()
    ax1.legend(h1 + h2, lb1 + lb2, loc="upper right", fontsize=8.3)

    # Panel (b): History match & static text CTR comparison
    grp_labels = [
        "子类别匹配\n(历史含该子类)",
        "子类别未匹配",
        "主类别匹配\n(历史含该大类)",
        "主类别未匹配",
        "标题 12-14 词",
        "标题 ≤8 词",
        "含摘要",
        "缺摘要",
    ]
    grp_vals = [
        100 * results["content_eda"]["subcategory_match_ctr"],
        100 * results["content_eda"]["subcategory_nomatch_ctr"],
        100 * results["content_eda"]["category_match_ctr"],
        100 * results["content_eda"]["category_nomatch_ctr"],
        100 * results["content_eda"]["title_word_bins"][2]["ctr"],
        100 * results["content_eda"]["title_word_bins"][0]["ctr"],
        100 * results["content_eda"]["has_abstract_ctr"],
        100 * results["content_eda"]["no_abstract_ctr"],
    ]
    grp_cols = [C_TEAL, C_LIGHT, C_NAVY, C_LIGHT, C_CORAL, "#E8B9A8", C_GOLD, "#EBDAB0"]
    yp = np.arange(len(grp_labels))
    bars_eda = ax2.barh(yp, grp_vals, color=grp_cols, height=0.62, edgecolor="#555555", linewidth=0.5)
    ax2.set_yticks(yp)
    ax2.set_yticklabels(grp_labels, fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 7.6)
    ax2.set_xlabel("点击率 CTR（%）")
    ax2.set_title("（b）兴趣匹配与静态文本特征的点击率对比", pad=8, fontweight="bold")
    for b, v in zip(bars_eda, grp_vals):
        ax2.text(v + 0.12, b.get_y() + b.get_height() / 2, f"{v:.2f}%", va="center", ha="left", fontsize=8.5, color="#222222")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    plt.tight_layout(w_pad=2.2)
    fig.savefig(FIG_DIR / "fig2_content_click_eda.png")
    fig.savefig(FIG_DIR / "fig2_content_click_eda.pdf")
    plt.close(fig)

    # --- Figure 3: 384-dim SVD Spectrum + Click-signal Spectrum + Within-imp paired diffs ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.2), gridspec_kw={"width_ratios": [1.18, 1.0]})
    ks_all = np.arange(1, 385)
    ax1.plot(ks_all, 100 * cum_var_ratio, color=C_NAVY, linewidth=2.2, label="无监督语义累计方差解释率")
    ax1.plot(ks_all, 100 * cum_signal_ratio, color=C_CORAL, linewidth=2.2, linestyle="--", label="展示内点击语义信号累计占比")
    for k_mark in [16, 64, 128]:
        ax1.axvline(k_mark, color=C_SLATE, linestyle=":", linewidth=0.9, alpha=0.7)
        ax1.scatter([k_mark], [100 * cum_var_ratio[k_mark - 1]], color=C_NAVY, s=28, zorder=5)
        ax1.scatter([k_mark], [100 * cum_signal_ratio[k_mark - 1]], color=C_CORAL, s=28, zorder=5)
    ax1.annotate(
        f"k=32: 方差 {100*cum_var_ratio[31]:.1f}%\n点击信号 {100*cum_signal_ratio[31]:.1f}%",
        xy=(32, 100 * cum_signal_ratio[31]),
        xytext=(58, 28),
        arrowprops=dict(arrowstyle="->", color="#444444", lw=0.9),
        fontsize=8.3,
        bbox=dict(boxstyle="round,pad=0.3", fc="#FAFBFD", ec="#C8D2D8"),
    )
    ax1.annotate(
        f"有效秩 = {eff_rank:.1f} / 384\nk=128 方差 {100*cum_var_ratio[127]:.1f}%",
        xy=(128, 100 * cum_var_ratio[127]),
        xytext=(175, 58),
        arrowprops=dict(arrowstyle="->", color="#444444", lw=0.9),
        fontsize=8.3,
        bbox=dict(boxstyle="round,pad=0.3", fc="#FAFBFD", ec="#C8D2D8"),
    )
    ax1.set_xlim(1, 384)
    ax1.set_ylim(0, 105)
    ax1.set_xlabel("主成分维数 k（按 384 维语义协方差特征值降序）")
    ax1.set_ylabel("累计占比（%）")
    ax1.set_title("（a）384 维语义空间的谱衰减与点击信号分布", pad=8, fontweight="bold")
    ax1.legend(loc="lower right", fontsize=8.4)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel (b): Within-impression paired similarity separation (clicked - non-clicked) with 95% CI
    sim_keys = [
        ("cos_max_full", "全历史最大余弦\ncos_max_full"),
        ("cos_max5", "近 5 条最大余弦\ncos_max5"),
        ("cos_last5_mean", "末 5 条均值余弦\ncos_last5_mean"),
        ("cos_full_mean", "全历史均值余弦\ncos_full_mean"),
        ("cos_last1", "末 1 条余弦\ncos_last1"),
    ]
    means_s = [paired_diffs_val[k]["mean"] for k, _ in sim_keys]
    lo_s = [paired_diffs_val[k]["mean"] - paired_diffs_val[k]["ci_low"] for k, _ in sim_keys]
    hi_s = [paired_diffs_val[k]["ci_high"] - paired_diffs_val[k]["mean"] for k, _ in sim_keys]
    y_s = np.arange(len(sim_keys))
    ax2.barh(y_s, means_s, color=[C_CORAL, C_GOLD, C_TEAL, C_NAVY, C_SLATE], height=0.55, alpha=0.9)
    ax2.errorbar(means_s, y_s, xerr=[lo_s, hi_s], fmt="none", ecolor="#111111", elinewidth=1.4, capsize=3.5)
    ax2.axvline(0, color="#333333", linewidth=0.8)
    ax2.set_yticks(y_s)
    ax2.set_yticklabels([lb for _, lb in sim_keys], fontsize=8.8)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 0.068)
    ax2.set_xlabel("展示内配对差（已点击均值 − 未点击均值）")
    ax2.set_title("（b）不同聚合口径的语义区分度（95% 聚类 CI）", pad=8, fontweight="bold")
    for yi, mval in zip(y_s, means_s):
        ax2.text(mval + 0.0038, yi, f"+{mval:.4f}", va="center", ha="left", fontsize=8.5, fontweight="bold", color="#222222")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    plt.tight_layout(w_pad=2.2)
    fig.savefig(FIG_DIR / "fig3_embedding_spectrum.png")
    fig.savefig(FIG_DIR / "fig3_embedding_spectrum.pdf")
    plt.close(fig)

    # --- Figure 4: Initial Ranking Models + Subgroup Gain (Cold vs Warm, Seen vs Unseen) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.4), gridspec_kw={"width_ratios": [1.3, 1.0]})
    plot_order = [
        ("M0_popularity", "M0 流行度"),
        ("M1b_cos_last5_mean", "M1a 末5均值余弦"),
        ("M2_behavior", "M2b 纯行为(9项)"),
        ("M1a_cos_full_mean", "M1c 全历史均值余弦"),
        ("M1d_emb_5feat", "M2a 纯语义(5项)"),
        ("M3a_beh_plus_cosmean", "M3a 行为+均值余弦"),
        ("M3c_beh_emb5_static", "M3c 行为+语义+静态(17项)"),
        ("M3b_beh_plus_emb5", "M3b 初始主模型(14项)"),
    ]
    m_labels = [lb for _, lb in plot_order]
    ndcg10_vals = [model_summary[k]["nDCG@10"] for k, _ in plot_order]
    auc_vals = [model_summary[k]["AUC"] for k, _ in plot_order]
    y_m = np.arange(len(plot_order))
    m_cols = [C_SLATE, "#7EA6B2", C_GOLD, C_TEAL, "#1E6673", "#4A6D82", "#5A6E7B", C_CORAL]
    bars_m = ax1.barh(y_m, ndcg10_vals, color=m_cols, height=0.60)
    ax1.set_yticks(y_m)
    ax1.set_yticklabels(m_labels, fontsize=8.8)
    ax1.invert_yaxis()
    ax1.set_xlim(0.28, 0.440)
    ax1.set_xlabel("固定验证集（11/13）展示级宏平均 nDCG@10")
    ax1.set_title("（a）初始排序模型递进对比（括号内为 AUC）", pad=8, fontweight="bold")
    for b, nv, av in zip(bars_m, ndcg10_vals, auc_vals):
        ax1.text(nv + 0.002, b.get_y() + b.get_height() / 2, f"{nv:.4f} ({av:.4f})", va="center", ha="left", fontsize=8.2, color="#1F1F1F")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel (b): Forest plot of M3b - M2 paired gain across mechanisms (95% reader-clustered CI)
    forest_items = [
        (paired_comparisons["M3b_minus_M2_overall"], C_NAVY),
        (paired_comparisons["M3b_minus_M2_cold_click_imps"], C_CORAL),
        (paired_comparisons["M3b_minus_M2_warm_only_click_imps"], C_SLATE),
        (paired_comparisons["M3b_minus_M2_unseen"], C_TEAL),
        (paired_comparisons["M3b_minus_M2_seen"], "#4A7A8C"),
        (hist_subgroups[">20"]["gain_M3b_M2"], C_GOLD),
        (hist_subgroups["6-20"]["gain_M3b_M2"], "#B88C30"),
        (hist_subgroups["1-5"]["gain_M3b_M2"], "#C8B078"),
    ]
    forest_labels = [
        f"全体验证展示 (N={paired_comparisons['M3b_minus_M2_overall']['n_impressions']:,})",
        f"含冷启动点击 (N={paired_comparisons['M3b_minus_M2_cold_click_imps']['n_impressions']:,})",
        f"仅热启动点击 (N={paired_comparisons['M3b_minus_M2_warm_only_click_imps']['n_impressions']:,})",
        f"未见读者 unseen (N={paired_comparisons['M3b_minus_M2_unseen']['n_impressions']:,})",
        f"已见读者 seen (N={paired_comparisons['M3b_minus_M2_seen']['n_impressions']:,})",
        f"长历史 >20 (N={hist_subgroups['>20']['n_impressions']:,})",
        f"中历史 6-20 (N={hist_subgroups['6-20']['n_impressions']:,})",
        f"短历史 1-5 (N={hist_subgroups['1-5']['n_impressions']:,})",
    ]
    yf = np.arange(len(forest_items))
    for yi, ((d, col), flb) in enumerate(zip(forest_items, forest_labels)):
        mval = d["mean"]
        err_l = mval - d["ci_low"]
        err_h = d["ci_high"] - mval
        ax2.errorbar(mval, yi, xerr=[[err_l], [err_h]], fmt="o", color=col, ecolor=col, elinewidth=1.8, markersize=6, capsize=3.5)
        ax2.text(d["ci_high"] + 0.002, yi, f"+{mval:.4f}", va="center", ha="left", fontsize=8.2, color="#222222")
    ax2.axvline(0, color="#333333", linestyle="--", linewidth=0.9)
    ax2.set_yticks(yf)
    ax2.set_yticklabels(forest_labels, fontsize=8.4)
    ax2.invert_yaxis()
    ax2.set_xlim(-0.005, 0.082)
    ax2.set_xlabel("ΔnDCG@10（M3b 行为+语义 − M2b 纯行为，95% 聚类 CI）")
    ax2.set_title("（b）384 维语义特征增益的机制分解", pad=8, fontweight="bold")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    plt.tight_layout(w_pad=2.0)
    fig.savefig(FIG_DIR / "fig4_p1_initial_models.png")
    fig.savefig(FIG_DIR / "fig4_p1_initial_models.pdf")
    plt.close(fig)

    print(f"Done in {time.time() - t0:.1f}s! Results saved to {RES_DIR / 'p1_results.json'}")
    print("\n--- Key Paired Comparisons (M3b) ---")
    for k in ["M3b_minus_M2_overall", "M3b_minus_M1a_overall", "M3b_minus_M3a_multiagg", "M3c_minus_M3b_static",
              "M3b_minus_M2_cold_click_imps", "M3b_minus_M2_warm_only_click_imps", "M3b_minus_M2_cold_minus_warm",
              "M3b_minus_M2_seen", "M3b_minus_M2_unseen", "M3b_minus_M2_unseen_minus_seen"]:
        print(f"  {k}: {paired_comparisons[k]}")
    print("\n--- M3b Standardized Weights ---")
    for k, v in m3b_std_weights.items():
        print(f"  {k:<18}: {v:+.4f}")


if __name__ == "__main__":
    main()
