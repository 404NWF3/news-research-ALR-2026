"""Final Locked One-Shot Blind Evaluation on Sealed Test Splits E1 & E2 (2019-11-15).

STRICT ZERO-LEAKAGE PROTOCOL:
  - ALL architectures, regularization strengths, and epoch counts are 100% LOCKED from
    Problems 1, 2, and 4 (selected strictly on dev_train -> dev_val).
  - E1 (14,749 imps) and E2 (14,528 imps) labels are NEVER used for tuning or early stopping.
  - Primary evaluation: locked models refit on full 6-day `development` (11/09-11/14, 31,697 imps)
    for their locked epoch budget, using strictly forward snapshots (< 11/15).
  - Secondary sensitivity check: locked models fit ONLY on 4-day `dev_train` (11/09-11/12, 19,321 imps)
    evaluated 3-days-ahead on E1 & E2.

Evaluated locked models:
  1. P1 M3b          (14 params, pairwise L2, C=0.1)
  2. L0_raw          (14 params, Listwise uncentered 384-d)
  3. Center_384      (14 params, Listwise mean-centered 384-d)
  4. PCA_128         (14 params, Listwise centered + top-128 effective-rank subspace)
  5. PCA128_L1       (142 params, compact content prior in 128-d, lp=0.1)
  6. PCA128_L2       (270 params, P2 FINAL SELECTED MODEL: lp=0.1, li=0.003)
  7. L3_res_r64      (49,554 params, P2 rejected high-rank control: lp=0.01, li=0.002)
  8. ResSTUR_Beh9    (26,608 params, P4 redesigned neural LSTUR: rank=16, 5 epochs)

Saves: p2_p3_work/results/final_e1_e2_results.json
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression

WORK_DIR = Path(__file__).resolve().parent
PROJ_DIR = WORK_DIR.parent
sys.path.insert(0, str(PROJ_DIR / "p1_work"))
sys.path.insert(0, str(PROJ_DIR / "p4_work"))
sys.path.insert(0, str(WORK_DIR))

from data_utils import (
    DevDataset,
    Impression,
    build_forward_stats,
    extract_impression_features,
    split_development_by_date,
)
from metrics import (
    evaluate_impression_exact,
    reader_clustered_bootstrap_ci,
    reader_clustered_subgroup_diff_ci,
)
from run_p4_res_lstur import (
    ResidualLSTUR,
    eval_res_lstur,
    listwise_multi_pos_loss,
    make_batch_tensors,
    norm_beh,
    pack_impressions,
)
from structured_models import (
    StructuredRanker,
    build_pca_embeddings,
    evaluate_structured,
    extract_features_with_custom_emb,
    fit_train_eigenbasis,
    listwise_ce_loss,
    make_structured_batch,
    pack_structured_data,
    set_seed,
    standardize_feature_lists,
)

DATA_DIR = PROJ_DIR / "news-research-ALR-2026" / "data"
RES_DIR = WORK_DIR / "results"
SEED = 20261226
N_BOOT = 2000


def load_full_dataset_with_e1_e2(data_dir: Path):
    """Load embeddings, combined train+dev news metadata, development, E1, and E2."""
    idx_df = pd.read_csv(data_dir / "news_embedding_index.tsv", sep="\t")
    news_id_to_row = dict(zip(idx_df["news_id"].astype(str), idx_df["row"].astype(int)))
    num_news = len(news_id_to_row)
    embeddings = np.load(data_dir / "news_embedding.npy").astype(np.float32, copy=False)

    cat_to_id: Dict[str, int] = {"<UNK>": 0}
    sub_to_id: Dict[str, int] = {"<UNK>": 0}
    cat_arr = np.zeros(num_news, dtype=np.int32)
    sub_arr = np.zeros(num_news, dtype=np.int32)
    title_words = np.zeros(num_news, dtype=np.int32)
    abs_words = np.zeros(num_news, dtype=np.int32)
    has_abs = np.zeros(num_news, dtype=np.int8)

    # Load BOTH train and dev news.tsv so E1/E2 cold-start news have exact category/subcategory metadata!
    for subpkg in ("MINDsmall_train", "MINDsmall_dev"):
        with (data_dir / subpkg / "news.tsv").open("r", encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\r\n").split("\t")
                if len(parts) < 5:
                    continue
                row = news_id_to_row.get(parts[0])
                if row is None:
                    continue
                cat = parts[1].strip()
                sub = parts[2].strip()
                title = parts[3].strip()
                abstract = parts[4].strip()
                if cat not in cat_to_id:
                    cat_to_id[cat] = len(cat_to_id)
                if sub not in sub_to_id:
                    sub_to_id[sub] = len(sub_to_id)
                cat_arr[row] = cat_to_id[cat]
                sub_arr[row] = sub_to_id[sub]
                title_words[row] = len(title.split()) if title else 0
                abs_words[row] = len(abstract.split()) if abstract else 0
                has_abs[row] = 1 if abstract else 0

    cat_names = [""] * len(cat_to_id)
    for k, v in cat_to_id.items():
        cat_names[v] = k
    sub_names = [""] * len(sub_to_id)
    for k, v in sub_to_id.items():
        sub_names[v] = k

    split_df = pd.read_csv(data_dir / "sample_split.csv")
    dev_ids = set(split_df.loc[(split_df["source"] == "train") & (split_df["split"] == "development"), "impression_id"].astype(str))
    e1_ids = set(split_df.loc[(split_df["source"] == "dev") & (split_df["split"] == "E1"), "impression_id"].astype(str))
    e2_ids = set(split_df.loc[(split_df["source"] == "dev") & (split_df["split"] == "E2"), "impression_id"].astype(str))

    def parse_beh(beh_path: Path, keep_sets: Dict[str, set]) -> Dict[str, List[Impression]]:
        out = {k: [] for k in keep_sets}
        with beh_path.open("r", encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\r\n").split("\t")
                imp_id = parts[0]
                target_key = None
                for k, idset in keep_sets.items():
                    if imp_id in idset:
                        target_key = k
                        break
                if target_key is None:
                    continue
                user_id = parts[1]
                mm, dd, yyyy = parts[2].split(" ")[0].split("/")
                date_key = int(yyyy) * 10000 + int(mm) * 100 + int(dd)
                h_str = parts[3].strip()
                hist = np.array([news_id_to_row[nid] for nid in h_str.split()], dtype=np.int32) if h_str else np.empty(0, dtype=np.int32)
                c_parts = parts[4].strip().split()
                c_news = np.empty(len(c_parts), dtype=np.int32)
                c_clicks = np.empty(len(c_parts), dtype=np.int8)
                for i, tok in enumerate(c_parts):
                    nid, lbl = tok.rsplit("-", 1)
                    c_news[i] = news_id_to_row[nid]
                    c_clicks[i] = 1 if lbl == "1" else 0
                out[target_key].append(Impression(imp_id, user_id, date_key, hist, c_news, c_clicks))
        return out

    dev_imps = parse_beh(data_dir / "MINDsmall_train" / "behaviors.tsv", {"dev": dev_ids})["dev"]
    eval_map = parse_beh(data_dir / "MINDsmall_dev" / "behaviors.tsv", {"E1": e1_ids, "E2": e2_ids})
    e1_imps, e2_imps = eval_map["E1"], eval_map["E2"]
    assert len(dev_imps) == 31697 and len(e1_imps) == 14749 and len(e2_imps) == 14528

    ds = DevDataset(
        embeddings=embeddings, news_id_to_row=news_id_to_row,
        cat_arr=cat_arr, sub_arr=sub_arr, cat_names=cat_names, sub_names=sub_names,
        title_words=title_words, abs_words=abs_words, has_abs=has_abs,
        impressions=dev_imps, metadata={},
    )
    return ds, dev_imps, e1_imps, e2_imps


def train_fixed_epochs_structured(
    embeddings: np.ndarray,
    evecs: np.ndarray,
    tr_packed: List[tuple],
    mode: str,
    device: torch.device,
    epochs: int,
    rank: int = 16,
    lam_prior: float = 0.0,
    lam_int: float = 0.0,
    batch_size: int = 128,
    lr: float = 8e-3,
    dropout: float = 0.15,
    seed: int = SEED,
) -> StructuredRanker:
    """Fit StructuredRanker for a strictly LOCKED number of epochs (ZERO test-set peeking!)."""
    set_seed(seed)
    model = StructuredRanker(
        embeddings=embeddings, evecs=evecs, mode=mode,
        base_feat_dim=tr_packed[0][6].shape[1], rank=rank, dropout=dropout,
    ).to(device)
    need_h = mode == "L3_res"

    base_p, high_p = [], []
    for pname, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if pname.startswith("base_linear") or pname in ("res_agg", "att_temp"):
            base_p.append(p)
        else:
            high_p.append(p)
    lr_high = lr if mode in ("L0", "L1", "L2") else lr * 0.4
    opt = torch.optim.Adam([{"params": base_p, "lr": lr}, {"params": high_p, "lr": lr_high}])
    n_tr = len(tr_packed)
    steps_per_ep = math.ceil(n_tr / batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs * steps_per_ep, 1), eta_min=lr * 0.05)
    rng = np.random.default_rng(seed)

    model.train()
    for _ in range(epochs):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, batch_size):
            batch = [tr_packed[i] for i in order[s : s + batch_size]]
            c_id, c_m, y_t, f_t, h_m, hh, h_id, h_l = make_structured_batch(batch, device, need_hist_ids=need_h)
            logits = model(c_id, c_m, f_t, h_m, hh, h_id, h_l)
            loss = listwise_ce_loss(logits, y_t) + model.penalty_term(lam_prior=lam_prior, lam_int=lam_int, lam_base=1e-4)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
    return model


def fit_locked_p1_m3b(train_imps, eval_lists, ds, snaps, C_locked: float = 0.1, seed: int = SEED):
    """Exact P1 M3b pairwise L2 logistic with locked C=0.1."""
    X_tr = [extract_impression_features(imp, ds, snaps[imp.date_key])[:, :14] for imp in train_imps]
    rng = np.random.default_rng(seed)
    diffs = []
    for imp, X in zip(train_imps, X_tr):
        pi = np.flatnonzero(imp.cand_clicks == 1)
        ni = np.flatnonzero(imp.cand_clicks == 0)
        if not len(pi) or not len(ni):
            continue
        k = min(5, len(ni))
        for p in pi:
            diffs.append(X[p] - X[rng.choice(ni, size=k, replace=False)])
    D = np.vstack(diffs).astype(np.float64)
    scale = D.std(axis=0)
    scale[scale < 1e-8] = 1.0
    Ds = D / scale
    clf = LogisticRegression(C=C_locked, fit_intercept=False, max_iter=500, solver="lbfgs")
    clf.fit(np.vstack([Ds, -Ds]), np.concatenate([np.ones(len(Ds), dtype=np.int32), np.zeros(len(Ds), dtype=np.int32)]))
    w = clf.coef_.ravel()

    out = []
    for eval_imps in eval_lists:
        N = len(eval_imps)
        aucs, mrrs, n5s, n10s = np.empty(N), np.empty(N), np.empty(N), np.empty(N)
        for i, imp in enumerate(eval_imps):
            X = extract_impression_features(imp, ds, snaps[imp.date_key])[:, :14]
            sc = (X / scale) @ w
            aucs[i], mrrs[i], n5s[i], n10s[i] = evaluate_impression_exact(sc, imp.cand_clicks)
        out.append((aucs, mrrs, n5s, n10s))
    return out


def train_locked_res_stur(ds, train_imps, eval_imps_list, snaps, device, epochs: int = 5, seed: int = SEED):
    """Fit P4 redesigned ResSTUR_Beh9 for locked 5 epochs on full development (ZERO test peeking)."""
    set_seed(seed)
    X_tr = [extract_impression_features(imp, ds, snaps[imp.date_key]) for imp in train_imps]
    X_ev_list = [[extract_impression_features(imp, ds, snaps[imp.date_key]) for imp in ev] for ev in eval_imps_list]
    cat = np.vstack([x[:, :9] for x in X_tr])
    mu, sd = cat.mean(axis=0), cat.std(axis=0)
    sd[sd < 1e-8] = 1.0
    tr_beh = [((x[:, :9] - mu) / sd).astype(np.float32) for x in X_tr]
    ev_beh_list = [[((x[:, :9] - mu) / sd).astype(np.float32) for x in Xe] for Xe in X_ev_list]

    tr_pack = pack_impressions(train_imps, {}, tr_beh)
    ev_packs = [pack_impressions(ev, {}, eb) for ev, eb in zip(eval_imps_list, ev_beh_list)]

    model = ResidualLSTUR(ds.embeddings, rank=16, use_gru=True, use_content_prior=True, beh_dim=9, num_users=0).to(device)
    head_p, adap_p = [], []
    for pname, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if pname in ("agg_weights", "att_temp", "decay_logit") or "beh_linear" in pname:
            head_p.append(p)
        else:
            adap_p.append(p)
    opt = torch.optim.AdamW([
        {"params": adap_p, "lr": 1e-3, "weight_decay": 5e-2},
        {"params": head_p, "lr": 5e-3, "weight_decay": 1e-3},
    ])
    bs = 64
    n_tr = len(tr_pack)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs * math.ceil(n_tr / bs), 1), eta_min=1e-5)
    rng = np.random.default_rng(seed)

    model.train()
    for _ in range(epochs):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, bs):
            batch = [tr_pack[i] for i in order[s : s + bs]]
            h_id, h_l, u_id, c_id, c_m, y_t, b_t = make_batch_tensors(batch, device)
            logits = model.forward_batch(h_id, h_l, u_id, c_id, c_m, b_t)
            loss = listwise_multi_pos_loss(logits, y_t, c_m)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
            sched.step()

    return [eval_res_lstur(model, ep, device) for ep in ev_packs], model.count_parameters()


def summarize_split_diagnostics(name: str, eval_imps: List[Impression], ref_train_imps: List[Impression]) -> dict:
    tr_users = {x.user_id for x in ref_train_imps}
    tr_news = {int(n) for x in ref_train_imps for n in x.cand_news}
    n_imps = len(eval_imps)
    n_users = len({x.user_id for x in eval_imps})
    cands = sum(len(x.cand_news) for x in eval_imps)
    clks = sum(int(x.cand_clicks.sum()) for x in eval_imps)
    seen_ratio = float(np.mean([x.user_id in tr_users for x in eval_imps]))
    cold_exp = sum(1 for x in eval_imps for n in x.cand_news if int(n) not in tr_news)
    cold_clk = sum(1 for x in eval_imps for n, y in zip(x.cand_news, x.cand_clicks) if y == 1 and int(n) not in tr_news)
    hlens = np.array([len(x.history) for x in eval_imps])
    return {
        "split": name,
        "impressions": n_imps,
        "unique_users": n_users,
        "candidates": cands,
        "clicks": clks,
        "ctr": clks / cands,
        "avg_cands_per_imp": cands / n_imps,
        "seen_reader_imp_ratio": seen_ratio,
        "unseen_reader_imp_ratio": 1.0 - seen_ratio,
        "cold_cand_exp_ratio": cold_exp / cands,
        "cold_click_ratio": cold_clk / clks,
        "hist_0_ratio": float((hlens == 0).mean()),
        "hist_1_5_ratio": float(((hlens >= 1) & (hlens <= 5)).mean()),
        "hist_6_20_ratio": float(((hlens >= 6) & (hlens <= 20)).mean()),
        "hist_gt20_ratio": float((hlens > 20).mean()),
        "hist_median": float(np.median(hlens)),
        "hist_mean": float(hlens.mean()),
    }


def eval_protocol(
    proto_name: str,
    ds: DevDataset,
    train_imps: List[Impression],
    e1_imps: List[Impression],
    e2_imps: List[Impression],
    device: torch.device,
    include_res_stur: bool = True,
) -> dict:
    print(f"\n================ {proto_name} (n_train={len(train_imps):,}) ================")
    mean_vec, evals, evecs = fit_train_eigenbasis(train_imps, ds.embeddings)
    snaps = build_forward_stats(train_imps, ds, eval_dates=(20191115,))

    emb_cen = build_pca_embeddings(ds.embeddings, mean_vec, evecs, 384)
    emb_128 = build_pca_embeddings(ds.embeddings, mean_vec, evecs, 128)
    eye_128 = np.eye(128, dtype=np.float32)

    def build_packs(emb):
        Xtr_r = extract_features_with_custom_emb(train_imps, ds, snaps, custom_emb=emb)
        Xe1_r = extract_features_with_custom_emb(e1_imps, ds, snaps, custom_emb=emb)
        Xe2_r = extract_features_with_custom_emb(e2_imps, ds, snaps, custom_emb=emb)
        Xtr, (Xe1, Xe2), _, _ = standardize_feature_lists(Xtr_r, [Xe1_r, Xe2_r])
        return (
            pack_structured_data(train_imps, Xtr, emb),
            pack_structured_data(e1_imps, Xe1, emb),
            pack_structured_data(e2_imps, Xe2, emb),
        )

    raw_tr, raw_e1, raw_e2 = build_packs(ds.embeddings)
    cen_tr, cen_e1, cen_e2 = build_packs(emb_cen)
    p128_tr, p128_e1, p128_e2 = build_packs(emb_128)

    e1_uids = [x.user_id for x in e1_imps]
    e2_uids = [x.user_id for x in e2_imps]

    models_out: Dict[str, dict] = {}
    arrs_e1: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    arrs_e2: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    def record(name: str, params: int, res_e1, res_e2):
        a1, m1, n51, n101 = res_e1[:4]
        a2, m2, n52, n102 = res_e2[:4]
        arrs_e1[name] = (n101, a1)
        arrs_e2[name] = (n102, a2)
        models_out[name] = {
            "params": params,
            "E1": {"AUC": float(a1.mean()), "MRR": float(m1.mean()), "nDCG@5": float(n51.mean()), "nDCG@10": float(n101.mean())},
            "E2": {"AUC": float(a2.mean()), "MRR": float(m2.mean()), "nDCG@5": float(n52.mean()), "nDCG@10": float(n102.mean())},
        }
        print(
            f"  [{name:<15}] ({params:>6,}p) | "
            f"E1: AUC={a1.mean():.4f} MRR={m1.mean():.4f} nDCG@5={n51.mean():.4f} nDCG@10={n101.mean():.4f} | "
            f"E2: AUC={a2.mean():.4f} MRR={m2.mean():.4f} nDCG@5={n52.mean():.4f} nDCG@10={n102.mean():.4f}"
        )

    # 1. P1 M3b (locked C=0.1)
    m3b_e1, m3b_e2 = fit_locked_p1_m3b(train_imps, [e1_imps, e2_imps], ds, snaps, C_locked=0.1, seed=SEED)
    record("P1_M3b", 14, m3b_e1, m3b_e2)

    # 2-7. Locked structured models (exact locked epochs from P2 dev_val!)
    specs = [
        ("L0_raw", "raw", "L0", 0, 0.0, 0.0, 2, 128, 1e-2, 0.0),
        ("Center_384", "cen", "L0", 0, 0.0, 0.0, 2, 128, 1e-2, 0.0),
        ("PCA_128", "p128", "L0", 0, 0.0, 0.0, 2, 128, 1e-2, 0.0),
        ("PCA128_L1", "p128", "L1", 0, 0.1, 0.0, 4, 128, 8e-3, 0.15),
        ("PCA128_L2", "p128", "L2", 0, 0.1, 0.003, 4, 128, 8e-3, 0.15),
        ("L3_res_r64", "raw", "L3_res", 64, 0.01, 0.002, 9, 64, 4e-3, 0.20),
    ]
    for name, space, mode, r, lp, li, ep, bs, lr, dr in specs:
        if space == "raw":
            emb_u, ev_u, tr_p, e1_p, e2_p = ds.embeddings, evecs, raw_tr, raw_e1, raw_e2
        elif space == "cen":
            emb_u, ev_u, tr_p, e1_p, e2_p = emb_cen, evecs, cen_tr, cen_e1, cen_e2
        else:
            emb_u, ev_u, tr_p, e1_p, e2_p = emb_128, eye_128, p128_tr, p128_e1, p128_e2
        m = train_fixed_epochs_structured(
            emb_u, ev_u, tr_p, mode, device, epochs=ep, rank=r, lam_prior=lp, lam_int=li, batch_size=bs, lr=lr, dropout=dr, seed=SEED
        )
        res1 = evaluate_structured(m, e1_p, device)
        res2 = evaluate_structured(m, e2_p, device)
        record(name, m.count_parameters(), res1, res2)

    # 8. P4 redesigned ResSTUR_Beh9 (locked 5 epochs)
    if include_res_stur:
        (rs1, rs2), rs_params = train_locked_res_stur(ds, train_imps, [e1_imps, e2_imps], snaps, device, epochs=5, seed=SEED)
        record("P4_ResSTUR_Beh9", rs_params, rs1, rs2)

    # Paired reader-clustered bootstrap CIs on E1 and E2
    paired = {"E1": {}, "E2": {}}
    test_pairs = [
        ("Center_384", "L0_raw"),
        ("PCA_128", "L0_raw"),
        ("PCA128_L1", "L0_raw"),
        ("PCA128_L2", "L0_raw"),
        ("PCA128_L2", "P1_M3b"),
        ("PCA128_L2", "PCA_128"),
        ("L3_res_r64", "L0_raw"),
        ("PCA128_L2", "L3_res_r64"),
    ]
    if include_res_stur:
        test_pairs.extend([("P4_ResSTUR_Beh9", "P1_M3b"), ("PCA128_L2", "P4_ResSTUR_Beh9")])

    print(f"  --- Paired Bootstrap 95% CIs ({proto_name}) ---")
    for a, b in test_pairs:
        c1_n = reader_clustered_bootstrap_ci(arrs_e1[a][0] - arrs_e1[b][0], e1_uids, n_boot=N_BOOT, seed=SEED)
        c1_a = reader_clustered_bootstrap_ci(arrs_e1[a][1] - arrs_e1[b][1], e1_uids, n_boot=N_BOOT, seed=SEED)
        c2_n = reader_clustered_bootstrap_ci(arrs_e2[a][0] - arrs_e2[b][0], e2_uids, n_boot=N_BOOT, seed=SEED)
        c2_a = reader_clustered_bootstrap_ci(arrs_e2[a][1] - arrs_e2[b][1], e2_uids, n_boot=N_BOOT, seed=SEED)
        paired["E1"][f"{a}_minus_{b}"] = {"nDCG10": c1_n, "AUC": c1_a}
        paired["E2"][f"{a}_minus_{b}"] = {"nDCG10": c2_n, "AUC": c2_a}
        print(
            f"    {a:<15}-{b:<11} | "
            f"E1: dAUC={c1_a['mean']:+.4f} dnDCG10={c1_n['mean']:+.4f} [{c1_n['ci_low']:+.4f},{c1_n['ci_high']:+.4f}] | "
            f"E2: dAUC={c2_a['mean']:+.4f} dnDCG10={c2_n['mean']:+.4f} [{c2_n['ci_low']:+.4f},{c2_n['ci_high']:+.4f}]"
        )

    # Subgroup breakdown of PCA128_L2 vs L0_raw on E1 & E2 (seen/unseen, cold/warm, hist buckets)
    tr_users = {x.user_id for x in train_imps}
    tr_news = {int(n) for x in train_imps for n in x.cand_news}
    subgroups = {}
    for sp_name, imps, arrs, uids in [("E1", e1_imps, arrs_e1, e1_uids), ("E2", e2_imps, arrs_e2, e2_uids)]:
        seen_m = np.array([x.user_id in tr_users for x in imps], dtype=bool)
        cold_m = np.array([any(int(n) not in tr_news for n in x.cand_news[x.cand_clicks == 1]) for x in imps], dtype=bool)
        hl = np.array([len(x.history) for x in imps])
        masks = {
            "seen": seen_m, "unseen": ~seen_m,
            "cold_click": cold_m, "warm_only": ~cold_m,
            "hist_0": hl == 0, "hist_1_5": (hl >= 1) & (hl <= 5),
            "hist_6_20": (hl >= 6) & (hl <= 20), "hist_gt20": hl > 20,
        }
        subgroups[sp_name] = {}
        for mname, msk in masks.items():
            subgroups[sp_name][mname] = {
                "n": int(msk.sum()),
                "L0_raw": float(arrs["L0_raw"][0][msk].mean()) if msk.any() else None,
                "PCA_128": float(arrs["PCA_128"][0][msk].mean()) if msk.any() else None,
                "PCA128_L2": float(arrs["PCA128_L2"][0][msk].mean()) if msk.any() else None,
                "delta_PCA128L2_vs_L0": float((arrs["PCA128_L2"][0] - arrs["L0_raw"][0])[msk].mean()) if msk.any() else None,
            }
    return {"models": models_out, "paired_tests": paired, "subgroups": subgroups}


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== FINAL ONE-SHOT BLIND EVALUATION ON E1 & E2 (2019-11-15) | device={device} ===")

    ds, dev_all, e1_imps, e2_imps = load_full_dataset_with_e1_e2(DATA_DIR)
    dev_train, _, _ = split_development_by_date(dev_all)

    diag_e1 = summarize_split_diagnostics("E1", e1_imps, dev_all)
    diag_e2 = summarize_split_diagnostics("E2", e2_imps, dev_all)
    print("\n=== Structural Diagnostics of E1 vs E2 (relative to full 6-day development) ===")
    for d in (diag_e1, diag_e2):
        print(
            f"  {d['split']}: imps={d['impressions']:,}, users={d['unique_users']:,}, CTR={100*d['ctr']:.2f}%, "
            f"avg_cands={d['avg_cands_per_imp']:.2f} | seen={100*d['seen_reader_imp_ratio']:.1f}%, "
            f"cold_exp={100*d['cold_cand_exp_ratio']:.1f}%, cold_clk={100*d['cold_click_ratio']:.1f}% | "
            f"hist>20={100*d['hist_gt20_ratio']:.1f}%, hist_0={100*d['hist_0_ratio']:.1f}%, med_hist={d['hist_median']:.0f}"
        )

    # Primary: Full 6-day development (11/09-11/14) -> E1 & E2 (11/15)
    res_full_dev = eval_protocol("Full_Dev_6days_to_E1E2", ds, dev_all, e1_imps, e2_imps, device, include_res_stur=True)

    # Secondary sensitivity: 4-day dev_train (11/09-11/12) -> E1 & E2 (11/15, 3-day-ahead!)
    res_4day = eval_protocol("DevTrain_4days_to_E1E2", ds, dev_train, e1_imps, e2_imps, device, include_res_stur=False)

    out_path = RES_DIR / "final_e1_e2_results.json"
    out_path.write_text(
        json.dumps(
            {
                "diagnostics": {"E1": diag_e1, "E2": diag_e2},
                "full_dev_6days": res_full_dev,
                "dev_train_4days_sensitivity": res_4day,
                "elapsed_sec": time.time() - t0,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved Final E1/E2 Blind Evaluation to {out_path} ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
