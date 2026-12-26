"""Problem 4 complete reproduction & applicability study for LSTUR (An et al., ACL 2019).

Aligned with official Microsoft Recommenders (`recommenders-team/recommenders`:
`recommenders/models/newsrec/models/lstur.py` & `examples/00_quick_start/lstur_MIND.ipynb`)
and original paper ACL 2019 (DOI: 10.18653/v1/P19-1033, Eq. 1-6).

Strictly uses ONLY `development` impressions (`dev_train` 11/09-11/12 -> `dev_val` 11/13).
Never accesses `dev_late`, `E1`, or `E2`.

Outputs:
- p4_work/results/p4_results.json
- p4_work/figures/fig1_p4_setup_and_params.{png,pdf}
- p4_work/figures/fig2_p4_main_reproduction.{png,pdf}
- p4_work/figures/fig3_p4_masking_ablation.{png,pdf}
- p4_work/figures/fig4_p4_applicability.{png,pdf}
"""
from __future__ import annotations

import json
import pickle
import random
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from torch.utils.data import DataLoader, Dataset

# Reuse Problem 1 unified data & exact metric utilities
P4_DIR = Path(__file__).resolve().parent
PROJ_DIR = P4_DIR.parent
sys.path.insert(0, str(PROJ_DIR / "p1"))

from data_utils import (
    BEHAVIOR_COLS,
    EMB_COLS,
    build_forward_stats,
    extract_impression_features,
    load_development_dataset,
    split_development_by_date,
)
from lstur_model import GloVeCNNNewsEncoder, LSTURNet, MiniLMNewsEncoder
from metrics import (
    evaluate_impression_exact,
    reader_clustered_bootstrap_ci,
    reader_clustered_subgroup_diff_ci,
)

DATA_DIR = PROJ_DIR / "data"
UTILS_DIR = P4_DIR / "mind_utils"
RES_DIR = P4_DIR / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)

SEED = 20261226
TITLE_SIZE = 30
HIS_SIZE = 50
NPRATIO = 4
N_BOOT = 2000


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def word_tokenize(sent: str) -> List[str]:
    """Exact tokenizer used in Microsoft Recommenders `newsrec_utils.word_tokenize`."""
    pat = re.compile(r"[\w]+|[.,!?;|]")
    if isinstance(sent, str):
        return pat.findall(sent.lower())
    return []


def load_titles_and_glove(
    data_dir: Path,
    utils_dir: Path,
    news_id_to_row: Dict[str, int],
) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    """Build (num_news, TITLE_SIZE) word index matrix using official MINDsmall GloVe utils."""
    with (utils_dir / "word_dict.pkl").open("rb") as f:
        word_dict: Dict[str, int] = pickle.load(f)
    word_emb = np.load(utils_dir / "embedding.npy").astype(np.float32)

    num_news = len(news_id_to_row)
    title_ids = np.zeros((num_news, TITLE_SIZE), dtype=np.int32)
    matched_tokens = 0
    total_tokens = 0

    with (data_dir / "MINDsmall_train" / "news.tsv").open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 4:
                continue
            row = news_id_to_row.get(parts[0])
            if row is None:
                continue
            toks = word_tokenize(parts[3])[:TITLE_SIZE]
            for j, tok in enumerate(toks):
                total_tokens += 1
                wid = word_dict.get(tok, 0)
                if wid > 0:
                    matched_tokens += 1
                    title_ids[row, j] = wid

    stats = {
        "vocab_size": int(word_emb.shape[0]),
        "word_emb_dim": int(word_emb.shape[1]),
        "title_token_coverage": float(matched_tokens / max(total_tokens, 1)),
        "total_title_tokens": int(total_tokens),
    }
    return title_ids, word_emb, stats


def build_user_vocab(train_imps) -> Dict[str, int]:
    """Map dev_train users to 1..U; 0 is strictly reserved for <UNK> / unseen / masked."""
    u2id: Dict[str, int] = {}
    for imp in train_imps:
        if imp.user_id not in u2id:
            u2id[imp.user_id] = len(u2id) + 1
    return u2id


def build_history_tensors(imps, u2id: Dict[str, int]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build padded history news row indices (N, HIS_SIZE), lengths (N,), user ids (N,)."""
    n = len(imps)
    hist_arr = np.zeros((n, HIS_SIZE), dtype=np.int32)
    hist_len = np.zeros(n, dtype=np.int32)
    uid_arr = np.zeros(n, dtype=np.int32)
    for i, imp in enumerate(imps):
        h = imp.history[-HIS_SIZE:] if len(imp.history) > HIS_SIZE else imp.history
        L = len(h)
        if L > 0:
            hist_arr[i, :L] = h
        hist_len[i] = L
        uid_arr[i] = u2id.get(imp.user_id, 0)
    return hist_arr, hist_len, uid_arr


class LSTURTrainDataset(Dataset):
    """Per-positive impression dataset with dynamic K=4 negative sampling (ACL 2019 Eq. 5)."""

    def __init__(
        self,
        imps,
        hist_arr: np.ndarray,
        hist_len: np.ndarray,
        uid_arr: np.ndarray,
        npratio: int = NPRATIO,
        beh_feats_list: Optional[List[np.ndarray]] = None,
        seed: int = SEED,
    ) -> None:
        self.samples: List[Tuple[int, int, np.ndarray, Optional[int]]] = []
        self.hist_arr = hist_arr
        self.hist_len = hist_len
        self.uid_arr = uid_arr
        self.npratio = npratio
        self.beh_feats_list = beh_feats_list
        self.rng = np.random.default_rng(seed)

        for imp_idx, imp in enumerate(imps):
            pos_pos = np.flatnonzero(imp.cand_clicks == 1)
            neg_pos = np.flatnonzero(imp.cand_clicks == 0)
            if len(pos_pos) == 0 or len(neg_pos) == 0:
                continue
            for p_local in pos_pos:
                self.samples.append((imp_idx, int(p_local), neg_pos, imp.cand_news))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        imp_idx, p_local, neg_pos, cand_news = self.samples[idx]
        replace = len(neg_pos) < self.npratio
        chosen_neg = self.rng.choice(neg_pos, size=self.npratio, replace=replace)
        local_idx = np.empty(1 + self.npratio, dtype=np.int64)
        local_idx[0] = p_local
        local_idx[1:] = chosen_neg
        cand_rows = cand_news[local_idx].astype(np.int64)

        if self.beh_feats_list is not None:
            cand_beh = self.beh_feats_list[imp_idx][local_idx].astype(np.float32)
        else:
            cand_beh = np.zeros((1 + self.npratio, 1), dtype=np.float32)

        return (
            self.hist_arr[imp_idx].astype(np.int64),
            int(self.hist_len[imp_idx]),
            int(self.uid_arr[imp_idx]),
            cand_rows,
            cand_beh,
        )


class HybridLSTURNet(nn.Module):
    """Joint LSTUR + linear behavior score (tests adding P1 9 behavior feats directly into LSTUR)."""

    def __init__(self, lstur: LSTURNet, beh_dim: int = 9) -> None:
        super().__init__()
        self.lstur = lstur
        self.beh_linear = nn.Linear(beh_dim, 1, bias=False)
        nn.init.zeros_(self.beh_linear.weight)

    def count_parameters(self) -> dict:
        d = self.lstur.count_parameters()
        beh_p = sum(p.numel() for p in self.beh_linear.parameters() if p.requires_grad)
        d["behavior_linear"] = int(beh_p)
        d["total_trainable"] += int(beh_p)
        return d


@torch.no_grad()
def encode_all_news(
    news_encoder: nn.Module,
    title_ids_t: torch.Tensor,
    cat_ids_t: torch.Tensor,
    sub_ids_t: torch.Tensor,
    is_minilm: bool,
    device: torch.device,
    batch_size: int = 1024,
) -> torch.Tensor:
    news_encoder.eval()
    num_news = len(cat_ids_t)
    outs = []
    for start in range(0, num_news, batch_size):
        end = min(start + batch_size, num_news)
        c = cat_ids_t[start:end].to(device)
        s = sub_ids_t[start:end].to(device)
        if is_minilm:
            n_idx = torch.arange(start, end, dtype=torch.long, device=device)
            v = news_encoder(n_idx, c, s)
        else:
            t = title_ids_t[start:end].to(device)
            v = news_encoder(t, c, s)
        outs.append(v)
    return torch.cat(outs, dim=0)  # (num_news, d_news) on device


@torch.no_grad()
def evaluate_lstur_on_val(
    model: nn.Module,
    val_imps,
    val_hist_arr: np.ndarray,
    val_hist_len: np.ndarray,
    val_uid_arr: np.ndarray,
    title_ids_t: torch.Tensor,
    cat_ids_t: torch.Tensor,
    sub_ids_t: torch.Tensor,
    is_minilm: bool,
    device: torch.device,
    val_beh_feats: Optional[List[np.ndarray]] = None,
) -> Tuple[Dict[str, float], np.ndarray]:
    """Fast exact evaluation on all validation impressions (returns summary dict + per-imp nDCG@10)."""
    model.eval()
    is_hybrid = isinstance(model, HybridLSTURNet)
    lstur = model.lstur if is_hybrid else model

    news_vecs = encode_all_news(
        lstur.news_encoder, title_ids_t, cat_ids_t, sub_ids_t, is_minilm, device
    )  # (num_news, d_news)

    # Encode all validation users in batches
    n_val = len(val_imps)
    user_vecs_list = []
    bs = 512
    for start in range(0, n_val, bs):
        end = min(start + bs, n_val)
        h_idx = torch.from_numpy(val_hist_arr[start:end]).long().to(device)
        h_len = torch.from_numpy(val_hist_len[start:end]).long().to(device)
        u_id = torch.from_numpy(val_uid_arr[start:end]).long().to(device)
        h_vecs = news_vecs[h_idx]
        # Zero out padded positions
        pos = torch.arange(HIS_SIZE, device=device).unsqueeze(0)
        pad_mask = (pos < h_len.unsqueeze(1)).unsqueeze(-1)
        h_vecs = h_vecs * pad_mask
        u_v = lstur.encode_user_from_hist_vecs(h_vecs, h_len, u_id)
        user_vecs_list.append(u_v.cpu().numpy())

    user_vecs_np = np.concatenate(user_vecs_list, axis=0)  # (n_val, d_news)
    news_vecs_np = news_vecs.cpu().numpy()
    beh_w = model.beh_linear.weight.detach().cpu().numpy().ravel() if is_hybrid else None

    aucs = np.empty(n_val, dtype=np.float64)
    mrrs = np.empty(n_val, dtype=np.float64)
    n5s = np.empty(n_val, dtype=np.float64)
    n10s = np.empty(n_val, dtype=np.float64)

    for i, imp in enumerate(val_imps):
        scores = news_vecs_np[imp.cand_news] @ user_vecs_np[i]
        if is_hybrid and val_beh_feats is not None:
            scores = scores + val_beh_feats[i] @ beh_w
        aucs[i], mrrs[i], n5s[i], n10s[i] = evaluate_impression_exact(scores, imp.cand_clicks)

    summary = {
        "AUC": float(aucs.mean()),
        "MRR": float(mrrs.mean()),
        "nDCG@5": float(n5s.mean()),
        "nDCG@10": float(n10s.mean()),
    }
    return summary, n10s, aucs


def train_and_eval_model(
    name: str,
    model: nn.Module,
    train_imps,
    val_imps,
    tr_hist: np.ndarray,
    tr_len: np.ndarray,
    tr_uid: np.ndarray,
    va_hist: np.ndarray,
    va_len: np.ndarray,
    va_uid: np.ndarray,
    title_ids_t: torch.Tensor,
    cat_ids_t: torch.Tensor,
    sub_ids_t: torch.Tensor,
    is_minilm: bool,
    device: torch.device,
    epochs: int = 5,
    batch_size: int = 128,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
    tr_beh_feats: Optional[List[np.ndarray]] = None,
    va_beh_feats: Optional[List[np.ndarray]] = None,
    seed: int = SEED,
) -> Tuple[dict, np.ndarray, np.ndarray]:
    """Train model with Adam + K=4 negative sampling softmax CE; select best epoch on dev_val nDCG@10."""
    set_seed(seed)
    t0 = time.time()
    model = model.to(device)
    is_hybrid = isinstance(model, HybridLSTURNet)
    lstur = model.lstur if is_hybrid else model

    title_dev = title_ids_t.to(device)
    cat_dev = cat_ids_t.to(device)
    sub_dev = sub_ids_t.to(device)

    ds_train = LSTURTrainDataset(
        train_imps, tr_hist, tr_len, tr_uid, npratio=NPRATIO, beh_feats_list=tr_beh_feats, seed=seed
    )
    loader = DataLoader(ds_train, batch_size=batch_size, shuffle=True, drop_last=False, num_workers=0)

    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=weight_decay
    )

    best_ndcg10 = -1.0
    best_summary = None
    best_n10_arr = None
    best_auc_arr = None
    best_epoch = 0
    history_curve = []

    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        n_batches = 0

        for h_idx, h_len, u_id, c_idx, c_beh in loader:
            h_idx = h_idx.to(device, non_blocking=True)
            h_len = h_len.to(device, non_blocking=True)
            u_id = u_id.to(device, non_blocking=True)
            c_idx = c_idx.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            # Deduplicate news indices inside batch for massive speed boost!
            flat_h = h_idx.reshape(-1)
            flat_c = c_idx.reshape(-1)
            all_ids = torch.cat([flat_h, flat_c], dim=0)
            uniq_ids, inv = torch.unique(all_ids, return_inverse=True)

            if is_minilm:
                uniq_vecs = lstur.news_encoder(uniq_ids, cat_dev[uniq_ids], sub_dev[uniq_ids])
            else:
                uniq_vecs = lstur.news_encoder(title_dev[uniq_ids], cat_dev[uniq_ids], sub_dev[uniq_ids])

            n_h_flat = flat_h.numel()
            h_vecs = uniq_vecs[inv[:n_h_flat]].view(h_idx.shape[0], HIS_SIZE, -1)
            c_vecs = uniq_vecs[inv[n_h_flat:]].view(c_idx.shape[0], c_idx.shape[1], -1)

            # Zero out padded history slots
            pos = torch.arange(HIS_SIZE, device=device).unsqueeze(0)
            pad_mask = (pos < h_len.unsqueeze(1)).unsqueeze(-1)
            h_vecs = h_vecs * pad_mask

            u_vecs = lstur.encode_user_from_hist_vecs(h_vecs, h_len, u_id)  # (B, D)
            logits = torch.bmm(c_vecs, u_vecs.unsqueeze(-1)).squeeze(-1)  # (B, 1+K)
            if is_hybrid:
                c_beh = c_beh.to(device, non_blocking=True)
                logits = logits + model.beh_linear(c_beh).squeeze(-1)

            targets = torch.zeros(logits.shape[0], dtype=torch.long, device=device)
            loss = F.cross_entropy(logits, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            total_loss += float(loss.item())
            n_batches += 1

        val_sum, n10_arr, auc_arr = evaluate_lstur_on_val(
            model, val_imps, va_hist, va_len, va_uid,
            title_ids_t, cat_ids_t, sub_ids_t, is_minilm, device, va_beh_feats
        )
        avg_loss = total_loss / max(n_batches, 1)
        history_curve.append({"epoch": ep, "train_loss": avg_loss, **val_sum})
        if val_sum["nDCG@10"] > best_ndcg10:
            best_ndcg10 = val_sum["nDCG@10"]
            best_summary = val_sum
            best_n10_arr = n10_arr.copy()
            best_auc_arr = auc_arr.copy()
            best_epoch = ep

    elapsed = time.time() - t0
    params = model.count_parameters()
    print(
        f"  [{name:<24}] best_ep={best_epoch}/{epochs} | "
        f"AUC={best_summary['AUC']:.4f} MRR={best_summary['MRR']:.4f} "
        f"nDCG@5={best_summary['nDCG@5']:.4f} nDCG@10={best_summary['nDCG@10']:.4f} | "
        f"params={params['total_trainable']:,} | {elapsed:.1f}s"
    )
    info = {
        "best_epoch": best_epoch,
        "elapsed_sec": float(elapsed),
        "params": params,
        "best_val": best_summary,
        "epoch_curve": history_curve,
    }
    return info, best_n10_arr, best_auc_arr


def fit_p1_m3b_on_subset(
    ds,
    train_imps,
    val_imps,
    seed: int = SEED,
) -> Tuple[dict, np.ndarray, np.ndarray]:
    """Re-fit P1's 14-feature M3b baseline cleanly on any training subset (100% or 15%)."""
    snaps = build_forward_stats(train_imps, ds, eval_dates=(20191113,))
    X_tr = [extract_impression_features(imp, ds, snaps[imp.date_key]) for imp in train_imps]
    X_va = [extract_impression_features(imp, ds, snaps[imp.date_key]) for imp in val_imps]

    feat_cols = BEHAVIOR_COLS + EMB_COLS
    col_idx = [i for i, c in enumerate(BEHAVIOR_COLS + EMB_COLS)]  # first 14 cols of ALL_FEATURE_COLS

    rng = np.random.default_rng(seed)
    diffs = []
    for imp, X in zip(train_imps, X_tr):
        X14 = X[:, :14]
        pos = np.flatnonzero(imp.cand_clicks == 1)
        neg = np.flatnonzero(imp.cand_clicks == 0)
        if len(pos) == 0 or len(neg) == 0:
            continue
        for p in pos:
            k = min(5, len(neg))
            chosen = rng.choice(neg, size=k, replace=False)
            diffs.append(X14[p] - X14[chosen])
    D = np.vstack(diffs).astype(np.float64)
    scale = D.std(axis=0)
    scale[scale < 1e-8] = 1.0
    D_s = D / scale

    X_pair = np.vstack([D_s, -D_s])
    y_pair = np.concatenate([np.ones(len(D_s), dtype=np.int32), np.zeros(len(D_s), dtype=np.int32)])

    best_ndcg = -1.0
    best_res = None
    best_n10 = None
    best_auc = None
    best_C = 0.1
    for C in (0.001, 0.01, 0.1, 1.0):
        clf = LogisticRegression(C=C, fit_intercept=False, max_iter=500, solver="lbfgs")
        clf.fit(X_pair, y_pair)
        w = clf.coef_.ravel()
        aucs = np.empty(len(val_imps))
        mrrs = np.empty(len(val_imps))
        n5s = np.empty(len(val_imps))
        n10s = np.empty(len(val_imps))
        for i, (imp, X) in enumerate(zip(val_imps, X_va)):
            sc = (X[:, :14] / scale) @ w
            aucs[i], mrrs[i], n5s[i], n10s[i] = evaluate_impression_exact(sc, imp.cand_clicks)
        m10 = float(n10s.mean())
        if m10 > best_ndcg:
            best_ndcg = m10
            best_C = C
            best_res = {
                "AUC": float(aucs.mean()),
                "MRR": float(mrrs.mean()),
                "nDCG@5": float(n5s.mean()),
                "nDCG@10": m10,
            }
            best_n10 = n10s
            best_auc = aucs
    return {"best_C": best_C, "params": {"total_trainable": 14}, "best_val": best_res}, best_n10, best_auc


def main() -> None:
    t_all = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Problem 4 LSTUR Reproduction & Applicability Study | device={device} ===")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # 1. Load unified development split (strictly matching P1)
    ds = load_development_dataset(DATA_DIR)
    dev_train, dev_val, _dev_late = split_development_by_date(ds.impressions)
    print(f"Split: dev_train={len(dev_train):,}, dev_val={len(dev_val):,} (dev_late untouched)")

    # 2. Load official MINDsmall GloVe embeddings + tokenize titles
    title_ids, word_emb, glove_stats = load_titles_and_glove(DATA_DIR, UTILS_DIR, ds.news_id_to_row)
    print(
        f"GloVe loaded: vocab={glove_stats['vocab_size']:,}, dim={glove_stats['word_emb_dim']}, "
        f"title token coverage={100*glove_stats['title_token_coverage']:.2f}%"
    )

    title_ids_t = torch.from_numpy(title_ids).long()
    cat_ids_t = torch.from_numpy(ds.cat_arr).long()
    sub_ids_t = torch.from_numpy(ds.sub_arr).long()
    num_cats = len(ds.cat_names)
    num_subs = len(ds.sub_names)

    # User vocab & histories (100% dev_train)
    u2id_full = build_user_vocab(dev_train)
    num_users_full = len(u2id_full) + 1
    tr_hist, tr_len, tr_uid = build_history_tensors(dev_train, u2id_full)
    va_hist, va_len, va_uid = build_history_tensors(dev_val, u2id_full)

    # Subgroup masks on dev_val
    val_user_ids = [imp.user_id for imp in dev_val]
    train_users = set(u2id_full.keys())
    val_seen_mask = np.array([imp.user_id in train_users for imp in dev_val], dtype=bool)
    val_unseen_mask = ~val_seen_mask
    train_cand_news = {int(n) for imp in dev_train for n in imp.cand_news}
    val_cold_click_mask = np.array(
        [any(int(n) not in train_cand_news for n in imp.cand_news[imp.cand_clicks == 1]) for imp in dev_val],
        dtype=bool,
    )
    val_warm_only_mask = ~val_cold_click_mask

    # Also build standardized 9 behavior features for Hybrid model (strictly forward, zero leakage)
    snaps_full = build_forward_stats(dev_train, ds, eval_dates=(20191113,))
    X_tr_all = [extract_impression_features(imp, ds, snaps_full[imp.date_key]) for imp in dev_train]
    X_va_all = [extract_impression_features(imp, ds, snaps_full[imp.date_key]) for imp in dev_val]
    beh_concat = np.vstack([x[:, :9] for x in X_tr_all])
    beh_mean = beh_concat.mean(axis=0)
    beh_std = beh_concat.std(axis=0)
    beh_std[beh_std < 1e-8] = 1.0
    tr_beh_norm = [((x[:, :9] - beh_mean) / beh_std).astype(np.float32) for x in X_tr_all]
    va_beh_norm = [((x[:, :9] - beh_mean) / beh_std).astype(np.float32) for x in X_va_all]

    all_models: Dict[str, dict] = {}
    n10_arrays: Dict[str, np.ndarray] = {}
    auc_arrays: Dict[str, np.ndarray] = {}

    # ------------------------------------------------------------------
    # BLOCK 1: Main Reproduction (ACL 2019 Table 2, Fig. 4, Fig. 5, Fig. 7)
    # ------------------------------------------------------------------
    print("\n[Block 1] ACL 2019 Main Reproduction (GloVe 300d + 1D CNN + Word Att + Topic/Subtopic)")
    block1_specs = [
        ("LTUR", "ltur", 0.0, True, 300, 50, 50),
        ("Avg_Pool", "avg", 0.0, True, 300, 50, 50),
        ("STUR_GRU", "stur", 0.0, True, 300, 50, 50),
        ("LSTUR_con_p05", "lstur_con", 0.5, True, 300, 50, 50),
        ("LSTUR_ini_p05", "lstur_ini", 0.5, True, 300, 50, 50),
        ("LSTUR_ini_notopic", "lstur_ini", 0.5, False, 400, 0, 0),
    ]
    for name, mode, p_mask, use_topic, nf, td, sd in block1_specs:
        set_seed(SEED)
        ne = GloVeCNNNewsEncoder(
            word_emb, num_cats, num_subs,
            cnn_filters=nf, window_size=3, att_hidden_dim=200,
            topic_dim=td, subtopic_dim=sd, dropout=0.2, use_topic=use_topic,
        )
        net = LSTURNet(ne, num_users=num_users_full, mode=mode, mask_prob=p_mask)
        info, n10_arr, auc_arr = train_and_eval_model(
            name, net, dev_train, dev_val, tr_hist, tr_len, tr_uid, va_hist, va_len, va_uid,
            title_ids_t, cat_ids_t, sub_ids_t, is_minilm=False, device=device,
            epochs=5, batch_size=128, lr=8e-4, seed=SEED,
        )
        all_models[name] = info
        n10_arrays[name] = n10_arr
        auc_arrays[name] = auc_arr

    # ------------------------------------------------------------------
    # BLOCK 2: Masking Probability Sweep (ACL 2019 Fig. 8 + Seen/Unseen)
    # ------------------------------------------------------------------
    print("\n[Block 2] Long-Term Masking Probability Sweep (p in {0.0, 0.3, 0.5, 0.8})")
    masking_results = {}
    for p_mask in (0.0, 0.3, 0.5, 0.8):
        key = f"LSTUR_ini_p{int(round(p_mask * 10)):02d}"
        if key in all_models:
            info = all_models[key]
            n10_arr = n10_arrays[key]
            auc_arr = auc_arrays[key]
        else:
            set_seed(SEED)
            ne = GloVeCNNNewsEncoder(
                word_emb, num_cats, num_subs,
                cnn_filters=300, window_size=3, att_hidden_dim=200,
                topic_dim=50, subtopic_dim=50, dropout=0.2, use_topic=True,
            )
            net = LSTURNet(ne, num_users=num_users_full, mode="lstur_ini", mask_prob=p_mask)
            info, n10_arr, auc_arr = train_and_eval_model(
                key, net, dev_train, dev_val, tr_hist, tr_len, tr_uid, va_hist, va_len, va_uid,
                title_ids_t, cat_ids_t, sub_ids_t, is_minilm=False, device=device,
                epochs=5, batch_size=128, lr=8e-4, seed=SEED,
            )
            all_models[key] = info
            n10_arrays[key] = n10_arr
            auc_arrays[key] = auc_arr

        masking_results[str(p_mask)] = {
            "overall_nDCG10": float(n10_arr.mean()),
            "overall_AUC": float(auc_arr.mean()),
            "seen_nDCG10": float(n10_arr[val_seen_mask].mean()),
            "unseen_nDCG10": float(n10_arr[val_unseen_mask].mean()),
            "seen_AUC": float(auc_arr[val_seen_mask].mean()),
            "unseen_AUC": float(auc_arr[val_unseen_mask].mean()),
            "best_epoch": info["best_epoch"],
        }

    # ------------------------------------------------------------------
    # BLOCK 3: Project Applicability (MiniLM Bridge + Hybrid + 15% Low-Data)
    # ------------------------------------------------------------------
    print("\n[Block 3A] Project Bridge: Frozen 384-d MiniLM Adapter & Hybrid with P1 Behavior")
    for name, mode, p_mask, use_hybrid in [
        ("STUR_MiniLM", "stur", 0.0, False),
        ("LSTUR_ini_MiniLM", "lstur_ini", 0.5, False),
        ("Hybrid_STUR_MiniLM_Beh", "stur", 0.0, True),
        ("Hybrid_LSTUR_MiniLM_Beh", "lstur_ini", 0.5, True),
    ]:
        set_seed(SEED)
        ne = MiniLMNewsEncoder(
            ds.embeddings, num_cats, num_subs,
            proj_dim=300, topic_dim=50, subtopic_dim=50, dropout=0.2, use_topic=True,
        )
        base_net = LSTURNet(ne, num_users=num_users_full, mode=mode, mask_prob=p_mask)
        net = HybridLSTURNet(base_net, beh_dim=9) if use_hybrid else base_net
        info, n10_arr, auc_arr = train_and_eval_model(
            name, net, dev_train, dev_val, tr_hist, tr_len, tr_uid, va_hist, va_len, va_uid,
            title_ids_t, cat_ids_t, sub_ids_t, is_minilm=True, device=device,
            epochs=6, batch_size=128, lr=1e-3,
            tr_beh_feats=tr_beh_norm if use_hybrid else None,
            va_beh_feats=va_beh_norm if use_hybrid else None,
            seed=SEED,
        )
        all_models[name] = info
        n10_arrays[name] = n10_arr
        auc_arrays[name] = auc_arr

    # Recompute P1 M3b on 100% dev_train for exact paired bootstrap comparison
    p1_m3b_full_info, p1_m3b_full_n10, p1_m3b_full_auc = fit_p1_m3b_on_subset(ds, dev_train, dev_val, seed=SEED)
    all_models["P1_M3b_full"] = p1_m3b_full_info
    n10_arrays["P1_M3b_full"] = p1_m3b_full_n10
    auc_arrays["P1_M3b_full"] = p1_m3b_full_auc
    print(
        f"  [{'P1_M3b_full':<24}] C={p1_m3b_full_info['best_C']} | "
        f"AUC={p1_m3b_full_info['best_val']['AUC']:.4f} nDCG@10={p1_m3b_full_info['best_val']['nDCG@10']:.4f}"
    )

    # ------------------------------------------------------------------
    # BLOCK 3B: Low-Data Stress Test (15% dev_train = 2,898 impressions, mirroring P3!)
    # ------------------------------------------------------------------
    print("\n[Block 3B] Low-Data Stress Test (15% dev_train = 2,898 impressions, mirroring Problem 3)")
    rng_sub = np.random.default_rng(SEED + 315)
    n_sub15 = int(round(0.15 * len(dev_train)))
    sub15_idx = np.sort(rng_sub.choice(len(dev_train), size=n_sub15, replace=False))
    dev_train_15 = [dev_train[i] for i in sub15_idx]
    u2id_15 = build_user_vocab(dev_train_15)
    num_users_15 = len(u2id_15) + 1
    tr15_hist, tr15_len, tr15_uid = build_history_tensors(dev_train_15, u2id_15)
    va15_hist, va15_len, va15_uid = build_history_tensors(dev_val, u2id_15)
    val_unseen_15 = float(np.mean([imp.user_id not in u2id_15 for imp in dev_val]))
    print(f"  15% subset: {len(dev_train_15):,} imps, {len(u2id_15):,} users | dev_val unseen ratio rises to {100*val_unseen_15:.1f}%")

    lowdata_models: Dict[str, dict] = {}
    for name, is_minilm, mode, p_mask in [
        ("LSTUR_ini_p05_15pct", False, "lstur_ini", 0.5),
        ("STUR_GRU_15pct", False, "stur", 0.0),
        ("LSTUR_ini_MiniLM_15pct", True, "lstur_ini", 0.5),
        ("STUR_MiniLM_15pct", True, "stur", 0.0),
    ]:
        set_seed(SEED)
        if is_minilm:
            ne = MiniLMNewsEncoder(
                ds.embeddings, num_cats, num_subs,
                proj_dim=300, topic_dim=50, subtopic_dim=50, dropout=0.2, use_topic=True,
            )
            lr_use, ep_use = 1e-3, 6
        else:
            ne = GloVeCNNNewsEncoder(
                word_emb, num_cats, num_subs,
                cnn_filters=300, window_size=3, att_hidden_dim=200,
                topic_dim=50, subtopic_dim=50, dropout=0.2, use_topic=True,
            )
            lr_use, ep_use = 8e-4, 6
        net = LSTURNet(ne, num_users=num_users_15, mode=mode, mask_prob=p_mask)
        info, n10_arr, auc_arr = train_and_eval_model(
            name, net, dev_train_15, dev_val, tr15_hist, tr15_len, tr15_uid, va15_hist, va15_len, va15_uid,
            title_ids_t, cat_ids_t, sub_ids_t, is_minilm=is_minilm, device=device,
            epochs=ep_use, batch_size=64, lr=lr_use, seed=SEED,
        )
        lowdata_models[name] = info
        n10_arrays[name] = n10_arr

    p1_m3b_15_info, p1_m3b_15_n10, _ = fit_p1_m3b_on_subset(ds, dev_train_15, dev_val, seed=SEED)
    lowdata_models["P1_M3b_15pct"] = p1_m3b_15_info
    n10_arrays["P1_M3b_15pct"] = p1_m3b_15_n10
    print(
        f"  [{'P1_M3b_15pct':<24}] C={p1_m3b_15_info['best_C']} | "
        f"AUC={p1_m3b_15_info['best_val']['AUC']:.4f} nDCG@10={p1_m3b_15_info['best_val']['nDCG@10']:.4f}"
    )

    # ------------------------------------------------------------------
    # Paired Reader-Clustered Bootstrap Comparisons & Subgroup Breakdowns
    # ------------------------------------------------------------------
    print("\n[Stats] Computing 2,000-resample reader-clustered paired bootstrap CIs...")
    paired_tests = {
        "LSTUR_ini_minus_LTUR": reader_clustered_bootstrap_ci(
            n10_arrays["LSTUR_ini_p05"] - n10_arrays["LTUR"], val_user_ids, n_boot=N_BOOT, seed=SEED + 1
        ),
        "LSTUR_ini_minus_STUR": reader_clustered_bootstrap_ci(
            n10_arrays["LSTUR_ini_p05"] - n10_arrays["STUR_GRU"], val_user_ids, n_boot=N_BOOT, seed=SEED + 2
        ),
        "LSTUR_ini_minus_Avg": reader_clustered_bootstrap_ci(
            n10_arrays["LSTUR_ini_p05"] - n10_arrays["Avg_Pool"], val_user_ids, n_boot=N_BOOT, seed=SEED + 3
        ),
        "LSTUR_ini_minus_con": reader_clustered_bootstrap_ci(
            n10_arrays["LSTUR_ini_p05"] - n10_arrays["LSTUR_con_p05"], val_user_ids, n_boot=N_BOOT, seed=SEED + 4
        ),
        "LSTUR_ini_topic_gain": reader_clustered_bootstrap_ci(
            n10_arrays["LSTUR_ini_p05"] - n10_arrays["LSTUR_ini_notopic"], val_user_ids, n_boot=N_BOOT, seed=SEED + 5
        ),
        "Masking_p05_minus_p00_overall": reader_clustered_bootstrap_ci(
            n10_arrays["LSTUR_ini_p05"] - n10_arrays["LSTUR_ini_p00"], val_user_ids, n_boot=N_BOOT, seed=SEED + 6
        ),
        "Masking_p05_minus_p00_unseen": reader_clustered_bootstrap_ci(
            n10_arrays["LSTUR_ini_p05"] - n10_arrays["LSTUR_ini_p00"], val_user_ids, mask=val_unseen_mask, n_boot=N_BOOT, seed=SEED + 7
        ),
        "Masking_p05_minus_p00_seen": reader_clustered_bootstrap_ci(
            n10_arrays["LSTUR_ini_p05"] - n10_arrays["LSTUR_ini_p00"], val_user_ids, mask=val_seen_mask, n_boot=N_BOOT, seed=SEED + 8
        ),
        "MiniLM_minus_GloVe_LSTUR": reader_clustered_bootstrap_ci(
            n10_arrays["LSTUR_ini_MiniLM"] - n10_arrays["LSTUR_ini_p05"], val_user_ids, n_boot=N_BOOT, seed=SEED + 9
        ),
        "P1_M3b_minus_LSTUR_GloVe": reader_clustered_bootstrap_ci(
            n10_arrays["P1_M3b_full"] - n10_arrays["LSTUR_ini_p05"], val_user_ids, n_boot=N_BOOT, seed=SEED + 10
        ),
        "Hybrid_STUR_minus_P1_M3b": reader_clustered_bootstrap_ci(
            n10_arrays["Hybrid_STUR_MiniLM_Beh"] - n10_arrays["P1_M3b_full"], val_user_ids, n_boot=N_BOOT, seed=SEED + 11
        ),
        "Hybrid_LSTUR_minus_P1_M3b": reader_clustered_bootstrap_ci(
            n10_arrays["Hybrid_LSTUR_MiniLM_Beh"] - n10_arrays["P1_M3b_full"], val_user_ids, n_boot=N_BOOT, seed=SEED + 12
        ),
        "LowData15_M3b_minus_LSTUR_GloVe": reader_clustered_bootstrap_ci(
            n10_arrays["P1_M3b_15pct"] - n10_arrays["LSTUR_ini_p05_15pct"], val_user_ids, n_boot=N_BOOT, seed=SEED + 13
        ),
    }

    # Subgroup metrics (seen/unseen, cold/warm) for key models
    subgroup_table = {}
    for mkey in [
        "LTUR", "STUR_GRU", "LSTUR_con_p05", "LSTUR_ini_p05", "LSTUR_ini_notopic",
        "STUR_MiniLM", "LSTUR_ini_MiniLM", "P1_M3b_full",
        "Hybrid_STUR_MiniLM_Beh", "Hybrid_LSTUR_MiniLM_Beh",
    ]:
        arr = n10_arrays[mkey]
        subgroup_table[mkey] = {
            "overall": float(arr.mean()),
            "seen": float(arr[val_seen_mask].mean()),
            "unseen": float(arr[val_unseen_mask].mean()),
            "cold_click": float(arr[val_cold_click_mask].mean()),
            "warm_only": float(arr[val_warm_only_mask].mean()),
        }

    # Original ACL 2019 Paper Reference Table 2 (An et al., 2019, p. 341)
    paper_ref = {
        "citation": "An et al. (ACL 2019), Neural News Recommendation with Long- and Short-term User Representations, pp. 336-345",
        "doi": "10.18653/v1/P19-1033",
        "official_code": "https://github.com/recommenders-team/recommenders (recommenders/models/newsrec/models/lstur.py; examples/00_quick_start/lstur_MIND.ipynb)",
        "paper_dataset": {
            "span_days": 28,
            "train_days": 21,
            "test_days": 7,
            "impressions": 393191,
            "users": 25000,
            "unseen_user_ratio": 0.0825,
            "np_ratio": 18.74,
        },
        "table2": {
            "GRU": {"AUC": 0.6269, "MRR": 0.3024, "nDCG@5": 0.3256, "nDCG@10": 0.4055},
            "LSTUR_con": {"AUC": 0.6347, "MRR": 0.3094, "nDCG@5": 0.3343, "nDCG@10": 0.4134},
            "LSTUR_ini": {"AUC": 0.6356, "MRR": 0.3098, "nDCG@5": 0.3345, "nDCG@10": 0.4137},
        },
        "official_notebook_minddemo": {
            "LSTUR_ini_ep5": {"AUC": 0.6462, "MRR": 0.3031, "nDCG@5": 0.3349, "nDCG@10": 0.3983},
        },
    }

    output = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "seed": SEED,
        "hyperparams": {
            "title_size": TITLE_SIZE,
            "his_size": HIS_SIZE,
            "npratio": NPRATIO,
            "dropout": 0.2,
            "cnn_filters": 300,
            "window_size": 3,
            "att_hidden_dim": 200,
            "topic_dim": 50,
            "subtopic_dim": 50,
            "d_news": 400,
        },
        "glove_stats": glove_stats,
        "split_stats": {
            "dev_train_imps": len(dev_train),
            "dev_train_users": len(u2id_full),
            "dev_val_imps": len(dev_val),
            "dev_val_seen_imps": int(val_seen_mask.sum()),
            "dev_val_unseen_imps": int(val_unseen_mask.sum()),
            "dev_val_unseen_ratio": float(val_unseen_mask.mean()),
            "dev_train_15pct_imps": len(dev_train_15),
            "dev_train_15pct_users": len(u2id_15),
            "dev_val_unseen_ratio_15pct": val_unseen_15,
        },
        "paper_ref": paper_ref,
        "models_full": all_models,
        "masking_sweep": masking_results,
        "models_lowdata_15pct": lowdata_models,
        "subgroup_ndcg10": subgroup_table,
        "paired_bootstrap_ndcg10": paired_tests,
        "total_elapsed_sec": float(time.time() - t_all),
    }

    out_path = RES_DIR / "p4_results.json"
    out_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nAll P4 experiments completed in {time.time() - t_all:.1f}s -> {out_path}")
    print("\n--- Key Paired Bootstrap Tests (nDCG@10) ---")
    for k, v in paired_tests.items():
        print(f"  {k:<32}: {v['mean']:+.4f}  95% CI [{v['ci_low']:+.4f}, {v['ci_high']:+.4f}]")


if __name__ == "__main__":
    main()
