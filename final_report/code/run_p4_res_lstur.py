"""Problem 4 Extension v2: Residual-Adapted LSTUR (Full-Impression Listwise).

Key statistical & architectural insight (bridging ACL 2019 LSTUR + Lecture 14 theta = theta_0 + delta_theta):
  1. NEVER destroy the pretrained 384-d MiniLM geometry (effective rank 123.3/384) via random compression!
     Instead, apply a ZERO-INITIALIZED Low-Rank Residual Adapter in 384-d space:
         e'_j = L2Norm(e_j + B A e_j),  rank r = 16 (only 12,288 params)
     plus a zero-initialized 384-d Content Prior bias v^T e_j (384 params).
  2. Residual Low-Rank Temporal GRU (384 -> r -> GRU(r) -> 384, output zero-init):
         h_t = L2Norm(e'_{h_t} + Delta_GRU(e'_{h_1..h_t}))
     followed by Multi-Granularity Candidate-Aware Matching over s_{c,t} = (e'_c)^T h_t:
       - long-term mean, learnable exponential recency decay (STUR),
         candidate-aware softmax attention (multi-interest), and max peak.
  3. Exact Full-Impression Listwise Softmax Loss over ALL candidates per impression (eliminating K=4
     negative sampling variance completely!), with strong AdamW weight decay on residual adapters.
  4. Optional lightweight low-rank User ID residual (rank 16, zero-init, random masking p=0.5)
     to test whether even low-rank LTUR helps under 4-day / 24.2% unseen readers.

Strictly uses ONLY dev_train (11/09-11/12) -> dev_val (11/13). Never touches dev_late, E1, or E2.
Saves: p4_work/results/p4_res_lstur.json
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

P4_DIR = Path(__file__).resolve().parent
PROJ_DIR = P4_DIR.parent
sys.path.insert(0, str(PROJ_DIR / "p1_work"))
sys.path.insert(0, str(P4_DIR))

from data_utils import (
    build_forward_stats,
    extract_impression_features,
    load_development_dataset,
    split_development_by_date,
)
from metrics import evaluate_impression_exact, reader_clustered_bootstrap_ci
from run_p4 import (
    DATA_DIR,
    N_BOOT,
    RES_DIR,
    SEED,
    build_user_vocab,
    fit_p1_m3b_on_subset,
    set_seed,
)

MAX_HIST = 80  # cover almost full reading history (median 19, p90 ~65)


class ResidualLSTUR(nn.Module):
    """Residual-Adapted LSTUR in 384-d pretrained space (Lecture 14: theta = theta_0 + delta_theta)."""

    def __init__(
        self,
        minilm_emb: np.ndarray,
        rank: int = 16,
        use_gru: bool = True,
        use_content_prior: bool = True,
        beh_dim: int = 0,
        num_users: int = 0,
        user_rank: int = 16,
        mask_prob: float = 0.5,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        d = minilm_emb.shape[1]
        self.d = d
        self.rank = rank
        self.use_gru = use_gru
        self.use_content_prior = use_content_prior
        self.beh_dim = beh_dim
        self.num_users = num_users
        self.mask_prob = mask_prob

        self.register_buffer("base_emb", torch.from_numpy(minilm_emb.astype(np.float32)))
        self.drop = nn.Dropout(dropout)

        # 1. Zero-initialized Low-Rank Residual News Adapter: e' = norm(e + B(A(e)))
        self.lora_A = nn.Linear(d, rank, bias=False)
        self.lora_B = nn.Linear(rank, d, bias=False)
        nn.init.normal_(self.lora_A.weight, std=1.0 / math.sqrt(d))
        nn.init.zeros_(self.lora_B.weight)

        # 2. Zero-initialized 384-d Content Prior (global news clickability bias)
        if use_content_prior:
            self.content_prior = nn.Linear(d, 1, bias=False)
            nn.init.zeros_(self.content_prior.weight)

        # 3. Zero-initialized Low-Rank Residual Temporal GRU (preserves 384-d pretrained space!)
        if use_gru:
            self.gru_in = nn.Linear(d, rank, bias=False)
            self.gru = nn.GRU(input_size=rank, hidden_size=rank, batch_first=True)
            self.gru_out = nn.Linear(rank, d, bias=False)
            nn.init.zeros_(self.gru_out.weight)

        # 4. Multi-granularity candidate-aware aggregation weights over s_{c,t}
        # [mean, recency_exp_decay, cand_softmax_att, max_peak, last5_mean]
        self.agg_weights = nn.Parameter(torch.tensor([2.5, 0.5, 1.0, 2.0, 0.2]))
        self.att_temp = nn.Parameter(torch.tensor(3.0))      # temperature for candidate-aware attention
        self.decay_logit = nn.Parameter(torch.tensor(2.0))   # sigmoid(2.0) ~ 0.88 per step decay

        # 5. Optional lightweight low-rank User ID residual (LTUR) with random masking
        if num_users > 0:
            self.user_emb = nn.Embedding(num_users, user_rank, padding_idx=0)
            self.user_proj = nn.Linear(user_rank, d, bias=False)
            nn.init.zeros_(self.user_emb.weight)
            nn.init.normal_(self.user_proj.weight, std=0.05)

        # 6. Forward behavior linear head
        if beh_dim > 0:
            self.beh_linear = nn.Linear(beh_dim, 1, bias=False)
            nn.init.zeros_(self.beh_linear.weight)

    def adapt_news(self, news_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (adapted_unit_vec (..., 384), raw_vec (..., 384))."""
        raw = self.base_emb[news_ids]
        delta = self.lora_B(self.drop(self.lora_A(self.drop(raw))))
        adapted = F.normalize(raw + delta, p=2, dim=-1)
        return adapted, raw

    def encode_history(self, hist_ids: torch.Tensor, hist_lens: torch.Tensor) -> torch.Tensor:
        """Return adapted sequence states h_1..h_L of shape (B, H, 384)."""
        e_hist, _ = self.adapt_news(hist_ids)  # (B, H, 384)
        if not self.use_gru:
            return e_hist
        B, H, D = e_hist.shape
        out = e_hist.clone()
        non_empty = hist_lens > 0
        if non_empty.any():
            nz_e = e_hist[non_empty]
            nz_l = hist_lens[non_empty].cpu()
            x_in = F.gelu(self.gru_in(self.drop(nz_e)))
            packed = nn.utils.rnn.pack_padded_sequence(x_in, nz_l, batch_first=True, enforce_sorted=False)
            p_out, _ = self.gru(packed)
            u_out, _ = nn.utils.rnn.pad_packed_sequence(p_out, batch_first=True, total_length=H)
            delta_h = self.gru_out(self.drop(u_out))
            out[non_empty] = F.normalize(nz_e + delta_h, p=2, dim=-1).to(out.dtype)
        return out

    def forward_batch(
        self,
        hist_ids: torch.Tensor,       # (B, H)
        hist_lens: torch.Tensor,      # (B,)
        user_ids: torch.Tensor,       # (B,)
        cand_ids: torch.Tensor,       # (B, C)
        cand_mask: torch.Tensor,      # (B, C) bool
        beh_feats: Optional[torch.Tensor] = None,  # (B, C, F)
    ) -> torch.Tensor:
        B, H = hist_ids.shape
        C = cand_ids.shape[1]
        device = hist_ids.device

        # Encode history & candidates
        h_seq = self.encode_history(hist_ids, hist_lens)       # (B, H, 384)
        e_cand, raw_cand = self.adapt_news(cand_ids)           # (B, C, 384)

        # Pairwise cosine similarities between candidates and every history state: (B, C, H)
        sim = torch.bmm(e_cand, h_seq.transpose(1, 2))
        pos = torch.arange(H, device=device).unsqueeze(0)      # (1, H)
        h_valid = pos < hist_lens.unsqueeze(1)                 # (B, H)
        h_valid_3d = h_valid.unsqueeze(1)                      # (B, 1, H)
        has_hist = (hist_lens > 0).unsqueeze(1).to(sim.dtype)  # (B, 1)

        # 1. Long-term mean
        h_denom = hist_lens.clamp(min=1).view(B, 1).to(sim.dtype)
        s_mean = (sim * h_valid_3d.to(sim.dtype)).sum(dim=-1) / h_denom

        # 2. Learnable exponential recency decay (STUR short-term recency!)
        gamma = torch.sigmoid(self.decay_logit)  # in (0, 1)
        dist_from_end = (hist_lens.unsqueeze(1) - 1 - pos).clamp(min=0).to(sim.dtype)  # (B, H)
        rec_w = (gamma ** dist_from_end) * h_valid.to(sim.dtype)  # (B, H)
        rec_w = rec_w / rec_w.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        s_rec = (sim * rec_w.unsqueeze(1)).sum(dim=-1) * has_hist

        # 3. Candidate-aware softmax attention (dynamic multi-interest!)
        temp = F.softplus(self.att_temp) + 0.5
        att_logits = (sim * temp).masked_fill(~h_valid_3d, -1e4)
        att_w = torch.softmax(att_logits, dim=-1) * h_valid_3d.to(sim.dtype)
        s_att = (att_w * sim).sum(dim=-1) * has_hist

        # 4. Explicit max peak across history
        s_max = sim.masked_fill(~h_valid_3d, -1e4).max(dim=-1).values * has_hist

        # 5. Last-5 mean
        last5_mask = h_valid & (pos >= (hist_lens.unsqueeze(1) - 5))  # (B, H)
        l5_denom = last5_mask.sum(dim=-1, keepdim=True).clamp(min=1).to(sim.dtype)
        s_last5 = (sim * last5_mask.unsqueeze(1).to(sim.dtype)).sum(dim=-1) / l5_denom * has_hist

        scores = (
            self.agg_weights[0] * s_mean
            + self.agg_weights[1] * s_rec
            + self.agg_weights[2] * s_att
            + self.agg_weights[3] * s_max
            + self.agg_weights[4] * s_last5
        )

        # Global content prior bias (384 params)
        if self.use_content_prior:
            scores = scores + self.content_prior(self.drop(raw_cand)).squeeze(-1)

        # Optional low-rank User ID residual (LTUR with random masking)
        if self.num_users > 0:
            u_l = self.user_emb(user_ids)  # (B, user_rank)
            if self.training and self.mask_prob > 0.0:
                keep = (torch.rand(B, 1, device=device) >= self.mask_prob).to(u_l.dtype)
                u_l = u_l * keep
            u_vec = self.user_proj(u_l)  # (B, 384)
            scores = scores + torch.bmm(e_cand, u_vec.unsqueeze(-1)).squeeze(-1)

        # Forward behavior linear head
        if self.beh_dim > 0 and beh_feats is not None:
            scores = scores + self.beh_linear(beh_feats).squeeze(-1)

        return scores.masked_fill(~cand_mask, -1e4)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def pack_impressions(impressions, u2id: Dict[str, int], beh_list: Optional[List[np.ndarray]] = None):
    """Pre-pack impressions for blazing-fast full-impression mini-batching."""
    data = []
    for i, imp in enumerate(impressions):
        h = imp.history[-MAX_HIST:] if len(imp.history) > 0 else np.empty(0, dtype=np.int64)
        data.append(
            (
                h.astype(np.int64),
                len(h),
                u2id.get(imp.user_id, 0),
                imp.cand_news.astype(np.int64),
                imp.cand_clicks.astype(np.float32),
                beh_list[i] if beh_list is not None else None,
            )
        )
    return data


def make_batch_tensors(batch, device: torch.device):
    B = len(batch)
    max_h = max(1, max(x[1] for x in batch))
    max_c = max(len(x[3]) for x in batch)
    has_beh = batch[0][5] is not None
    fdim = batch[0][5].shape[1] if has_beh else 0

    hist_ids = np.zeros((B, max_h), dtype=np.int64)
    hist_lens = np.zeros(B, dtype=np.int64)
    user_ids = np.zeros(B, dtype=np.int64)
    cand_ids = np.zeros((B, max_c), dtype=np.int64)
    cand_mask = np.zeros((B, max_c), dtype=bool)
    labels = np.zeros((B, max_c), dtype=np.float32)
    beh = np.zeros((B, max_c, fdim), dtype=np.float32) if has_beh else None

    for i, (h, hl, uid, cn, y, bf) in enumerate(batch):
        if hl > 0:
            hist_ids[i, :hl] = h
        hist_lens[i] = hl
        user_ids[i] = uid
        m = len(cn)
        cand_ids[i, :m] = cn
        cand_mask[i, :m] = True
        labels[i, :m] = y
        if has_beh:
            beh[i, :m] = bf

    return (
        torch.from_numpy(hist_ids).to(device),
        torch.from_numpy(hist_lens).to(device),
        torch.from_numpy(user_ids).to(device),
        torch.from_numpy(cand_ids).to(device),
        torch.from_numpy(cand_mask).to(device),
        torch.from_numpy(labels).to(device),
        torch.from_numpy(beh).to(device) if has_beh else None,
    )


def listwise_multi_pos_loss(logits: torch.Tensor, labels: torch.Tensor, cand_mask: torch.Tensor) -> torch.Tensor:
    """Exact full-impression ListNet / multi-positive softmax cross-entropy over ALL candidates."""
    log_probs = F.log_softmax(logits, dim=-1)
    pos_counts = labels.sum(dim=-1).clamp(min=1.0)
    # Normalized target distribution over clicked items in the impression
    loss_per_imp = -(labels * log_probs).sum(dim=-1) / pos_counts
    return loss_per_imp.mean()


@torch.no_grad()
def eval_res_lstur(model: ResidualLSTUR, val_packed, device: torch.device, batch_size: int = 128):
    model.eval()
    N = len(val_packed)
    aucs = np.empty(N, dtype=np.float64)
    mrrs = np.empty(N, dtype=np.float64)
    n5s = np.empty(N, dtype=np.float64)
    n10s = np.empty(N, dtype=np.float64)
    for s in range(0, N, batch_size):
        batch = val_packed[s : s + batch_size]
        h_id, h_l, u_id, c_id, c_m, y_t, b_t = make_batch_tensors(batch, device)
        sc = model.forward_batch(h_id, h_l, u_id, c_id, c_m, b_t).cpu().numpy()
        for j, item in enumerate(batch):
            m = len(item[3])
            aucs[s + j], mrrs[s + j], n5s[s + j], n10s[s + j] = evaluate_impression_exact(
                sc[j, :m], item[4].astype(np.int8)
            )
    return aucs, mrrs, n5s, n10s


def train_res_lstur(
    name: str,
    model: ResidualLSTUR,
    tr_packed,
    va_packed,
    device: torch.device,
    epochs: int = 12,
    batch_size: int = 64,
    lr_adapter: float = 1e-3,
    lr_head: float = 5e-3,
    wd_adapter: float = 5e-2,
    wd_head: float = 1e-3,
    seed: int = 20261226,
) -> Tuple[dict, np.ndarray, np.ndarray]:
    t0 = time.time()
    set_seed(seed)
    model = model.to(device)

    head_params, adapter_params = [], []
    for pname, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if pname in ("agg_weights", "att_temp", "decay_logit") or "beh_linear" in pname:
            head_params.append(p)
        else:
            adapter_params.append(p)

    optimizer = torch.optim.AdamW(
        [
            {"params": adapter_params, "lr": lr_adapter, "weight_decay": wd_adapter},
            {"params": head_params, "lr": lr_head, "weight_decay": wd_head},
        ]
    )
    n_tr = len(tr_packed)
    steps_per_ep = math.ceil(n_tr / batch_size)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs * steps_per_ep, 1), eta_min=1e-5
    )
    rng = np.random.default_rng(seed)

    best_n10 = -1.0
    best_ep = 0
    best_res = {}
    best_n10_a = None
    best_auc_a = None
    history = []

    for ep in range(1, epochs + 1):
        model.train()
        order = rng.permutation(n_tr)
        loss_sum = 0.0
        n_steps = 0
        for s in range(0, n_tr, batch_size):
            batch = [tr_packed[i] for i in order[s : s + batch_size]]
            h_id, h_l, u_id, c_id, c_m, y_t, b_t = make_batch_tensors(batch, device)
            logits = model.forward_batch(h_id, h_l, u_id, c_id, c_m, b_t)
            loss = listwise_multi_pos_loss(logits, y_t, c_m)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            optimizer.step()
            scheduler.step()
            loss_sum += float(loss.item())
            n_steps += 1

        aucs, mrrs, n5s, n10s = eval_res_lstur(model, va_packed, device)
        m_auc, m_mrr, m_n5, m_n10 = float(aucs.mean()), float(mrrs.mean()), float(n5s.mean()), float(n10s.mean())
        history.append({"epoch": ep, "loss": loss_sum / max(n_steps, 1), "AUC": m_auc, "MRR": m_mrr, "nDCG@5": m_n5, "nDCG@10": m_n10})
        if m_n10 > best_n10:
            best_n10 = m_n10
            best_ep = ep
            best_res = {"AUC": m_auc, "MRR": m_mrr, "nDCG@5": m_n5, "nDCG@10": m_n10}
            best_n10_a = n10s.copy()
            best_auc_a = aucs.copy()

    elapsed = time.time() - t0
    n_params = model.count_parameters()
    print(
        f"  [{name:<28}] params={n_params:>7,} | ep={best_ep:>2}/{epochs} | "
        f"AUC={best_res['AUC']:.4f} MRR={best_res['MRR']:.4f} "
        f"nDCG@5={best_res['nDCG@5']:.4f} nDCG@10={best_res['nDCG@10']:.4f} ({elapsed:.1f}s)"
    )
    return (
        {"params": n_params, "best_epoch": best_ep, "best_val": best_res, "history": history, "elapsed_sec": elapsed},
        best_n10_a,
        best_auc_a,
    )


def norm_beh(X_tr, X_va):
    cat = np.vstack([x[:, :9] for x in X_tr])
    mu, sd = cat.mean(axis=0), cat.std(axis=0)
    sd[sd < 1e-8] = 1.0
    return [((x[:, :9] - mu) / sd).astype(np.float32) for x in X_tr], [((x[:, :9] - mu) / sd).astype(np.float32) for x in X_va]


def main() -> None:
    t_all = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Problem 4 Residual-LSTUR (Full-Impression Listwise) | device={device} ===")

    ds = load_development_dataset(DATA_DIR)
    dev_train, dev_val, _ = split_development_by_date(ds.impressions)
    val_user_ids = [imp.user_id for imp in dev_val]
    u2id = build_user_vocab(dev_train)
    num_users = len(u2id) + 1

    snaps = build_forward_stats(dev_train, ds, eval_dates=(20191113,))
    X_tr = [extract_impression_features(imp, ds, snaps[imp.date_key]) for imp in dev_train]
    X_va = [extract_impression_features(imp, ds, snaps[imp.date_key]) for imp in dev_val]
    tr_beh, va_beh = norm_beh(X_tr, X_va)

    tr_p_nobeh = pack_impressions(dev_train, u2id, None)
    va_p_nobeh = pack_impressions(dev_val, u2id, None)
    tr_p_beh = pack_impressions(dev_train, u2id, tr_beh)
    va_p_beh = pack_impressions(dev_val, u2id, va_beh)

    p1_info, p1_n10, p1_auc = fit_p1_m3b_on_subset(ds, dev_train, dev_val, seed=SEED)
    print(
        f"  [{'P1_M3b (14 params, ref)':<28}] params=     14 | C={p1_info['best_C']} | "
        f"AUC={p1_info['best_val']['AUC']:.4f} MRR={p1_info['best_val']['MRR']:.4f} "
        f"nDCG@5={p1_info['best_val']['nDCG@5']:.4f} nDCG@10={p1_info['best_val']['nDCG@10']:.4f}"
    )

    results = {"P1_M3b_full": p1_info}
    n10_map = {"P1_M3b_full": p1_n10}
    auc_map = {"P1_M3b_full": p1_auc}

    print("\n[100% dev_train -> dev_val | Full-Impression Listwise]")
    # 1. Pure Content Residual STUR (NO behavior features at all!)
    m1 = ResidualLSTUR(ds.embeddings, rank=16, use_gru=True, use_content_prior=True, beh_dim=0, num_users=0)
    results["ResSTUR_PureContent"], n10_map["ResSTUR_PureContent"], auc_map["ResSTUR_PureContent"] = train_res_lstur(
        "ResSTUR_PureContent", m1, tr_p_nobeh, va_p_nobeh, device, epochs=10, batch_size=64, lr_adapter=1e-3, wd_adapter=5e-2
    )

    # 2. Residual STUR + 9 Forward Behavior (NO User ID)
    m2 = ResidualLSTUR(ds.embeddings, rank=16, use_gru=True, use_content_prior=True, beh_dim=9, num_users=0)
    results["ResSTUR_Beh9"], n10_map["ResSTUR_Beh9"], auc_map["ResSTUR_Beh9"] = train_res_lstur(
        "ResSTUR_Beh9", m2, tr_p_beh, va_p_beh, device, epochs=10, batch_size=64, lr_adapter=1e-3, wd_adapter=5e-2
    )

    # 3. Residual LSTUR + 9 Forward Behavior + Lightweight Low-Rank User ID (rank 16, p=0.5)
    m3 = ResidualLSTUR(ds.embeddings, rank=16, use_gru=True, use_content_prior=True, beh_dim=9, num_users=num_users, user_rank=16, mask_prob=0.5)
    results["ResLSTUR_UserID_Beh9"], n10_map["ResLSTUR_UserID_Beh9"], auc_map["ResLSTUR_UserID_Beh9"] = train_res_lstur(
        "ResLSTUR_UserID_Beh9", m3, tr_p_beh, va_p_beh, device, epochs=10, batch_size=64, lr_adapter=1e-3, wd_adapter=5e-2
    )

    # 15% low-data stress test (exact same SEED+315 subset!)
    print("\n[15% dev_train (2,898 imps) -> dev_val | Low-Data Stress Test]")
    rng_sub = np.random.default_rng(SEED + 315)
    sub15_idx = np.sort(rng_sub.choice(len(dev_train), size=int(round(0.15 * len(dev_train))), replace=False))
    dev_train_15 = [dev_train[i] for i in sub15_idx]
    u2id_15 = build_user_vocab(dev_train_15)

    snaps_15 = build_forward_stats(dev_train_15, ds, eval_dates=(20191113,))
    X_tr15 = [extract_impression_features(imp, ds, snaps_15[imp.date_key]) for imp in dev_train_15]
    X_va15 = [extract_impression_features(imp, ds, snaps_15[imp.date_key]) for imp in dev_val]
    tr15_beh, va15_beh = norm_beh(X_tr15, X_va15)
    tr15_p_nobeh = pack_impressions(dev_train_15, u2id_15, None)
    va15_p_nobeh = pack_impressions(dev_val, u2id_15, None)
    tr15_p_beh = pack_impressions(dev_train_15, u2id_15, tr15_beh)
    va15_p_beh = pack_impressions(dev_val, u2id_15, va15_beh)

    p1_15_info, p1_15_n10, p1_15_auc = fit_p1_m3b_on_subset(ds, dev_train_15, dev_val, seed=SEED)
    print(
        f"  [{'P1_M3b_15pct (ref)':<28}] params=     14 | C={p1_15_info['best_C']} | "
        f"AUC={p1_15_info['best_val']['AUC']:.4f} nDCG@10={p1_15_info['best_val']['nDCG@10']:.4f}"
    )
    results["P1_M3b_15pct"] = p1_15_info
    n10_map["P1_M3b_15pct"] = p1_15_n10
    auc_map["P1_M3b_15pct"] = p1_15_auc

    m1_15 = ResidualLSTUR(ds.embeddings, rank=8, use_gru=True, use_content_prior=True, beh_dim=0, num_users=0, dropout=0.3)
    results["ResSTUR_PureContent_15pct"], n10_map["ResSTUR_PureContent_15pct"], auc_map["ResSTUR_PureContent_15pct"] = train_res_lstur(
        "ResSTUR_PureContent_15pct", m1_15, tr15_p_nobeh, va15_p_nobeh, device, epochs=10, batch_size=32, lr_adapter=8e-4, wd_adapter=1e-1
    )

    m2_15 = ResidualLSTUR(ds.embeddings, rank=8, use_gru=True, use_content_prior=True, beh_dim=9, num_users=0, dropout=0.3)
    results["ResSTUR_Beh9_15pct"], n10_map["ResSTUR_Beh9_15pct"], auc_map["ResSTUR_Beh9_15pct"] = train_res_lstur(
        "ResSTUR_Beh9_15pct", m2_15, tr15_p_beh, va15_p_beh, device, epochs=10, batch_size=32, lr_adapter=8e-4, wd_adapter=1e-1
    )

    print("\n=== Paired Reader-Clustered Bootstrap 95% CIs ===")
    paired = {}
    for a, b in [
        ("ResSTUR_PureContent", "P1_M3b_full"),
        ("ResSTUR_Beh9", "P1_M3b_full"),
        ("ResLSTUR_UserID_Beh9", "ResSTUR_Beh9"),
        ("ResSTUR_Beh9_15pct", "P1_M3b_15pct"),
    ]:
        ci_n10 = reader_clustered_bootstrap_ci(n10_map[a] - n10_map[b], val_user_ids, n_boot=N_BOOT, seed=SEED)
        ci_auc = reader_clustered_bootstrap_ci(auc_map[a] - auc_map[b], val_user_ids, n_boot=N_BOOT, seed=SEED)
        paired[f"{a}_minus_{b}"] = {"nDCG10": ci_n10, "AUC": ci_auc}
        print(
            f"  {a} - {b}: "
            f"dAUC={ci_auc['mean']:+.4f} [{ci_auc['ci_low']:+.4f}, {ci_auc['ci_high']:+.4f}] | "
            f"dnDCG@10={ci_n10['mean']:+.4f} [{ci_n10['ci_low']:+.4f}, {ci_n10['ci_high']:+.4f}]"
        )

    out_path = RES_DIR / "p4_res_lstur.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump({"models": results, "paired_tests": paired, "elapsed_total_sec": time.time() - t_all}, f, indent=2, ensure_ascii=False)
    print(f"\nSaved: {out_path} (total {time.time() - t_all:.1f}s)")


if __name__ == "__main__":
    main()
