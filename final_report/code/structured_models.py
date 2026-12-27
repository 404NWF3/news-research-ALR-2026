"""Shared structured high-dimensional ranking models for Problem 2 & Problem 3.

Implements the complete complexity spectrum strictly on top of Problem 1's
forward behavior (9) + frozen 384-d MiniLM semantic anchor (5):
  - L0         : Frozen baseline (14 params, full-impression Listwise Softmax)
  - PCA-k      : Alternative explanation 1 (unsupervised PCA truncation k in {16,32,64,128})
  - L1         : Alternative explanation 2 (384-d global content prior v^T e_j + L2)
  - L2         : Spectral diagonal reweighting Delta_W = V diag(delta) V^T + L1 + L2
  - L3_bilin(r): Residual low-rank bilinear Delta_W = U V_lr^T (rank <= r) + L1 + Frobenius
  - L3_res(r)  : Zero-init residual low-rank adapter e' = norm(e + B A e) (rank <= r)
                 scoring multi-granularity (mean + max + cand-att) + L1 + Frobenius

Strictly leakage-free:
  - Supports arbitrary training subset (100%, 35%, 15%) and history truncation (Full vs Last5).
  - PCA / spectral eigenbasis V is ALWAYS fit strictly on the current training impressions' news.
  - Forward behavior snapshots are ALWAYS built strictly on the current training impressions.
  - Never accesses E1 or E2.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

WORK_DIR = Path(__file__).resolve().parent
PROJ_DIR = WORK_DIR.parent
sys.path.insert(0, str(PROJ_DIR / "p1_work"))

from data_utils import (
    ALL_FEATURE_COLS,
    DevDataset,
    Impression,
    PRIOR_CTR,
    SMOOTH_CAT,
    SMOOTH_NEWS,
    build_forward_stats,
    extract_impression_features,
)
from metrics import evaluate_impression_exact

MAX_HIST_TENSOR = 100  # covers >96% of histories completely; exact mean/max in anchor uses 100%


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def truncate_impressions_history(impressions: List[Impression], max_len: Optional[int]) -> List[Impression]:
    """Return shallow copies of impressions with history truncated to last `max_len` clicks."""
    if max_len is None:
        return impressions
    out: List[Impression] = []
    for imp in impressions:
        h = imp.history[-max_len:] if len(imp.history) > max_len else imp.history
        out.append(
            Impression(
                imp_id=imp.imp_id,
                user_id=imp.user_id,
                date_key=imp.date_key,
                history=h,
                cand_news=imp.cand_news,
                cand_clicks=imp.cand_clicks,
            )
        )
    return out


def fit_train_eigenbasis(train_imps: List[Impression], embeddings: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute sample covariance eigenbasis strictly on news appearing in `train_imps`.

    Returns:
        mean_vec: (384,) float32
        evals   : (384,) float32 descending
        evecs   : (384, 384) float32 columns = principal axes v_1..v_384
    """
    used = sorted(
        {int(n) for imp in train_imps for n in imp.history}
        | {int(n) for imp in train_imps for n in imp.cand_news}
    )
    E = embeddings[used].astype(np.float64)
    mu = E.mean(axis=0)
    Ec = E - mu
    cov = (Ec.T @ Ec) / len(E)
    evals, evecs = np.linalg.eigh(cov)
    order = np.argsort(-evals)
    evals = np.maximum(evals[order], 0.0).astype(np.float32)
    evecs = evecs[:, order].astype(np.float32)
    return mu.astype(np.float32), evals, evecs


def build_pca_embeddings(
    embeddings: np.ndarray,
    mean_vec: np.ndarray,
    evecs: np.ndarray,
    k: int,
) -> np.ndarray:
    """Project all news onto top-k training principal axes and L2-normalize."""
    Vk = evecs[:, :k]  # (384, k)
    Z = (embeddings - mean_vec) @ Vk  # (N, k)
    norms = np.linalg.norm(Z, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-8)
    return (Z / norms).astype(np.float32)


def extract_features_with_custom_emb(
    impressions: List[Impression],
    ds: DevDataset,
    snapshots: dict,
    custom_emb: Optional[np.ndarray] = None,
    smooth_news: float = SMOOTH_NEWS,
) -> List[np.ndarray]:
    """Extract (m, 14) [9 behavior + 5 semantic] features, optionally using custom_emb (e.g. PCA-k)
    or custom Bayesian smoothing pseudo-count `smooth_news` (for Problem 3 adjustment)."""
    from scipy.special import logit

    emb = ds.embeddings if custom_emb is None else custom_emb
    out: List[np.ndarray] = []
    for imp in impressions:
        if custom_emb is None and smooth_news == SMOOTH_NEWS:
            out.append(extract_impression_features(imp, ds, snapshots[imp.date_key])[:, :14])
            continue
        ne, nc, ce, cc, se, sc = snapshots[imp.date_key]
        c_news = imp.cand_news
        m = len(c_news)
        feats = np.zeros((m, 14), dtype=np.float32)

        c_ne = ne[c_news].astype(np.float64)
        c_nc = nc[c_news].astype(np.float64)
        pop_ctr = np.clip((c_nc + smooth_news * PRIOR_CTR) / (c_ne + smooth_news), 1e-6, 1 - 1e-6)
        feats[:, 0] = logit(pop_ctr)
        feats[:, 1] = np.log1p(c_ne)

        c_cats = ds.cat_arr[c_news]
        c_subs = ds.sub_arr[c_news]
        cat_ctr = np.clip((cc[c_cats] + SMOOTH_CAT * PRIOR_CTR) / (ce[c_cats] + SMOOTH_CAT), 1e-6, 1 - 1e-6)
        sub_ctr = np.clip((sc[c_subs] + SMOOTH_CAT * PRIOR_CTR) / (se[c_subs] + SMOOTH_CAT), 1e-6, 1 - 1e-6)
        feats[:, 2] = logit(cat_ctr)
        feats[:, 3] = logit(sub_ctr)

        hist = imp.history
        hlen = len(hist)
        if hlen > 0:
            h_cats = ds.cat_arr[hist]
            h_subs = ds.sub_arr[hist]
            feats[:, 4] = (c_cats[:, None] == h_cats[None, :]).mean(axis=1)
            feats[:, 5] = (c_subs[:, None] == h_subs[None, :]).mean(axis=1)
            feats[:, 6] = (c_cats == h_cats[-1]).astype(np.float32)
            feats[:, 7] = (c_subs == h_subs[-1]).astype(np.float32)
            feats[:, 8] = np.isin(c_news, hist).astype(np.float32)

            c_emb = emb[c_news]
            h_emb = emb[hist]
            sim_mat = c_emb @ h_emb.T
            sim_last5 = sim_mat[:, max(0, hlen - 5) :]
            feats[:, 9] = sim_mat.mean(axis=1)
            feats[:, 10] = sim_last5.mean(axis=1)
            feats[:, 11] = sim_mat[:, -1]
            feats[:, 12] = sim_last5.max(axis=1)
            feats[:, 13] = sim_mat.max(axis=1)
        out.append(feats)
    return out


def standardize_feature_lists(
    X_tr: List[np.ndarray],
    other_lists: List[List[np.ndarray]],
) -> Tuple[List[np.ndarray], List[List[np.ndarray]], np.ndarray, np.ndarray]:
    """Standardize (m, F) feature arrays using training mean and std only."""
    cat = np.vstack(X_tr)
    mu = cat.mean(axis=0)
    sd = cat.std(axis=0)
    sd[sd < 1e-8] = 1.0
    tr_n = [((x - mu) / sd).astype(np.float32) for x in X_tr]
    others_n = [[((x - mu) / sd).astype(np.float32) for x in lst] for lst in other_lists]
    return tr_n, others_n, mu.astype(np.float32), sd.astype(np.float32)


def pack_structured_data(
    impressions: List[Impression],
    feat_list: List[np.ndarray],
    embeddings: np.ndarray,
) -> List[tuple]:
    """Pack impressions with precomputed exact history mean vector + history IDs for fast GPU batching."""
    packed = []
    d = embeddings.shape[1]
    zero_vec = np.zeros(d, dtype=np.float32)
    for imp, feats in zip(impressions, feat_list):
        h = imp.history
        if len(h) > 0:
            h_mean = embeddings[h].mean(axis=0).astype(np.float32)
            h_ids = h[-MAX_HIST_TENSOR:].astype(np.int64)
        else:
            h_mean = zero_vec
            h_ids = np.empty(0, dtype=np.int64)
        packed.append(
            (
                h_ids,
                len(h_ids),
                h_mean,
                len(h) > 0,
                imp.cand_news.astype(np.int64),
                imp.cand_clicks.astype(np.float32),
                feats,
            )
        )
    return packed


def make_structured_batch(batch: List[tuple], device: torch.device, need_hist_ids: bool = False):
    B = len(batch)
    max_c = max(len(x[4]) for x in batch)
    fdim = batch[0][6].shape[1]

    cand_ids = np.zeros((B, max_c), dtype=np.int64)
    cand_mask = np.zeros((B, max_c), dtype=bool)
    labels = np.zeros((B, max_c), dtype=np.float32)
    feats = np.zeros((B, max_c, fdim), dtype=np.float32)
    h_means = np.stack([x[2] for x in batch], axis=0)  # (B, 384)
    has_hist = np.array([x[3] for x in batch], dtype=np.float32)

    for i, item in enumerate(batch):
        m = len(item[4])
        cand_ids[i, :m] = item[4]
        cand_mask[i, :m] = True
        labels[i, :m] = item[5]
        feats[i, :m] = item[6]

    hist_ids_t = None
    hist_lens_t = None
    if need_hist_ids:
        max_h = max(1, max(x[1] for x in batch))
        hist_ids = np.zeros((B, max_h), dtype=np.int64)
        hist_lens = np.zeros(B, dtype=np.int64)
        for i, item in enumerate(batch):
            hl = item[1]
            if hl > 0:
                hist_ids[i, :hl] = item[0]
            hist_lens[i] = hl
        hist_ids_t = torch.from_numpy(hist_ids).to(device)
        hist_lens_t = torch.from_numpy(hist_lens).to(device)

    return (
        torch.from_numpy(cand_ids).to(device),
        torch.from_numpy(cand_mask).to(device),
        torch.from_numpy(labels).to(device),
        torch.from_numpy(feats).to(device),
        torch.from_numpy(h_means).to(device),
        torch.from_numpy(has_hist).to(device),
        hist_ids_t,
        hist_lens_t,
    )


class StructuredRanker(nn.Module):
    """Unified structured ranking family: L0, L1, L2 (spectral diagonal), L3_bilin(r), L3_res(r)."""

    def __init__(
        self,
        embeddings: np.ndarray,
        evecs: np.ndarray,
        mode: str = "L0",
        base_feat_dim: int = 14,
        rank: int = 16,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        assert mode in ("L0", "L1", "L2", "L3_bilin", "L3_res")
        self.mode = mode
        self.rank = rank
        d = embeddings.shape[1]
        self.d = d

        self.register_buffer("emb", torch.from_numpy(embeddings.astype(np.float32)))
        # Pre-rotated coordinates in dev_train principal-axis basis V for L2!
        if mode == "L2":
            self.register_buffer("evecs", torch.from_numpy(evecs.astype(np.float32)))

        self.base_linear = nn.Linear(base_feat_dim, 1, bias=False)
        nn.init.zeros_(self.base_linear.weight)

        self.drop = nn.Dropout(dropout)

        if mode in ("L1", "L2", "L3_bilin", "L3_res"):
            self.content_prior = nn.Linear(d, 1, bias=False)
            nn.init.zeros_(self.content_prior.weight)
        else:
            self.content_prior = None

        if mode == "L2":
            # Spectral diagonal delta_k along the 384 orthogonal principal axes v_1..v_384
            self.delta_diag = nn.Parameter(torch.zeros(d))
        elif mode == "L3_bilin":
            # Residual low-rank bilinear Delta_W = U V_lr^T (rank <= r), zero-initialized!
            self.U = nn.Parameter(torch.randn(d, rank) * (0.05 / math.sqrt(d)))
            self.V_lr = nn.Parameter(torch.zeros(d, rank))
        elif mode == "L3_res":
            # Zero-initialized symmetric low-rank residual adapter e' = norm(e + B A e)
            # applied to multi-granularity history matching (mean + cand-att + max)
            self.lora_A = nn.Linear(d, rank, bias=False)
            self.lora_B = nn.Linear(rank, d, bias=False)
            nn.init.normal_(self.lora_A.weight, std=1.0 / math.sqrt(d))
            nn.init.zeros_(self.lora_B.weight)
            self.res_agg = nn.Parameter(torch.tensor([1.0, 0.5, 1.0]))  # [mean, att, max] delta
            self.att_temp = nn.Parameter(torch.tensor(3.0))

    def adapt_vecs(self, ids: torch.Tensor) -> torch.Tensor:
        raw = self.emb[ids]
        delta = self.lora_B(self.drop(self.lora_A(self.drop(raw))))
        return F.normalize(raw + delta, p=2, dim=-1)

    def forward(
        self,
        cand_ids: torch.Tensor,      # (B, C)
        cand_mask: torch.Tensor,     # (B, C)
        feats: torch.Tensor,         # (B, C, F)
        h_means: torch.Tensor,       # (B, 384)
        has_hist: torch.Tensor,      # (B,)
        hist_ids: Optional[torch.Tensor] = None,   # (B, H)
        hist_lens: Optional[torch.Tensor] = None,  # (B,)
    ) -> torch.Tensor:
        scores = self.base_linear(feats).squeeze(-1)  # (B, C)

        if self.mode == "L0":
            return scores.masked_fill(~cand_mask, -1e4)

        e_c = self.emb[cand_ids]  # (B, C, 384)
        scores = scores + self.content_prior(self.drop(e_c)).squeeze(-1)

        if self.mode == "L2":
            # Rotate into training covariance principal axes: z = V^T e
            z_h = h_means @ self.evecs  # (B, 384)
            z_c = e_c @ self.evecs      # (B, C, 384)
            z_h_w = (z_h * self.delta_diag.unsqueeze(0)) * has_hist.unsqueeze(1)  # (B, 384)
            delta_s = torch.bmm(z_c, z_h_w.unsqueeze(-1)).squeeze(-1)
            scores = scores + delta_s

        elif self.mode == "L3_bilin":
            # h_bar^T U V_lr^T e_c = (h_bar^T U) (e_c V_lr)^T
            uh = (self.drop(h_means) @ self.U) * has_hist.unsqueeze(1)  # (B, r)
            vc = self.drop(e_c) @ self.V_lr  # (B, C, r)
            delta_s = torch.bmm(vc, uh.unsqueeze(-1)).squeeze(-1)
            scores = scores + delta_s

        elif self.mode == "L3_res":
            # Compute delta relative to frozen cosine similarities in adapted 384-d space!
            assert hist_ids is not None and hist_lens is not None
            B, H = hist_ids.shape
            device = hist_ids.device
            ec_ad = self.adapt_vecs(cand_ids)  # (B, C, 384)
            eh_ad = self.adapt_vecs(hist_ids)  # (B, H, 384)

            sim_ad = torch.bmm(ec_ad, eh_ad.transpose(1, 2))  # (B, C, H)
            sim_0 = torch.bmm(e_c, self.emb[hist_ids].transpose(1, 2))  # frozen baseline

            pos = torch.arange(H, device=device).unsqueeze(0)
            h_valid = pos < hist_lens.unsqueeze(1)  # (B, H)
            h_valid_3d = h_valid.unsqueeze(1)
            hh = has_hist.unsqueeze(1)
            denom = hist_lens.clamp(min=1).view(B, 1).to(sim_ad.dtype)

            # Delta mean
            m_ad = (sim_ad * h_valid_3d.to(sim_ad.dtype)).sum(dim=-1) / denom
            m_0 = (sim_0 * h_valid_3d.to(sim_0.dtype)).sum(dim=-1) / denom
            d_mean = (m_ad - m_0) * hh

            # Candidate-aware softmax attention in adapted space (minus frozen mean baseline)
            temp = F.softplus(self.att_temp) + 0.5
            att_w = torch.softmax((sim_ad * temp).masked_fill(~h_valid_3d, -1e4), dim=-1) * h_valid_3d.to(sim_ad.dtype)
            s_att = (att_w * sim_ad).sum(dim=-1) * hh

            # Delta max peak
            mx_ad = sim_ad.masked_fill(~h_valid_3d, -1e4).max(dim=-1).values
            mx_0 = sim_0.masked_fill(~h_valid_3d, -1e4).max(dim=-1).values
            d_max = (mx_ad - mx_0) * hh

            scores = scores + self.res_agg[0] * d_mean + self.res_agg[1] * s_att + self.res_agg[2] * d_max

        return scores.masked_fill(~cand_mask, -1e4)

    def penalty_term(self, lam_prior: float, lam_int: float, lam_base: float = 1e-4) -> torch.Tensor:
        """Explicit, quantifiable structural regularization penalty."""
        reg = 0.5 * lam_base * (self.base_linear.weight ** 2).sum()
        if self.content_prior is not None:
            reg = reg + 0.5 * lam_prior * (self.content_prior.weight ** 2).sum()
        if self.mode == "L2":
            reg = reg + 0.5 * lam_int * (self.delta_diag ** 2).sum()
        elif self.mode == "L3_bilin":
            # Variational nuclear-norm surrogate: 0.5 * lam * (||U||_F^2 + ||V||_F^2)
            reg = reg + 0.5 * lam_int * ((self.U ** 2).sum() + (self.V_lr ** 2).sum())
        elif self.mode == "L3_res":
            reg = reg + 0.5 * lam_int * ((self.lora_A.weight ** 2).sum() + (self.lora_B.weight ** 2).sum())
        return reg

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def listwise_ce_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Exact full-impression multi-positive Listwise Softmax cross-entropy."""
    log_probs = F.log_softmax(logits, dim=-1)
    pos_counts = labels.sum(dim=-1).clamp(min=1.0)
    return (-(labels * log_probs).sum(dim=-1) / pos_counts).mean()


@torch.no_grad()
def evaluate_structured(
    model: StructuredRanker,
    packed_data: List[tuple],
    device: torch.device,
    batch_size: int = 128,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    model.eval()
    need_h = model.mode == "L3_res"
    N = len(packed_data)
    aucs = np.empty(N, dtype=np.float64)
    mrrs = np.empty(N, dtype=np.float64)
    n5s = np.empty(N, dtype=np.float64)
    n10s = np.empty(N, dtype=np.float64)
    loss_sum = 0.0

    for s in range(0, N, batch_size):
        batch = packed_data[s : s + batch_size]
        c_id, c_m, y_t, f_t, h_m, hh, h_id, h_l = make_structured_batch(batch, device, need_hist_ids=need_h)
        logits = model(c_id, c_m, f_t, h_m, hh, h_id, h_l)
        loss_sum += float(listwise_ce_loss(logits, y_t).item()) * len(batch)
        sc = logits.cpu().numpy()
        for j, item in enumerate(batch):
            m = len(item[4])
            aucs[s + j], mrrs[s + j], n5s[s + j], n10s[s + j] = evaluate_impression_exact(
                sc[j, :m], item[5].astype(np.int8)
            )
    return aucs, mrrs, n5s, n10s, loss_sum / max(N, 1)


def fit_structured_model(
    embeddings: np.ndarray,
    evecs: np.ndarray,
    tr_packed: List[tuple],
    va_packed: List[tuple],
    mode: str,
    device: torch.device,
    rank: int = 16,
    lam_prior: float = 1e-3,
    lam_int: float = 1e-3,
    lam_base: float = 1e-4,
    epochs: int = 15,
    batch_size: int = 128,
    lr: float = 8e-3,
    dropout: float = 0.15,
    patience: int = 4,
    seed: int = 20261226,
) -> Tuple[StructuredRanker, dict, np.ndarray, np.ndarray]:
    """Train a StructuredRanker with early stopping on dev_val nDCG@10 and return best state."""
    set_seed(seed)
    base_feat_dim = tr_packed[0][6].shape[1]
    model = StructuredRanker(
        embeddings=embeddings,
        evecs=evecs,
        mode=mode,
        base_feat_dim=base_feat_dim,
        rank=rank,
        dropout=dropout,
    ).to(device)
    need_h = mode == "L3_res"

    # Separate learning rate for low-rank/residual adapters vs linear head
    base_p, high_p = [], []
    for pname, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if pname.startswith("base_linear") or pname in ("res_agg", "att_temp"):
            base_p.append(p)
        else:
            high_p.append(p)

    lr_high = lr if mode in ("L0", "L1", "L2") else lr * 0.4
    optimizer = torch.optim.Adam(
        [
            {"params": base_p, "lr": lr},
            {"params": high_p, "lr": lr_high},
        ]
    )
    n_tr = len(tr_packed)
    steps_per_ep = math.ceil(n_tr / batch_size)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs * steps_per_ep, 1), eta_min=lr * 0.05
    )
    rng = np.random.default_rng(seed)

    best_n10 = -1.0
    best_ep = 0
    best_state = None
    best_metrics = {}
    best_n10_a = None
    best_auc_a = None
    no_improve = 0
    tr_loss_at_best = 0.0

    for ep in range(1, epochs + 1):
        model.train()
        order = rng.permutation(n_tr)
        loss_sum = 0.0
        n_steps = 0
        for s in range(0, n_tr, batch_size):
            batch = [tr_packed[i] for i in order[s : s + batch_size]]
            c_id, c_m, y_t, f_t, h_m, hh, h_id, h_l = make_structured_batch(batch, device, need_hist_ids=need_h)
            logits = model(c_id, c_m, f_t, h_m, hh, h_id, h_l)
            ce = listwise_ce_loss(logits, y_t)
            loss = ce + model.penalty_term(lam_prior=lam_prior, lam_int=lam_int, lam_base=lam_base)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            scheduler.step()
            loss_sum += float(ce.item())
            n_steps += 1

        aucs, mrrs, n5s, n10s, va_loss = evaluate_structured(model, va_packed, device)
        m_n10 = float(n10s.mean())
        if m_n10 > best_n10 + 1e-6:
            best_n10 = m_n10
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_metrics = {
                "AUC": float(aucs.mean()),
                "MRR": float(mrrs.mean()),
                "nDCG@5": float(n5s.mean()),
                "nDCG@10": m_n10,
                "val_loss": va_loss,
                "train_loss": loss_sum / max(n_steps, 1),
            }
            best_n10_a = n10s.copy()
            best_auc_a = aucs.copy()
            tr_loss_at_best = best_metrics["train_loss"]
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    # Also compute exact train nDCG@10 on a fixed 2,000-impression training subsample to measure train-val gap cleanly
    sub_n = min(2000, len(tr_packed))
    sub_idx = np.linspace(0, len(tr_packed) - 1, sub_n, dtype=int)
    tr_sub_pack = [tr_packed[i] for i in sub_idx]
    tr_aucs, _, _, tr_n10s, tr_ce = evaluate_structured(model, tr_sub_pack, device)

    info = {
        "mode": mode,
        "rank": rank if mode.startswith("L3") else None,
        "params": model.count_parameters(),
        "lam_prior": lam_prior,
        "lam_int": lam_int,
        "best_epoch": best_ep,
        "val": best_metrics,
        "train_eval": {
            "AUC": float(tr_aucs.mean()),
            "nDCG@10": float(tr_n10s.mean()),
            "train_ce": tr_ce,
            "gen_gap_nDCG10": float(tr_n10s.mean() - best_metrics["nDCG@10"]),
            "gen_gap_AUC": float(tr_aucs.mean() - best_metrics["AUC"]),
        },
    }
    return model, info, best_n10_a, best_auc_a
