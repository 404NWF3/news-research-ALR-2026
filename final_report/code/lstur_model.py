"""PyTorch implementation of LSTUR (An et al., ACL 2019) aligned with
Microsoft Recommenders (`recommenders/models/newsrec/models/lstur.py`).

Implements:
- News Encoder (ACL 2019 Eq. 1-3):
  * `glove_cnn_att`: Pretrained GloVe word embeddings -> Dropout -> 1D CNN (k=3)
    -> Dropout -> Masked Word-level Additive Attention (+ optional Topic & Subtopic
    embeddings concatenated to form final news vector).
  * `minilm_proj`: Project-bridge adapter replacing GloVe+CNN+Att with frozen
    384-dim `all-MiniLM-L6-v2` + lightweight linear projection (+ Topic/Subtopic).
- User Encoder (ACL 2019 Eq. 4 & Eq. 6):
  * `ltur`: Long-term User ID embedding only.
  * `avg`: Mean pooling of browsed news embeddings (ACL 2019 Fig. 5 baseline).
  * `stur`: Short-term GRU over chronological history (zero initial state).
  * `lstur_ini`: Long-term User ID initializes GRU hidden state h_0 (Fig. 3a).
  * `lstur_con`: Half-dim GRU short-term + half-dim long-term ID concat (Fig. 3b).
  * Random Masking of long-term user embedding with probability p during training.
- Objective (ACL 2019 Eq. 5):
  * Negative sampling (K=4) + (K+1)-way softmax cross-entropy loss.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class AdditiveAttention(nn.Module):
    """Word-level additive attention (Eq. 2-3 in An et al., 2019 / AttLayer2)."""

    def __init__(self, in_dim: int, hidden_dim: int = 200) -> None:
        super().__init__()
        self.proj = nn.Linear(in_dim, hidden_dim)
        self.query = nn.Linear(hidden_dim, 1, bias=False)
        nn.init.xavier_uniform_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        nn.init.xavier_uniform_(self.query.weight)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (..., seq_len, in_dim)
            mask: (..., seq_len) bool, True for valid tokens
        Returns:
            (..., in_dim)
        """
        scores = self.query(torch.tanh(self.proj(x))).squeeze(-1)  # (..., seq_len)
        scores = scores.masked_fill(~mask, -1e9)
        weights = torch.softmax(scores, dim=-1)
        # Zero out completely empty sequences cleanly
        has_any = mask.any(dim=-1, keepdim=True)
        weights = weights * has_any.to(weights.dtype)
        return torch.sum(x * weights.unsqueeze(-1), dim=-2)


class GloVeCNNNewsEncoder(nn.Module):
    """ACL 2019 Section 3.1 News Encoder: GloVe + 1D CNN + Word Attention + Topic/Subtopic."""

    def __init__(
        self,
        word_emb_matrix: np.ndarray,
        num_cats: int,
        num_subs: int,
        cnn_filters: int = 300,
        window_size: int = 3,
        att_hidden_dim: int = 200,
        topic_dim: int = 50,
        subtopic_dim: int = 50,
        dropout: float = 0.2,
        use_topic: bool = True,
        freeze_word_emb: bool = False,
    ) -> None:
        super().__init__()
        vocab_size, word_dim = word_emb_matrix.shape
        self.use_topic = use_topic

        self.word_emb = nn.Embedding(vocab_size, word_dim, padding_idx=0)
        self.word_emb.weight.data.copy_(torch.from_numpy(word_emb_matrix))
        self.word_emb.weight.data[0].zero_()
        self.word_emb.weight.requires_grad = not freeze_word_emb

        self.drop1 = nn.Dropout(dropout)
        self.conv = nn.Conv1d(
            in_channels=word_dim,
            out_channels=cnn_filters,
            kernel_size=window_size,
            padding=window_size // 2,
        )
        nn.init.xavier_uniform_(self.conv.weight)
        nn.init.zeros_(self.conv.bias)

        self.drop2 = nn.Dropout(dropout)
        self.att = AdditiveAttention(cnn_filters, att_hidden_dim)

        if use_topic:
            self.cat_emb = nn.Embedding(num_cats, topic_dim, padding_idx=0)
            self.sub_emb = nn.Embedding(num_subs, subtopic_dim, padding_idx=0)
            nn.init.xavier_uniform_(self.cat_emb.weight)
            nn.init.xavier_uniform_(self.sub_emb.weight)
            self.cat_emb.weight.data[0].zero_()
            self.sub_emb.weight.data[0].zero_()
            self.out_dim = cnn_filters + topic_dim + subtopic_dim
        else:
            self.cat_emb = None
            self.sub_emb = None
            self.out_dim = cnn_filters

    def forward(
        self,
        title_ids: torch.Tensor,
        cat_ids: torch.Tensor,
        sub_ids: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            title_ids: (N, title_len) int64
            cat_ids: (N,) int64
            sub_ids: (N,) int64
        Returns:
            (N, out_dim)
        """
        mask = title_ids != 0  # (N, title_len)
        w = self.drop1(self.word_emb(title_ids))  # (N, title_len, word_dim)
        c = F.relu(self.conv(w.transpose(1, 2)).transpose(1, 2))  # (N, title_len, cnn_filters)
        c = self.drop2(c)
        e_title = self.att(c, mask)  # (N, cnn_filters)

        if self.use_topic:
            e_cat = self.cat_emb(cat_ids)
            e_sub = self.sub_emb(sub_ids)
            return torch.cat([e_title, e_cat, e_sub], dim=-1)
        return e_title


class MiniLMNewsEncoder(nn.Module):
    """Project-bridge adapter: frozen 384-dim all-MiniLM-L6-v2 + lightweight projection (+ Topic/Subtopic)."""

    def __init__(
        self,
        minilm_matrix: np.ndarray,
        num_cats: int,
        num_subs: int,
        proj_dim: int = 300,
        topic_dim: int = 50,
        subtopic_dim: int = 50,
        dropout: float = 0.2,
        use_topic: bool = True,
    ) -> None:
        super().__init__()
        self.use_topic = use_topic
        self.register_buffer("minilm_emb", torch.from_numpy(minilm_matrix.astype(np.float32)))
        in_dim = minilm_matrix.shape[1]

        self.drop = nn.Dropout(dropout)
        self.proj = nn.Linear(in_dim, proj_dim)
        nn.init.xavier_uniform_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

        if use_topic:
            self.cat_emb = nn.Embedding(num_cats, topic_dim, padding_idx=0)
            self.sub_emb = nn.Embedding(num_subs, subtopic_dim, padding_idx=0)
            nn.init.xavier_uniform_(self.cat_emb.weight)
            nn.init.xavier_uniform_(self.sub_emb.weight)
            self.cat_emb.weight.data[0].zero_()
            self.sub_emb.weight.data[0].zero_()
            self.out_dim = proj_dim + topic_dim + subtopic_dim
        else:
            self.cat_emb = None
            self.sub_emb = None
            self.out_dim = proj_dim

    def forward(
        self,
        news_ids: torch.Tensor,
        cat_ids: torch.Tensor,
        sub_ids: torch.Tensor,
    ) -> torch.Tensor:
        raw = self.minilm_emb[news_ids]  # (N, 384)
        e_text = F.relu(self.proj(self.drop(raw)))  # (N, proj_dim)
        if self.use_topic:
            return torch.cat([e_text, self.cat_emb(cat_ids), self.sub_emb(sub_ids)], dim=-1)
        return e_text


class LSTURNet(nn.Module):
    """Unified LSTUR architecture supporting LTUR, Avg, STUR, LSTUR-ini, LSTUR-con."""

    def __init__(
        self,
        news_encoder: nn.Module,
        num_users: int,
        mode: str = "lstur_ini",
        mask_prob: float = 0.5,
    ) -> None:
        super().__init__()
        assert mode in ("ltur", "avg", "stur", "lstur_ini", "lstur_con")
        self.news_encoder = news_encoder
        self.d_news = news_encoder.out_dim
        self.mode = mode
        self.mask_prob = float(mask_prob)

        if mode in ("ltur", "lstur_ini"):
            self.user_emb = nn.Embedding(num_users, self.d_news, padding_idx=0)
            nn.init.zeros_(self.user_emb.weight)
        elif mode == "lstur_con":
            assert self.d_news % 2 == 0
            self.user_emb = nn.Embedding(num_users, self.d_news // 2, padding_idx=0)
            nn.init.zeros_(self.user_emb.weight)
        else:
            self.user_emb = None

        if mode in ("stur", "lstur_ini"):
            self.gru = nn.GRU(input_size=self.d_news, hidden_size=self.d_news, batch_first=True)
        elif mode == "lstur_con":
            self.gru = nn.GRU(input_size=self.d_news, hidden_size=self.d_news // 2, batch_first=True)
        else:
            self.gru = None

    def _get_long_term(self, user_ids: torch.Tensor) -> torch.Tensor:
        u_l = self.user_emb(user_ids)  # (B, d_l)
        if self.training and self.mask_prob > 0.0:
            keep = (torch.rand(user_ids.shape[0], 1, device=user_ids.device) >= self.mask_prob).to(u_l.dtype)
            u_l = u_l * keep
        return u_l

    def encode_user_from_hist_vecs(
        self,
        hist_vecs: torch.Tensor,
        hist_lens: torch.Tensor,
        user_ids: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            hist_vecs: (B, H, d_news) padded with zeros at the right
            hist_lens: (B,) int64 lengths in [0, H]
            user_ids: (B,) int64 user indices (0 = unseen)
        Returns:
            (B, d_news)
        """
        B, H, D = hist_vecs.shape
        if self.mode == "ltur":
            return self._get_long_term(user_ids)

        if self.mode == "avg":
            denom = hist_lens.clamp(min=1).unsqueeze(-1).to(hist_vecs.dtype)
            return hist_vecs.sum(dim=1) / denom

        # GRU-based modes: handle empty histories (hist_lens == 0) cleanly without crash
        if self.mode == "lstur_ini":
            h0 = self._get_long_term(user_ids).unsqueeze(0).contiguous()  # (1, B, D)
        elif self.mode == "stur":
            h0 = torch.zeros(1, B, D, device=hist_vecs.device, dtype=hist_vecs.dtype)
        else:  # lstur_con
            h0 = torch.zeros(1, B, D // 2, device=hist_vecs.device, dtype=hist_vecs.dtype)

        non_empty = hist_lens > 0
        out_short = h0.squeeze(0).clone()  # fallback for empty history is h0 (u_l for ini, 0 for stur/con)

        if non_empty.any():
            nz_vecs = hist_vecs[non_empty]
            nz_lens = hist_lens[non_empty].cpu()
            nz_h0 = h0[:, non_empty, :].contiguous()
            packed = nn.utils.rnn.pack_padded_sequence(
                nz_vecs, nz_lens, batch_first=True, enforce_sorted=False
            )
            _, h_last = self.gru(packed, nz_h0)  # (1, B_nz, hidden)
            out_short[non_empty] = h_last.squeeze(0).to(out_short.dtype)

        if self.mode == "lstur_con":
            u_l = self._get_long_term(user_ids)  # (B, D//2)
            return torch.cat([out_short, u_l], dim=-1)
        return out_short

    def count_parameters(self) -> dict:
        total = sum(p.numel() for p in self.parameters() if p.requires_grad)
        user_p = sum(p.numel() for p in self.user_emb.parameters() if p.requires_grad) if self.user_emb is not None else 0
        news_p = sum(p.numel() for p in self.news_encoder.parameters() if p.requires_grad)
        gru_p = sum(p.numel() for p in self.gru.parameters() if p.requires_grad) if self.gru is not None else 0
        return {
            "total_trainable": int(total),
            "news_encoder": int(news_p),
            "user_id_emb": int(user_p),
            "gru": int(gru_p),
        }
