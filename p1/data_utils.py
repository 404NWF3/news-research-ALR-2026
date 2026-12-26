"""Unified data loading, strict forward temporal split, and feature extraction.

Strictly uses ONLY `development` impressions from `sample_split.csv` (MINDsmall_train).
Never accesses `E1` or `E2` labels during development, EDA, or model selection.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.special import logit

PRIOR_CTR = 0.04
SMOOTH_NEWS = 20.0
SMOOTH_CAT = 50.0

BEHAVIOR_COLS = [
    "pop_logit",
    "pop_log_exp",
    "cat_logit",
    "sub_logit",
    "hist_cat_frac",
    "hist_sub_frac",
    "last_cat_match",
    "last_sub_match",
    "repeat_news",
]
EMB_COLS = [
    "cos_full_mean",
    "cos_last5_mean",
    "cos_last1",
    "cos_max5",
    "cos_max_full",
]
STATIC_COLS = [
    "log_title_words",
    "log_abs_words",
    "has_abstract",
]
ALL_FEATURE_COLS = BEHAVIOR_COLS + EMB_COLS + STATIC_COLS


@dataclass
class Impression:
    imp_id: str
    user_id: str
    date_key: int  # YYYYMMDD, e.g., 20191109..20191114
    history: np.ndarray  # int32 array of embedding row indices
    cand_news: np.ndarray  # int32 array of embedding row indices
    cand_clicks: np.ndarray  # int8 array of 0/1


@dataclass
class DevDataset:
    embeddings: np.ndarray  # (65238, 384) float32, L2-normalized
    news_id_to_row: Dict[str, int]
    cat_arr: np.ndarray  # int32 category id per news row
    sub_arr: np.ndarray  # int32 subcategory id per news row
    cat_names: List[str]
    sub_names: List[str]
    title_words: np.ndarray  # int32 per news row
    abs_words: np.ndarray  # int32 per news row
    has_abs: np.ndarray  # int8 per news row
    impressions: List[Impression]
    metadata: dict


def load_development_dataset(data_dir: Path) -> DevDataset:
    """Load embeddings, news metadata, and `development` impressions only."""
    data_dir = Path(data_dir)
    with (data_dir / "embedding_metadata.json").open("r", encoding="utf-8") as f:
        metadata = json.load(f)

    # 1. Load embedding index
    idx_df = pd.read_csv(data_dir / "news_embedding_index.tsv", sep="\t")
    news_id_to_row = dict(zip(idx_df["news_id"].astype(str), idx_df["row"].astype(int)))
    num_news = len(news_id_to_row)

    # 2. Load 384-dim embeddings
    embeddings = np.load(data_dir / "news_embedding.npy").astype(np.float32, copy=False)
    assert embeddings.shape == (num_news, 384), f"Unexpected embedding shape: {embeddings.shape}"

    # 3. Load MINDsmall_train/news.tsv metadata
    cat_to_id: Dict[str, int] = {"<UNK>": 0}
    sub_to_id: Dict[str, int] = {"<UNK>": 0}
    cat_arr = np.zeros(num_news, dtype=np.int32)
    sub_arr = np.zeros(num_news, dtype=np.int32)
    title_words = np.zeros(num_news, dtype=np.int32)
    abs_words = np.zeros(num_news, dtype=np.int32)
    has_abs = np.zeros(num_news, dtype=np.int8)

    with (data_dir / "MINDsmall_train" / "news.tsv").open("r", encoding="utf-8") as f:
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

    # 4. Load development split IDs ONLY
    split_df = pd.read_csv(data_dir / "sample_split.csv")
    dev_ids = set(
        split_df.loc[
            (split_df["source"] == "train") & (split_df["split"] == "development"),
            "impression_id",
        ].astype(str)
    )

    # 5. Parse MINDsmall_train/behaviors.tsv for development impressions
    impressions: List[Impression] = []
    with (data_dir / "MINDsmall_train" / "behaviors.tsv").open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\r\n").split("\t")
            imp_id = parts[0]
            if imp_id not in dev_ids:
                continue
            user_id = parts[1]
            mm, dd, yyyy = parts[2].split(" ")[0].split("/")
            date_key = int(yyyy) * 10000 + int(mm) * 100 + int(dd)

            h_str = parts[3].strip()
            if h_str:
                hist = np.array([news_id_to_row[nid] for nid in h_str.split()], dtype=np.int32)
            else:
                hist = np.empty(0, dtype=np.int32)

            c_parts = parts[4].strip().split()
            c_news = np.empty(len(c_parts), dtype=np.int32)
            c_clicks = np.empty(len(c_parts), dtype=np.int8)
            for i, tok in enumerate(c_parts):
                nid, lbl = tok.rsplit("-", 1)
                c_news[i] = news_id_to_row[nid]
                c_clicks[i] = 1 if lbl == "1" else 0

            impressions.append(
                Impression(
                    imp_id=imp_id,
                    user_id=user_id,
                    date_key=date_key,
                    history=hist,
                    cand_news=c_news,
                    cand_clicks=c_clicks,
                )
            )

    assert len(impressions) == len(dev_ids), f"Matched {len(impressions)} != {len(dev_ids)}"
    return DevDataset(
        embeddings=embeddings,
        news_id_to_row=news_id_to_row,
        cat_arr=cat_arr,
        sub_arr=sub_arr,
        cat_names=cat_names,
        sub_names=sub_names,
        title_words=title_words,
        abs_words=abs_words,
        has_abs=has_abs,
        impressions=impressions,
        metadata=metadata,
    )


def split_development_by_date(
    impressions: List[Impression],
) -> Tuple[List[Impression], List[Impression], List[Impression]]:
    """Strict daily split inside development:
    - dev_train: 2019-11-09 to 2019-11-12 (4 days)
    - dev_val  : 2019-11-13 (fixed validation day for P1/P2/P3)
    - dev_late : 2019-11-14 (untouched late check inside development)
    """
    dev_train = [x for x in impressions if x.date_key <= 20191112]
    dev_val = [x for x in impressions if x.date_key == 20191113]
    dev_late = [x for x in impressions if x.date_key == 20191114]
    return dev_train, dev_val, dev_late


def build_forward_stats(
    train_imps: List[Impression],
    ds: DevDataset,
    eval_dates: Tuple[int, ...] = (20191113,),
) -> Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Build strictly forward daily cumulative click/exposure counts.

    For each date `dt` in `train_imps`, the snapshot uses ONLY dates strictly `< dt`.
    For `eval_dates` (strictly after all train dates), the snapshot uses ALL of `train_imps`.
    """
    num_news = ds.embeddings.shape[0]
    num_cats = len(ds.cat_names)
    num_subs = len(ds.sub_names)

    cum_ne = np.zeros(num_news, dtype=np.int32)
    cum_nc = np.zeros(num_news, dtype=np.int32)
    cum_ce = np.zeros(num_cats, dtype=np.int32)
    cum_cc = np.zeros(num_cats, dtype=np.int32)
    cum_se = np.zeros(num_subs, dtype=np.int32)
    cum_sc = np.zeros(num_subs, dtype=np.int32)

    by_date: Dict[int, List[Impression]] = {}
    for imp in train_imps:
        by_date.setdefault(imp.date_key, []).append(imp)

    snapshots = {}
    for dt in sorted(by_date.keys()):
        snapshots[dt] = (
            cum_ne.copy(),
            cum_nc.copy(),
            cum_ce.copy(),
            cum_cc.copy(),
            cum_se.copy(),
            cum_sc.copy(),
        )
        for imp in by_date[dt]:
            c_news = imp.cand_news
            c_clicks = imp.cand_clicks
            np.add.at(cum_ne, c_news, 1)
            pos_news = c_news[c_clicks == 1]
            if len(pos_news):
                np.add.at(cum_nc, pos_news, 1)
            c_cats = ds.cat_arr[c_news]
            c_subs = ds.sub_arr[c_news]
            np.add.at(cum_ce, c_cats, 1)
            np.add.at(cum_se, c_subs, 1)
            if len(pos_news):
                np.add.at(cum_cc, ds.cat_arr[pos_news], 1)
                np.add.at(cum_sc, ds.sub_arr[pos_news], 1)

    for edt in eval_dates:
        snapshots[edt] = (cum_ne, cum_nc, cum_ce, cum_cc, cum_se, cum_sc)
    return snapshots


def extract_impression_features(
    imp: Impression,
    ds: DevDataset,
    snapshot: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> np.ndarray:
    """Return (n_candidates, 17) float32 feature matrix for one impression."""
    ne, nc, ce, cc, se, sc = snapshot
    c_news = imp.cand_news
    m = len(c_news)
    feats = np.zeros((m, len(ALL_FEATURE_COLS)), dtype=np.float32)

    # 1. Forward popularity & category/subcategory smoothed CTR
    c_ne = ne[c_news].astype(np.float64)
    c_nc = nc[c_news].astype(np.float64)
    pop_ctr = np.clip((c_nc + SMOOTH_NEWS * PRIOR_CTR) / (c_ne + SMOOTH_NEWS), 1e-6, 1 - 1e-6)
    feats[:, 0] = logit(pop_ctr)
    feats[:, 1] = np.log1p(c_ne)

    c_cats = ds.cat_arr[c_news]
    c_subs = ds.sub_arr[c_news]
    cat_ctr = np.clip(
        (cc[c_cats] + SMOOTH_CAT * PRIOR_CTR) / (ce[c_cats] + SMOOTH_CAT), 1e-6, 1 - 1e-6
    )
    sub_ctr = np.clip(
        (sc[c_subs] + SMOOTH_CAT * PRIOR_CTR) / (se[c_subs] + SMOOTH_CAT), 1e-6, 1 - 1e-6
    )
    feats[:, 2] = logit(cat_ctr)
    feats[:, 3] = logit(sub_ctr)

    # 2. History-based category/repeat + 384-dim semantic similarities
    hist = imp.history
    hlen = len(hist)
    if hlen > 0:
        h_cats = ds.cat_arr[hist]
        h_subs = ds.sub_arr[hist]
        # Vectorized fraction matching
        feats[:, 4] = (c_cats[:, None] == h_cats[None, :]).mean(axis=1)
        feats[:, 5] = (c_subs[:, None] == h_subs[None, :]).mean(axis=1)
        feats[:, 6] = (c_cats == h_cats[-1]).astype(np.float32)
        feats[:, 7] = (c_subs == h_subs[-1]).astype(np.float32)
        feats[:, 8] = np.isin(c_news, hist).astype(np.float32)

        # 384-dim dot products (embeddings are already L2-normalized)
        c_emb = ds.embeddings[c_news]  # (m, 384)
        h_emb = ds.embeddings[hist]  # (hlen, 384)
        sim_mat = c_emb @ h_emb.T  # (m, hlen)
        sim_last5 = sim_mat[:, max(0, hlen - 5) :]

        feats[:, 9] = sim_mat.mean(axis=1)  # cos_full_mean
        feats[:, 10] = sim_last5.mean(axis=1)  # cos_last5_mean
        feats[:, 11] = sim_mat[:, -1]  # cos_last1
        feats[:, 12] = sim_last5.max(axis=1)  # cos_max5
        feats[:, 13] = sim_mat.max(axis=1)  # cos_max_full

    # 3. Static text features
    feats[:, 14] = np.log1p(ds.title_words[c_news])
    feats[:, 15] = np.log1p(ds.abs_words[c_news])
    feats[:, 16] = ds.has_abs[c_news].astype(np.float32)

    return feats
