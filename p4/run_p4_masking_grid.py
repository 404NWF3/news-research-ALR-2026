"""Full 10-point Random Masking Probability sweep (p = 0.0, 0.1, ..., 0.9)
for BOTH LSTUR-ini and LSTUR-con on RTX 4060 GPU (exact ACL 2019 Fig. 8 grid).

Saves: p4_work/results/p4_masking_grid.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

P4_DIR = Path(__file__).resolve().parent
PROJ_DIR = P4_DIR.parent
sys.path.insert(0, str(PROJ_DIR / "p1"))
sys.path.insert(0, str(P4_DIR))

from data_utils import load_development_dataset, split_development_by_date
from lstur_model import GloVeCNNNewsEncoder, LSTURNet
from metrics import evaluate_impression_exact, reader_clustered_bootstrap_ci
from run_p4 import (
    DATA_DIR,
    HIS_SIZE,
    N_BOOT,
    NPRATIO,
    RES_DIR,
    SEED,
    UTILS_DIR,
    LSTURTrainDataset,
    build_history_tensors,
    build_user_vocab,
    encode_all_news,
    load_titles_and_glove,
    set_seed,
)


@torch.no_grad()
def eval_all_metrics(
    model: LSTURNet,
    val_imps,
    va_hist: np.ndarray,
    va_len: np.ndarray,
    va_uid: np.ndarray,
    title_dev: torch.Tensor,
    cat_dev: torch.Tensor,
    sub_dev: torch.Tensor,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        news_vecs = encode_all_news(
            model.news_encoder, title_dev, cat_dev, sub_dev, is_minilm=False, device=device, batch_size=2048
        )
        n_val = len(val_imps)
        user_vecs_list = []
        bs = 1024
        for start in range(0, n_val, bs):
            end = min(start + bs, n_val)
            h_idx = torch.from_numpy(va_hist[start:end]).long().to(device)
            h_len = torch.from_numpy(va_len[start:end]).long().to(device)
            u_id = torch.from_numpy(va_uid[start:end]).long().to(device)
            h_vecs = news_vecs[h_idx]
            pos = torch.arange(HIS_SIZE, device=device).unsqueeze(0)
            pad_mask = (pos < h_len.unsqueeze(1)).unsqueeze(-1)
            h_vecs = h_vecs * pad_mask
            u_v = model.encode_user_from_hist_vecs(h_vecs, h_len, u_id)
            user_vecs_list.append(u_v.float().cpu().numpy())

    user_vecs_np = np.concatenate(user_vecs_list, axis=0)
    news_vecs_np = news_vecs.float().cpu().numpy()

    aucs = np.empty(n_val, dtype=np.float64)
    mrrs = np.empty(n_val, dtype=np.float64)
    n5s = np.empty(n_val, dtype=np.float64)
    n10s = np.empty(n_val, dtype=np.float64)
    for i, imp in enumerate(val_imps):
        sc = news_vecs_np[imp.cand_news] @ user_vecs_np[i]
        aucs[i], mrrs[i], n5s[i], n10s[i] = evaluate_impression_exact(sc, imp.cand_clicks)
    return aucs, mrrs, n5s, n10s


def train_one_point(
    mode: str,
    p_mask: float,
    word_emb: np.ndarray,
    num_cats: int,
    num_subs: int,
    num_users: int,
    dev_train,
    dev_val,
    tr_hist: np.ndarray,
    tr_len: np.ndarray,
    tr_uid: np.ndarray,
    va_hist: np.ndarray,
    va_len: np.ndarray,
    va_uid: np.ndarray,
    title_dev: torch.Tensor,
    cat_dev: torch.Tensor,
    sub_dev: torch.Tensor,
    val_user_ids: List[str],
    val_seen_mask: np.ndarray,
    val_unseen_mask: np.ndarray,
    device: torch.device,
    epochs: int = 5,
    batch_size: int = 256,
    lr: float = 1e-3,
) -> dict:
    set_seed(SEED)
    t0 = time.time()
    ne = GloVeCNNNewsEncoder(
        word_emb, num_cats, num_subs,
        cnn_filters=300, window_size=3, att_hidden_dim=200,
        topic_dim=50, subtopic_dim=50, dropout=0.2, use_topic=True,
    )
    model = LSTURNet(ne, num_users=num_users, mode=mode, mask_prob=p_mask).to(device)

    ds_train = LSTURTrainDataset(dev_train, tr_hist, tr_len, tr_uid, npratio=NPRATIO, seed=SEED)
    loader = DataLoader(ds_train, batch_size=batch_size, shuffle=True, drop_last=False, num_workers=0)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_n10_mean = -1.0
    best_ep = 0
    best_arrays = None

    for ep in range(1, epochs + 1):
        model.train()
        for h_idx, h_len, u_id, c_idx, _ in loader:
            h_idx = h_idx.to(device, non_blocking=True)
            h_len = h_len.to(device, non_blocking=True)
            u_id = u_id.to(device, non_blocking=True)
            c_idx = c_idx.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                flat_h = h_idx.reshape(-1)
                flat_c = c_idx.reshape(-1)
                all_ids = torch.cat([flat_h, flat_c], dim=0)
                uniq_ids, inv = torch.unique(all_ids, return_inverse=True)
                uniq_vecs = model.news_encoder(title_dev[uniq_ids], cat_dev[uniq_ids], sub_dev[uniq_ids])

                n_h_flat = flat_h.numel()
                h_vecs = uniq_vecs[inv[:n_h_flat]].view(h_idx.shape[0], HIS_SIZE, -1)
                c_vecs = uniq_vecs[inv[n_h_flat:]].view(c_idx.shape[0], c_idx.shape[1], -1)

                pos = torch.arange(HIS_SIZE, device=device).unsqueeze(0)
                pad_mask = (pos < h_len.unsqueeze(1)).unsqueeze(-1)
                h_vecs = h_vecs * pad_mask

                u_vecs = model.encode_user_from_hist_vecs(h_vecs, h_len, u_id)
                logits = torch.bmm(c_vecs, u_vecs.unsqueeze(-1)).squeeze(-1)
                targets = torch.zeros(logits.shape[0], dtype=torch.long, device=device)
                loss = F.cross_entropy(logits.float(), targets)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

        aucs, mrrs, n5s, n10s = eval_all_metrics(
            model, dev_val, va_hist, va_len, va_uid, title_dev, cat_dev, sub_dev, device
        )
        m10 = float(n10s.mean())
        if m10 > best_n10_mean:
            best_n10_mean = m10
            best_ep = ep
            best_arrays = (aucs.copy(), mrrs.copy(), n5s.copy(), n10s.copy())

    aucs, mrrs, n5s, n10s = best_arrays
    elapsed = time.time() - t0
    print(
        f"  [{mode:<9} p={p_mask:.1f}] ep={best_ep}/{epochs} | "
        f"AUC={aucs.mean():.4f} MRR={mrrs.mean():.4f} "
        f"nDCG@5={n5s.mean():.4f} nDCG@10={n10s.mean():.4f} | "
        f"seen={n10s[val_seen_mask].mean():.4f} unseen={n10s[val_unseen_mask].mean():.4f} | {elapsed:.1f}s"
    )
    return {
        "p": p_mask,
        "best_epoch": best_ep,
        "elapsed_sec": float(elapsed),
        "AUC": reader_clustered_bootstrap_ci(aucs, val_user_ids, n_boot=N_BOOT, seed=SEED + 101),
        "MRR": reader_clustered_bootstrap_ci(mrrs, val_user_ids, n_boot=N_BOOT, seed=SEED + 102),
        "nDCG@5": reader_clustered_bootstrap_ci(n5s, val_user_ids, n_boot=N_BOOT, seed=SEED + 103),
        "nDCG@10": reader_clustered_bootstrap_ci(n10s, val_user_ids, n_boot=N_BOOT, seed=SEED + 104),
        "seen_nDCG@10": float(n10s[val_seen_mask].mean()),
        "unseen_nDCG@10": float(n10s[val_unseen_mask].mean()),
        "raw_n10_mean": float(n10s.mean()),
    }, n10s


def main() -> None:
    t_all = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== ACL 2019 Fig. 8 Full 10-Point Masking Grid (ini & con) | device={device} ===")

    ds = load_development_dataset(DATA_DIR)
    dev_train, dev_val, _ = split_development_by_date(ds.impressions)
    title_ids, word_emb, _ = load_titles_and_glove(DATA_DIR, UTILS_DIR, ds.news_id_to_row)

    title_dev = torch.from_numpy(title_ids).long().to(device)
    cat_dev = torch.from_numpy(ds.cat_arr).long().to(device)
    sub_dev = torch.from_numpy(ds.sub_arr).long().to(device)
    num_cats = len(ds.cat_names)
    num_subs = len(ds.sub_names)

    u2id = build_user_vocab(dev_train)
    num_users = len(u2id) + 1
    tr_hist, tr_len, tr_uid = build_history_tensors(dev_train, u2id)
    va_hist, va_len, va_uid = build_history_tensors(dev_val, u2id)

    val_user_ids = [imp.user_id for imp in dev_val]
    train_users = set(u2id.keys())
    val_seen_mask = np.array([imp.user_id in train_users for imp in dev_val], dtype=bool)
    val_unseen_mask = ~val_seen_mask

    p_grid = [round(0.1 * k, 1) for k in range(10)]  # 0.0, 0.1, ..., 0.9
    results: Dict[str, dict] = {
        "p_grid": p_grid,
        "batch_size": 256,
        "lr": 1e-3,
        "epochs": 5,
        "amp_dtype": "bfloat16",
        "lstur_ini": {},
        "lstur_con": {},
        "paired_vs_p00": {"lstur_ini": {}, "lstur_con": {}},
    }

    for mode in ("lstur_ini", "lstur_con"):
        print(f"\n--- Sweeping {mode} over p = 0.0 .. 0.9 ---")
        n10_by_p: Dict[float, np.ndarray] = {}
        for p_val in p_grid:
            rec, n10_arr = train_one_point(
                mode, p_val, word_emb, num_cats, num_subs, num_users,
                dev_train, dev_val, tr_hist, tr_len, tr_uid, va_hist, va_len, va_uid,
                title_dev, cat_dev, sub_dev, val_user_ids, val_seen_mask, val_unseen_mask,
                device, epochs=5, batch_size=256, lr=1e-3,
            )
            results[mode][f"{p_val:.1f}"] = rec
            n10_by_p[p_val] = n10_arr

        base = n10_by_p[0.0]
        for p_val in p_grid:
            if p_val == 0.0:
                continue
            results["paired_vs_p00"][mode][f"{p_val:.1f}"] = {
                "overall": reader_clustered_bootstrap_ci(n10_by_p[p_val] - base, val_user_ids, n_boot=N_BOOT, seed=SEED + 200),
                "seen": reader_clustered_bootstrap_ci(n10_by_p[p_val] - base, val_user_ids, mask=val_seen_mask, n_boot=N_BOOT, seed=SEED + 201),
                "unseen": reader_clustered_bootstrap_ci(n10_by_p[p_val] - base, val_user_ids, mask=val_unseen_mask, n_boot=N_BOOT, seed=SEED + 202),
            }

    results["total_elapsed_sec"] = float(time.time() - t_all)
    out_path = RES_DIR / "p4_masking_grid.json"
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nDone in {time.time() - t_all:.1f}s -> {out_path}")


if __name__ == "__main__":
    main()
