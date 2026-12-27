"""Generate 4 publication-grade dual-panel figures for Problem 4 (LSTUR reproduction & applicability).

Matches Problem 1's exact journal aesthetic (muted slate/deep-teal/coral/gold palette, 300 DPI PNG + vector PDF).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

P4_DIR = Path(__file__).resolve().parent
RES_PATH = P4_DIR / "results" / "p4_results.json"
RES_LSTUR_PATH = P4_DIR / "results" / "p4_res_lstur.json"
FIG_DIR = P4_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

C_NAVY = "#1F3B4D"
C_TEAL = "#2A7B88"
C_CORAL = "#C85A32"
C_GOLD = "#C9972C"
C_SLATE = "#6C7D87"
C_LIGHT = "#D6E2E8"


def configure_matplotlib() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "axes.edgecolor": "#444444",
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "grid.color": "#E2E6EA",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "axes.axisbelow": True,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
            "axes.labelsize": 9.5,
            "axes.titlesize": 10.2,
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#D0D7DE",
            "legend.fontsize": 8.3,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
        }
    )


def main() -> None:
    configure_matplotlib()
    res = json.loads(RES_PATH.read_text(encoding="utf-8"))
    res_up = json.loads(RES_LSTUR_PATH.read_text(encoding="utf-8"))["models"]
    models = res["models_full"]
    low15 = res["models_lowdata_15pct"]
    mask_sw = res["masking_sweep"]
    subgrp = res["subgroup_ndcg10"]
    paired = res["paired_bootstrap_ndcg10"]
    pref = res["paper_ref"]

    # ==================================================================
    # Fig 1: Data Setting Differences + Parameter Scale Comparison
    # ==================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.2), gridspec_kw={"width_ratios": [1.08, 1.12]})

    # Panel (a): Normalized comparison of key structural metrics (Paper vs Project)
    metrics_a = ["未见读者占比\n(%)", "训练跨度\n(天)", "候选负正比\n(NP ratio)", "验证集冷启动\n新闻点击占比 (%)"]
    paper_vals = [8.2, 21.0, 18.7, np.nan]
    proj_vals = [100 * res["split_stats"]["dev_val_unseen_ratio"], 4.0, 23.6, 52.5]

    # Use clean 3 comparable metrics on grouped horizontal bars (all numeric & comparable)
    labels_a = ["验证未见读者占比\n（%）", "训练窗口跨度\n（天）", "平均候选负正比\n（NP ratio）"]
    p_v = [8.25, 21.0, 18.74]
    r_v = [100 * res["split_stats"]["dev_val_unseen_ratio"], 4.0, 23.57]
    y_a = np.arange(len(labels_a))
    h = 0.34
    b1 = ax1.barh(y_a - h / 2, p_v, height=h, color=C_SLATE, label="原文私有 4 周 MSN（39.3 万展示）")
    b2 = ax1.barh(y_a + h / 2, r_v, height=h, color=C_TEAL, label="本项目 MIND-small 开发集（3.17 万展示）")
    for b, v in zip(b1, p_v):
        ax1.text(v + 0.5, b.get_y() + b.get_height() / 2, f"{v:.1f}", va="center", ha="left", fontsize=8.6, color="#333333")
    for b, v in zip(b2, r_v):
        ax1.text(v + 0.5, b.get_y() + b.get_height() / 2, f"{v:.1f}", va="center", ha="left", fontsize=8.6, fontweight="bold", color=C_NAVY)
    ax1.set_yticks(y_a)
    ax1.set_yticklabels(labels_a, fontsize=8.9)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 31.5)
    ax1.set_ylim(2.75, -0.75)
    ax1.set_xlabel("指标数值（对应各行括号内单位）")
    ax1.set_title("（a）原文数据集与本项目复现环境的结构差异", pad=8, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=7.9)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel (b): Trainable parameter count (log10 scale) across models
    param_specs = [
        ("P1 M3b\n(行为+冻结MiniLM)", models["P1_M3b_full"]["params"]["total_trainable"], C_CORAL),
        ("STUR-MiniLM\n(冻结MiniLM+GRU)", models["STUR_MiniLM"]["params"]["total_trainable"], C_TEAL),
        ("LSTUR-MiniLM\n(+User ID 嵌入)", models["LSTUR_ini_MiniLM"]["params"]["total_trainable"], C_GOLD),
        ("STUR-GloVe\n(GloVe+CNN+GRU)", models["STUR_GRU"]["params"]["total_trainable"], "#4A6D82"),
        ("LSTUR-ini (原文)\n(+User ID 嵌入)", models["LSTUR_ini_p05"]["params"]["total_trainable"], C_NAVY),
    ]
    y_p = np.arange(len(param_specs))
    p_counts = [x[1] for x in param_specs]
    p_cols = [x[2] for x in param_specs]
    bars_p = ax2.barh(y_p, p_counts, color=p_cols, height=0.56)
    ax2.set_xscale("log")
    ax2.set_yticks(y_p)
    ax2.set_yticklabels([x[0] for x in param_specs], fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_xlim(5, max(p_counts) * 18)
    ax2.set_xlabel("可训练参数量（对数坐标，个）")
    ax2.set_title("（b）模型可训练参数规模对比（跨越 5–6 个数量级）", pad=8, fontweight="bold")
    for b, v in zip(bars_p, p_counts):
        lbl = f"{v:,}" if v < 10000 else f"{v/1e6:.2f}M ({v:,})"
        ax2.text(v * 1.28, b.get_y() + b.get_height() / 2, lbl, va="center", ha="left", fontsize=8.0, color="#222222")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout(w_pad=2.2)
    fig.savefig(FIG_DIR / "fig1_p4_setup_and_params.png")
    fig.savefig(FIG_DIR / "fig1_p4_setup_and_params.pdf")
    plt.close(fig)

    # ==================================================================
    # Fig 2: Main Reproduction Results (Table 2 / Fig. 4 / 5 / 7) + Subgroups
    # ==================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.35), gridspec_kw={"width_ratios": [1.22, 1.05]})

    repro_order = [
        ("LTUR", "LTUR（仅长期 ID）", C_SLATE),
        ("Avg_Pool", "Avg（仅历史平均）", "#7EA6B2"),
        ("STUR_GRU", "STUR（仅短期 GRU）", C_TEAL),
        ("LSTUR_ini_notopic", "LSTUR-ini（去类别，官方码）", C_GOLD),
        ("LSTUR_con_p05", "LSTUR-con（拼接，p=0.5）", "#355C7D"),
        ("LSTUR_ini_p05", "LSTUR-ini（初始化，p=0.5）", C_CORAL),
    ]
    y_r = np.arange(len(repro_order))
    n10_r = [models[k]["best_val"]["nDCG@10"] for k, _, _ in repro_order]
    auc_r = [models[k]["best_val"]["AUC"] for k, _, _ in repro_order]
    cols_r = [c for _, _, c in repro_order]
    bars_r = ax1.barh(y_r, n10_r, color=cols_r, height=0.58)

    # Reference vertical lines from original paper & official notebook
    ax1.axvline(pref["table2"]["LSTUR_ini"]["nDCG@10"], color=C_NAVY, linestyle="--", linewidth=1.2, label="原文 Table 2 LSTUR-ini (0.4137)")
    ax1.axvline(pref["official_notebook_minddemo"]["LSTUR_ini_ep5"]["nDCG@10"], color="#8C4A27", linestyle=":", linewidth=1.2, label="官方 MINDdemo Notebook (0.3983)")

    ax1.set_yticks(y_r)
    ax1.set_yticklabels([lb for _, lb, _ in repro_order], fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlim(0.30, 0.432)
    ax1.set_xlabel("固定验证集 dev_val 宏平均 nDCG@10（括号内为 AUC）")
    ax1.set_title("（a）LSTUR 核心架构复现与消融对比", pad=8, fontweight="bold")
    for idx_b, (b, nv, av) in enumerate(zip(bars_r, n10_r, auc_r)):
        if idx_b == 0:
            ax1.text(nv + 0.0025, b.get_y() + b.get_height() / 2, f"{nv:.4f} ({av:.4f})", va="center", ha="left", fontsize=8.1, color="#1F1F1F", fontweight="bold")
        else:
            ax1.text(nv - 0.0025, b.get_y() + b.get_height() / 2, f"{nv:.4f} ({av:.4f})", va="center", ha="right", fontsize=8.0, color="#FFFFFF", fontweight="bold")
    ax1.legend(loc="upper right", fontsize=7.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel (b): Subgroup breakdown (seen vs unseen; cold vs warm)
    sub_models = [
        ("LTUR", "LTUR"),
        ("STUR_GRU", "STUR"),
        ("LSTUR_con_p05", "LSTUR-con"),
        ("LSTUR_ini_p05", "LSTUR-ini"),
    ]
    x_s = np.arange(len(sub_models))
    w_s = 0.20
    seen_v = [subgrp[k]["seen"] for k, _ in sub_models]
    unseen_v = [subgrp[k]["unseen"] for k, _ in sub_models]
    cold_v = [subgrp[k]["cold_click"] for k, _ in sub_models]
    warm_v = [subgrp[k]["warm_only"] for k, _ in sub_models]

    ax2.bar(x_s - 1.5 * w_s, seen_v, width=w_s, color=C_NAVY, label="已见读者 seen (75.8%)")
    ax2.bar(x_s - 0.5 * w_s, unseen_v, width=w_s, color=C_CORAL, label="未见读者 unseen (24.2%)")
    ax2.bar(x_s + 0.5 * w_s, cold_v, width=w_s, color=C_TEAL, label="含冷启动点击 (3,866)")
    ax2.bar(x_s + 1.5 * w_s, warm_v, width=w_s, color=C_GOLD, label="仅热启动点击 (2,461)")

    ax2.set_xticks(x_s)
    ax2.set_xticklabels([lb for _, lb in sub_models], fontsize=8.8)
    ax2.set_ylim(max(0.18, min(unseen_v + warm_v) - 0.04), max(seen_v + cold_v) + 0.055)
    ax2.set_ylabel("验证集 nDCG@10")
    ax2.set_title("（b）关键子群表现：读者可见性与冷/热启动", pad=8, fontweight="bold")
    ax2.legend(loc="upper left", ncol=2, fontsize=7.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout(w_pad=2.0)
    fig.savefig(FIG_DIR / "fig2_p4_main_reproduction.png")
    fig.savefig(FIG_DIR / "fig2_p4_main_reproduction.pdf")
    plt.close(fig)

    # Fig 3 is rendered in ACL 2019 Fig. 8 10-point style by plot_fig3_acl_style.py (do not overwrite)

    # ==================================================================
    # Fig 4: Applicability + Structured Redesign (ResSTUR) vs P1 M3b
    # ==================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.45), gridspec_kw={"width_ratios": [1.08, 1.22]})

    # Panel (a): 100% vs 15% training data stress test (showing how ResSTUR cures the collapse!)
    ld_specs = [
        ("LSTUR-GloVe\n(原文 14.8M)", models["LSTUR_ini_p05"]["best_val"]["nDCG@10"], low15["LSTUR_ini_p05_15pct"]["best_val"]["nDCG@10"]),
        ("STUR-MiniLM\n(400维 1.09M)", models["STUR_MiniLM"]["best_val"]["nDCG@10"], low15["STUR_MiniLM_15pct"]["best_val"]["nDCG@10"]),
        ("ResSTUR 纯内容\n(26.6K→13.1K)", res_up["ResSTUR_PureContent"]["best_val"]["nDCG@10"], res_up["ResSTUR_PureContent_15pct"]["best_val"]["nDCG@10"]),
        ("ResSTUR+行为9\n(26.6K→13.1K)", res_up["ResSTUR_Beh9"]["best_val"]["nDCG@10"], res_up["ResSTUR_Beh9_15pct"]["best_val"]["nDCG@10"]),
        ("P1 M3b\n(14参基线)", models["P1_M3b_full"]["best_val"]["nDCG@10"], low15["P1_M3b_15pct"]["best_val"]["nDCG@10"]),
    ]
    x_l = np.arange(len(ld_specs))
    w_l = 0.35
    v100 = [x[1] for x in ld_specs]
    v15 = [x[2] for x in ld_specs]
    ax1.bar(x_l - w_l / 2, v100, width=w_l, color=C_NAVY, label="100% dev_train (19,321 展示)")
    ax1.bar(x_l + w_l / 2, v15, width=w_l, color=C_CORAL, label="15% 缩减样本 (2,898 展示，模拟 P3)")
    for xi, a, b in zip(x_l, v100, v15):
        drop = b - a
        ax1.text(xi - w_l / 2 - 0.02, a + 0.003, f"{a:.3f}", ha="center", va="bottom", fontsize=7.4, color=C_NAVY, fontweight="bold")
        ax1.text(xi + w_l / 2 + 0.07, b + 0.003, f"{b:.3f}\n({drop:+.3f})", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=C_CORAL)
    ax1.set_xticks(x_l)
    ax1.set_xticklabels([x[0] for x in ld_specs], fontsize=7.8)
    ax1.set_ylim(0.320, 0.456)
    ax1.set_ylabel("固定验证集 dev_val nDCG@10")
    ax1.set_title("（a）15% 小样本压力测试：原版崩塌 vs 残差降秩稳健", pad=8, fontweight="bold")
    ax1.legend(loc="upper left", fontsize=7.7)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel (b): Progressive evolution from original LSTUR to ResSTUR surpassing P1 M3b
    app_specs = [
        ("LSTUR-GloVe (原文 14.8M)", models["LSTUR_ini_p05"]["best_val"]["nDCG@10"], models["LSTUR_ini_p05"]["best_val"]["AUC"], C_SLATE),
        ("STUR-MiniLM (400维 1.09M)", models["STUR_MiniLM"]["best_val"]["nDCG@10"], models["STUR_MiniLM"]["best_val"]["AUC"], "#6E95A0"),
        ("Hybrid 400维+行为9 (1.09M)", models["Hybrid_STUR_MiniLM_Beh"]["best_val"]["nDCG@10"], models["Hybrid_STUR_MiniLM_Beh"]["best_val"]["AUC"], "#4A7E8C"),
        ("ResSTUR 纯内容 (26.6K)", res_up["ResSTUR_PureContent"]["best_val"]["nDCG@10"], res_up["ResSTUR_PureContent"]["best_val"]["AUC"], C_TEAL),
        ("P1 M3b 基线 (14参)", models["P1_M3b_full"]["best_val"]["nDCG@10"], models["P1_M3b_full"]["best_val"]["AUC"], C_GOLD),
        ("ResLSTUR+UserID (162K)", res_up["ResLSTUR_UserID_Beh9"]["best_val"]["nDCG@10"], res_up["ResLSTUR_UserID_Beh9"]["best_val"]["AUC"], "#2F5D73"),
        ("ResSTUR+行为9 (26.6K)", res_up["ResSTUR_Beh9"]["best_val"]["nDCG@10"], res_up["ResSTUR_Beh9"]["best_val"]["AUC"], C_CORAL),
    ]
    y_ap = np.arange(len(app_specs))
    n10_ap = [x[1] for x in app_specs]
    auc_ap = [x[2] for x in app_specs]
    cols_ap = [x[3] for x in app_specs]
    bars_ap = ax2.barh(y_ap, n10_ap, color=cols_ap, height=0.58)
    ax2.axvline(models["P1_M3b_full"]["best_val"]["nDCG@10"], color=C_GOLD, linestyle="--", linewidth=1.2, alpha=0.9)
    ax2.set_yticks(y_ap)
    ax2.set_yticklabels([x[0] for x in app_specs], fontsize=8.2)
    ax2.invert_yaxis()
    ax2.set_xlim(0.360, 0.452)
    ax2.set_xlabel("固定验证集 dev_val 宏平均 nDCG@10（括号内为 AUC）")
    ax2.set_title("（b）从原版 LSTUR 到 ResSTUR 残差改造反超 P1 基线", pad=8, fontweight="bold")
    for idx_b, (b, nv, av) in enumerate(zip(bars_ap, n10_ap, auc_ap)):
        fw = "bold" if idx_b in (4, 6) else "normal"
        col_txt = C_CORAL if idx_b == 6 else "#1F1F1F"
        ax2.text(nv + 0.0018, b.get_y() + b.get_height() / 2, f"{nv:.4f} ({av:.4f})", va="center", ha="left", fontsize=8.0, fontweight=fw, color=col_txt)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout(w_pad=2.1)
    fig.savefig(FIG_DIR / "fig4_p4_applicability.png")
    fig.savefig(FIG_DIR / "fig4_p4_applicability.pdf")
    plt.close(fig)

    print("Updated Problem 4 figures (fig1, fig2, fig4) saved to", FIG_DIR)


if __name__ == "__main__":
    main()
