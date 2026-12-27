"""Generate publication-grade dual-panel figures for Problem 2 (3 figs) & Problem 3 (2 figs).

Matches Problem 1 & Problem 4's exact journal aesthetic (muted slate/deep-teal/coral/gold palette,
Microsoft YaHei sans-serif, 300 DPI PNG + vector PDF).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

WORK_DIR = Path(__file__).resolve().parent
RES_DIR = WORK_DIR / "results"
FIG_DIR = WORK_DIR / "figures"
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
            "xtick.labelsize": 8.6,
            "ytick.labelsize": 8.6,
            "axes.labelsize": 9.4,
            "axes.titlesize": 10.1,
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#D0D7DE",
            "legend.fontsize": 8.0,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
        }
    )


def main() -> None:
    configure_matplotlib()
    p2 = json.loads((RES_DIR / "p2_results.json").read_text(encoding="utf-8"))
    p2g = json.loads((RES_DIR / "p2_geometry.json").read_text(encoding="utf-8"))
    p3 = json.loads((RES_DIR / "p3_results.json").read_text(encoding="utf-8"))

    # ==================================================================
    # P2 Fig 1: Geometric Sweep (Centering + PCA-k) & Learned Spectral Weights
    # ==================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.3), gridspec_kw={"width_ratios": [1.18, 1.02]})

    ks = [16, 32, 64, 96, 128, 192, 256, 384]
    k_labels = ["16", "32", "64", "96", "128", "192", "256", "384\n(全维中心化)"]
    keys_k = [f"PCA_{k}" if k < 384 else "Center_384" for k in ks]
    val_k = [p2g["pca_sweep"][k]["val"]["nDCG@10"] for k in keys_k]
    late_k = [p2g["pca_sweep"][k]["late_2d"]["nDCG@10"] for k in keys_k]
    x_k = np.arange(len(ks))

    l0_val = p2["full_models"]["L0"]["val"]["nDCG@10"]
    l0_late = p2["dev_late_eval"]["locked_2day_ahead"]["L0"]["nDCG@10"]

    ax1.plot(x_k, val_k, color=C_NAVY, marker="o", linewidth=2.2, markersize=6.2, label="dev_val (11/13) nDCG@10")
    ax1.plot(x_k, late_k, color=C_CORAL, marker="s", linewidth=2.2, markersize=5.8, label="dev_late (11/14 锁定) nDCG@10")
    ax1.axhline(l0_val, color=C_NAVY, linestyle=":", linewidth=1.2, alpha=0.8, label=f"原始未中心化 L0 (val={l0_val:.4f})")
    ax1.axhline(l0_late, color=C_CORAL, linestyle=":", linewidth=1.2, alpha=0.8, label=f"原始未中心化 L0 (late={l0_late:.4f})")
    ax1.axvline(4.0, color=C_TEAL, linestyle="--", linewidth=1.2, alpha=0.85)
    ax1.text(4.12, 0.4038, "k=128 ≈ 有效秩 123.3\n(late 峰值 0.3964)", fontsize=7.9, color=C_TEAL, fontweight="bold")
    for xi, v1, v2 in zip(x_k, val_k, late_k):
        if xi in (0, 2, 4, 7):
            ax1.annotate(f"{v1:.4f}", (xi, v1), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7.6, color=C_NAVY, fontweight="bold")
            ax1.annotate(f"{v2:.4f}", (xi, v2), textcoords="offset points", xytext=(0, -13), ha="center", fontsize=7.6, color=C_CORAL, fontweight="bold")
    ax1.set_xticks(x_k)
    ax1.set_xticklabels(k_labels, fontsize=8.1)
    ax1.set_ylim(0.376, 0.423)
    ax1.set_xlabel("中心化后保留的主成分维数 k（仅 14 个模型参数）")
    ax1.set_ylabel("宏平均 nDCG@10")
    ax1.set_title("（a）去均值各向同性化与 PCA-k 截断的跨日泛化曲线", pad=8, fontweight="bold")
    ax1.legend(loc="lower right", fontsize=7.4, ncol=1)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel (b): Learned L2 spectral diagonal magnitudes |delta_k| by principal-axis bands
    delta_384 = np.abs(np.array(p2["l2_spectral_delta"]))
    delta_128 = np.abs(np.array(p2g["pca128_supervised"]["PCA128_L2"]["delta_diag_128"]))
    bands = [("前16轴\n(信号75.9%)", 0, 16), ("17-32轴\n(信号12.4%)", 16, 32), ("33-64轴\n(信号2.4%)", 32, 64), ("65-128轴\n(尾部)", 64, 128), ("129-384轴\n(后256尾维)", 128, 384)]
    m_raw = [float(delta_384[a:b].mean()) for _, a, b in bands]
    m_128 = [float(delta_128[a:b].mean()) if b <= 128 else 0.0 for _, a, b in bands]
    xb = np.arange(len(bands))
    wb = 0.36
    b1 = ax2.bar(xb - wb / 2, m_raw, width=wb, color=C_SLATE, label="原始空间 L2 (384 轴, li=1e-4)")
    b2 = ax2.bar(xb[:4] + wb / 2, m_128[:4], width=wb, color=C_TEAL, label="PCA128_L2 (前 128 轴, li=3e-3)")
    for xi, v in enumerate(m_raw):
        ax2.text(xi - wb / 2, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=7.4, color="#333333")
    for xi, v in enumerate(m_128[:4]):
        ax2.text(xi + wb / 2, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=C_NAVY)
    ax2.set_xticks(xb)
    ax2.set_xticklabels([x[0] for x in bands], fontsize=7.9)
    ax2.set_ylim(0, max(max(m_raw), max(m_128)) * 1.24)
    ax2.set_ylabel("学得主轴微调权重均值 |δ_k|")
    ax2.set_title("（b）L2 谱对角微调幅度沿主轴的衰减结构（呼应 P1 图 3a）", pad=8, fontweight="bold")
    ax2.legend(loc="upper right", fontsize=7.6)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout(w_pad=2.1)
    fig.savefig(FIG_DIR / "fig1_p2_geometry_and_spectrum.png")
    fig.savefig(FIG_DIR / "fig1_p2_geometry_and_spectrum.pdf")
    plt.close(fig)

    # ==================================================================
    # P2 Fig 2: Model Selection Spectrum (dev_val vs untouched dev_late) + Paired CIs
    # ==================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.45), gridspec_kw={"width_ratios": [1.18, 1.05]})

    spec_rows = [
        ("L0_raw\n(14参)", l0_val, l0_late, p2["full_models"]["L0"]["train_eval"]["gen_gap_nDCG10"]),
        ("L1\n(398参)", p2["full_models"]["L1"]["val"]["nDCG@10"], p2["dev_late_eval"]["locked_2day_ahead"]["L1"]["nDCG@10"], p2["full_models"]["L1"]["train_eval"]["gen_gap_nDCG10"]),
        ("L2\n(782参)", p2["full_models"]["L2"]["val"]["nDCG@10"], p2["dev_late_eval"]["locked_2day_ahead"]["L2"]["nDCG@10"], p2["full_models"]["L2"]["train_eval"]["gen_gap_nDCG10"]),
        ("L3_bilin\n(25.0K)", p2["l3_bilin_ranks"]["L3_bilin_r32"]["val"]["nDCG@10"], p2["dev_late_eval"]["locked_2day_ahead"]["L3_bilin_r32"]["nDCG@10"], p2["l3_bilin_ranks"]["L3_bilin_r32"]["train_eval"]["gen_gap_nDCG10"]),
        ("L3_res\n(49.6K)", p2["l3_res_ranks"]["L3_res_r64"]["val"]["nDCG@10"], p2["dev_late_eval"]["locked_2day_ahead"]["L3_res_r64"]["nDCG@10"], p2["l3_res_ranks"]["L3_res_r64"]["train_eval"]["gen_gap_nDCG10"]),
        ("Center384\n(14参)", p2g["pca_sweep"]["Center_384"]["val"]["nDCG@10"], p2g["pca_sweep"]["Center_384"]["late_2d"]["nDCG@10"], p2g["pca_sweep"]["Center_384"]["gen_gap_nDCG10"]),
        ("PCA_128\n(14参)", p2g["pca_sweep"]["PCA_128"]["val"]["nDCG@10"], p2g["pca_sweep"]["PCA_128"]["late_2d"]["nDCG@10"], p2g["pca_sweep"]["PCA_128"]["gen_gap_nDCG10"]),
        ("PCA128_L2\n(270参)", p2g["pca128_supervised"]["PCA128_L2"]["val"]["nDCG@10"], p2g["pca128_supervised"]["PCA128_L2"]["late_2d"]["nDCG@10"], p2g["pca128_supervised"]["PCA128_L2"]["gen_gap_nDCG10"]),
    ]
    xs = np.arange(len(spec_rows))
    ws = 0.36
    v_vals = [r[1] for r in spec_rows]
    l_vals = [r[2] for r in spec_rows]
    ax1.bar(xs - ws / 2, v_vals, width=ws, color=C_NAVY, label="固定验证集 dev_val (11/13)")
    ax1.bar(xs + ws / 2, l_vals, width=ws, color=C_CORAL, label="封存较晚日 dev_late (11/14, 2日锁定)")
    ax1.axhline(l0_val, color=C_NAVY, linestyle=":", linewidth=1.0, alpha=0.6)
    ax1.axhline(l0_late, color=C_CORAL, linestyle=":", linewidth=1.0, alpha=0.6)
    for xi, vv, lv in zip(xs, v_vals, l_vals):
        ax1.text(xi - ws / 2, vv + 0.0012, f"{vv:.3f}", ha="center", va="bottom", fontsize=6.9, color=C_NAVY, fontweight="bold")
        ax1.text(xi + ws / 2, lv + 0.0012, f"{lv:.3f}", ha="center", va="bottom", fontsize=6.9, color=C_CORAL, fontweight="bold")
    ax1.set_xticks(xs)
    ax1.set_xticklabels([r[0] for r in spec_rows], fontsize=7.6)
    ax1.set_ylim(0.376, 0.427)
    ax1.set_ylabel("宏平均 nDCG@10")
    ax1.set_title("（a）全复杂度谱在 dev_val 与未触碰 dev_late 上的表现对比", pad=8, fontweight="bold")
    ax1.legend(loc="upper left", fontsize=7.6)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel (b): Paired 95% CI forest plot relative to L0_raw on BOTH dev_val & dev_late
    ci_rows = [
        ("L1 (398参)", p2["paired_val"]["L1_minus_L0"]["nDCG10"], p2["dev_late_paired"]["L1_minus_L0"]["nDCG10"]),
        ("L2 (782参)", p2["paired_val"]["L2_minus_L0"]["nDCG10"], p2["dev_late_paired"]["L2_minus_L0"]["nDCG10"]),
        ("L3_bilin (25K)", p2["paired_val"]["L3_bilin_r32_minus_L0"]["nDCG10"], p2["dev_late_paired"]["L3_bilin_r32_minus_L0"]["nDCG10"]),
        ("L3_res (49.6K)", p2["paired_val"]["L3_res_r64_minus_L0"]["nDCG10"], p2["dev_late_paired"]["L3_res_r64_minus_L0"]["nDCG10"]),
        ("Center_384 (14参)", p2g["paired_geo"]["val"]["Center_384_minus_L0_raw"]["nDCG10"], p2g["paired_geo"]["late_2d"]["Center_384_minus_L0_raw"]["nDCG10"]),
        ("PCA_128 (14参)", p2g["paired_geo"]["val"]["PCA_128_minus_L0_raw"]["nDCG10"], p2g["paired_geo"]["late_2d"]["PCA_128_minus_L0_raw"]["nDCG10"]),
        ("PCA128_L2 (270参)", p2g["paired_geo"]["val"]["PCA128_L2_minus_L0_raw"]["nDCG10"], p2g["paired_geo"]["late_2d"]["PCA128_L2_minus_L0_raw"]["nDCG10"]),
    ]
    yc = np.arange(len(ci_rows))
    ax2.axvline(0.0, color="#333333", linestyle="--", linewidth=1.0)
    for i, (lbl, cv, cl) in enumerate(ci_rows):
        ax2.errorbar(cv["mean"], i - 0.14, xerr=[[cv["mean"] - cv["ci_low"]], [cv["ci_high"] - cv["mean"]]],
                     fmt="o", color=C_NAVY, ecolor=C_NAVY, elinewidth=1.6, capsize=3, markersize=5.2,
                     label="dev_val (11/13)" if i == 0 else None)
        ax2.errorbar(cl["mean"], i + 0.14, xerr=[[cl["mean"] - cl["ci_low"]], [cl["ci_high"] - cl["mean"]]],
                     fmt="s", color=C_CORAL, ecolor=C_CORAL, elinewidth=1.6, capsize=3, markersize=5.0,
                     label="dev_late (11/14 锁定)" if i == 0 else None)
    ax2.set_yticks(yc)
    ax2.set_yticklabels([r[0] for r in ci_rows], fontsize=8.1)
    ax2.invert_yaxis()
    ax2.set_xlim(-0.0115, 0.0140)
    ax2.set_xlabel("相对 L0_raw 的 ΔnDCG@10（95% 读者聚类 CI）")
    ax2.set_title("（b）相对基线的配对增益与跨日稳健性检验", pad=8, fontweight="bold")
    ax2.legend(loc="lower left", fontsize=7.6)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout(w_pad=2.1)
    fig.savefig(FIG_DIR / "fig2_p2_model_selection_and_late.png")
    fig.savefig(FIG_DIR / "fig2_p2_model_selection_and_late.pdf")
    plt.close(fig)

    # ==================================================================
    # P2 Fig 3: Full vs Last-5 History & Subgroup Breakdown (Seen/Unseen, Cold/Warm, Hist Len)
    # ==================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.35), gridspec_kw={"width_ratios": [1.08, 1.15]})

    fl_rows = [
        ("L0_raw\n(14参)", l0_val, p2["last5_models"]["L0"]["val"]["nDCG@10"]),
        ("L2\n(782参)", p2["full_models"]["L2"]["val"]["nDCG@10"], p2["last5_models"]["L2"]["val"]["nDCG@10"]),
        ("L3_res\n(49.6K)", p2["l3_res_ranks"]["L3_res_r64"]["val"]["nDCG@10"], p2["last5_models"]["L3_res_r64"]["val"]["nDCG@10"]),
        ("PCA_128\n(14参)", p2g["pca_sweep"]["PCA_128"]["val"]["nDCG@10"], p2g["last5_geo"]["PCA_128"]["val"]["nDCG@10"]),
        ("PCA128_L1\n(142参)", p2g["pca128_supervised"]["PCA128_L1"]["val"]["nDCG@10"], p2g["last5_geo"]["PCA128_L1"]["val"]["nDCG@10"]),
        ("PCA128_L2\n(270参)", p2g["pca128_supervised"]["PCA128_L2"]["val"]["nDCG@10"], p2g["last5_geo"]["PCA128_L2"]["val"]["nDCG@10"]),
    ]
    xf = np.arange(len(fl_rows))
    wf = 0.35
    ax1.bar(xf - wf / 2, [r[1] for r in fl_rows], width=wf, color=C_NAVY, label="完整阅读历史 (Full)")
    ax1.bar(xf + wf / 2, [r[2] for r in fl_rows], width=wf, color=C_GOLD, label="仅保留末 5 条历史 (Last-5)")
    for xi, vf, v5 in zip(xf, [r[1] for r in fl_rows], [r[2] for r in fl_rows]):
        ax1.text(xi - wf / 2, vf + 0.0018, f"{vf:.3f}", ha="center", va="bottom", fontsize=7.2, color=C_NAVY, fontweight="bold")
        ax1.text(xi + wf / 2 + 0.08, v5 + 0.0018, f"{v5:.3f}\n({v5 - vf:+.3f})", ha="center", va="bottom", fontsize=6.5, color="#8A6100", fontweight="bold")
    ax1.set_xticks(xf)
    ax1.set_xticklabels([r[0] for r in fl_rows], fontsize=7.9)
    ax1.set_ylim(0.355, 0.438)
    ax1.set_ylabel("固定验证集 dev_val nDCG@10")
    ax1.set_title("（a）完整阅读历史 vs 仅用末 5 条历史（截断均暴跌 0.027–0.030）", pad=8, fontweight="bold")
    ax1.legend(loc="upper left", fontsize=7.8)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel (b): Subgroup breakdown comparing L0_raw vs PCA_128 vs PCA128_L2 on dev_val
    sg = p2g["subgroups"]
    sg_keys = [
        ("已见读者\nseen (75.8%)", "val_seen"),
        ("未见读者\nunseen (24.2%)", "val_unseen"),
        ("含冷启动点击\n(N=3,866)", "val_cold"),
        ("仅热启动点击\n(N=2,461)", "val_warm"),
        ("短历史\n1-5条", "val_hist1_5"),
        ("中历史\n6-20条", "val_hist6_20"),
        ("长历史\n>20条", "val_hist_gt20"),
    ]
    xg = np.arange(len(sg_keys))
    wg = 0.26
    ax2.bar(xg - wg, [sg["L0_raw"][k] for _, k in sg_keys], width=wg, color=C_SLATE, label="L0_raw (14参)")
    ax2.bar(xg, [sg["PCA_128"][k] for _, k in sg_keys], width=wg, color=C_TEAL, label="PCA_128 (14参)")
    ax2.bar(xg + wg, [sg["PCA128_L2"][k] for _, k in sg_keys], width=wg, color=C_CORAL, label="PCA128_L2 (270参)")
    for xi, (_, k) in enumerate(sg_keys):
        d = sg["PCA128_L2"][k] - sg["L0_raw"][k]
        ax2.text(xi + wg, sg["PCA128_L2"][k] + 0.002, f"{d:+.3f}", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=C_CORAL)
    ax2.set_xticks(xg)
    ax2.set_xticklabels([x[0] for x in sg_keys], fontsize=7.6)
    ax2.set_ylim(0.360, 0.462)
    ax2.set_ylabel("子群宏平均 nDCG@10")
    ax2.set_title("（b）最终方案在读者可见性、冷热启动与历史长度上的分群增益", pad=8, fontweight="bold")
    ax2.legend(loc="upper right", fontsize=7.6)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout(w_pad=2.1)
    fig.savefig(FIG_DIR / "fig3_p2_history_and_subgroups.png")
    fig.savefig(FIG_DIR / "fig3_p2_history_and_subgroups.pdf")
    plt.close(fig)

    # ==================================================================
    # P3 Fig 1: Data Scaling Curves (15% / 35% / 100%) & Generalization Gap
    # ==================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4), gridspec_kw={"width_ratios": [1.18, 1.05]})
    fracs = ["15pct", "35pct", "100pct"]
    xf3 = np.array([0, 1, 2])
    x3_labels = ["15%\n(2,898 展示\nunseen 71.0%)", "35%\n(6,762 展示\nunseen 50.6%)", "100%\n(19,321 展示\nunseen 24.2%)"]
    sc = p3["scaling_summary"]

    curve_specs = [
        ("PCA128_L2", "PCA128_L2 (270参, P2最优)", C_CORAL, "o", "-", 2.3),
        ("PCA128_L1", "PCA128_L1 (142参)", C_GOLD, "D", "--", 1.8),
        ("PCA_128", "PCA_128 (14参, 零参几何)", C_TEAL, "^", "-", 2.1),
        ("L0_raw", "L0_raw (14参, 原始基线)", C_SLATE, "s", ":", 1.9),
        ("L2_raw", "L2_raw (782参, 未中心化)", "#5B6D92", "v", "--", 1.7),
        ("L3_res_r16", "L3_res_r16 (12.7K)", "#7A4988", "P", "-.", 1.9),
        ("L3_res_r64", "L3_res_r64 (49.6K)", C_NAVY, "X", "-", 2.1),
    ]
    for key, lbl, col, mk, ls, lw in curve_specs:
        means = [sc[f][key]["val_nDCG10_mean"] for f in fracs]
        stds = [sc[f][key]["val_nDCG10_std"] for f in fracs]
        ax1.errorbar(xf3, means, yerr=stds, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=6.0, capsize=3, label=lbl)
    ax1.annotate("高秩 L3_res 在 35% 跌破基线\n15% 暴跌至 0.3985（选模反转）",
                 xy=(0.03, sc["15pct"]["L3_res_r64"]["val_nDCG10_mean"]), xytext=(0.35, 0.3992),
                 arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=1.0), fontsize=7.6, color=C_NAVY, fontweight="bold")
    ax1.annotate("PCA128 家族 15% 仍稳守 0.4138\n(超 100% 原始基线 L0!)",
                 xy=(0.03, sc["15pct"]["PCA128_L2"]["val_nDCG10_mean"]), xytext=(0.25, 0.4163),
                 arrowprops=dict(arrowstyle="->", color=C_CORAL, lw=1.0), fontsize=7.6, color=C_CORAL, fontweight="bold")
    ax1.set_xticks(xf3)
    ax1.set_xticklabels(x3_labels, fontsize=8.0)
    ax1.set_xlim(-0.2, 2.25)
    ax1.set_ylim(0.3955, 0.4205)
    ax1.set_ylabel("固定验证集 dev_val nDCG@10（3 种子均值±SD）")
    ax1.set_title("（a）训练规模缩减下的学习曲线与高维选模反转", pad=8, fontweight="bold")
    ax1.legend(loc="lower right", fontsize=7.2, ncol=1)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel (b): Train-Val Generalization Gap across 15%, 35%, 100%
    gap_models = [("PCA_128\n(14参)", "PCA_128"), ("PCA128_L2\n(270参)", "PCA128_L2"), ("L2_raw\n(782参)", "L2_raw"), ("L3_res_r16\n(12.7K)", "L3_res_r16"), ("L3_res_r64\n(49.6K)", "L3_res_r64")]
    xg3 = np.arange(len(gap_models))
    wg3 = 0.25
    g15 = [sc["15pct"][k]["gen_gap_mean"] for _, k in gap_models]
    g35 = [sc["35pct"][k]["gen_gap_mean"] for _, k in gap_models]
    g100 = [sc["100pct"][k]["gen_gap_mean"] for _, k in gap_models]
    ax2.bar(xg3 - wg3, g15, width=wg3, color=C_CORAL, label="15% 训练 (2,898 展示)")
    ax2.bar(xg3, g35, width=wg3, color=C_GOLD, label="35% 训练 (6,762 展示)")
    ax2.bar(xg3 + wg3, g100, width=wg3, color=C_NAVY, label="100% 训练 (19,321 展示)")
    for xi, v15 in enumerate(g15):
        ax2.text(xi - wg3 - 0.02, v15 + 0.003, f"+{v15:.3f}", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=C_CORAL)
    ax2.set_xticks(xg3)
    ax2.set_xticklabels([x[0] for x in gap_models], fontsize=7.9)
    ax2.set_ylim(0, max(g15) * 1.18)
    ax2.set_ylabel("训练—验证泛化差距（Train − Val nDCG@10）")
    ax2.set_title("（b）小样本高维方差膨胀：复杂度越高泛化差距越大", pad=8, fontweight="bold")
    ax2.legend(loc="upper left", fontsize=7.8)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout(w_pad=2.1)
    fig.savefig(FIG_DIR / "fig1_p3_scaling_curves.png")
    fig.savefig(FIG_DIR / "fig1_p3_scaling_curves.pdf")
    plt.close(fig)

    # ==================================================================
    # P3 Fig 2: Small-Sample Adjustments Before vs. After (15% & 35%)
    # ==================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4), gridspec_kw={"width_ratios": [1.12, 1.12]})
    adj15 = p3["adjustments"]["15pct"]
    adj35 = p3["adjustments"]["35pct"]

    adj_specs = [
        ("Before_L3_r64", "调整前: 高秩 L3_r64", C_SLATE),
        ("Adj1_L3_StrongReg_r4", "调参+降秩: L3_r4+强正则", "#5C8E9B"),
        ("Before_PCA128_L2", "P2方案: PCA128_L2 (原参)", C_NAVY),
        ("Adj4_PCA128_L2_Combined", "调整: PCA128_L2 强正则+平滑", C_TEAL),
        ("Adj5_StepDown_PCA128", "退阶: PCA_128 + 平滑 (14参)", C_CORAL),
    ]

    for ax, adj_d, title_s, xlim_s in [
        (ax1, adj15, "（a）15% 小样本（2,898 展示）调整前后对比", (0.392, 0.422)),
        (ax2, adj35, "（b）35% 样本（6,762 展示）调整前后对比", (0.401, 0.423)),
    ]:
        ya = np.arange(len(adj_specs))
        means = [adj_d[k]["val_nDCG10_mean"] for k, _, _ in adj_specs]
        stds = [adj_d[k]["val_nDCG10_std"] for k, _, _ in adj_specs]
        gaps = [adj_d[k]["gen_gap_mean"] for k, _, _ in adj_specs]
        cols = [c for _, _, c in adj_specs]
        bars = ax.barh(ya, means, xerr=stds, color=cols, height=0.56, capsize=3, error_kw={"ecolor": "#222222", "lw": 1.1})
        ax.set_yticks(ya)
        ax.set_yticklabels([lbl for _, lbl, _ in adj_specs], fontsize=8.1)
        ax.invert_yaxis()
        ax.set_xlim(*xlim_s)
        ax.set_xlabel("固定验证集 dev_val nDCG@10（3 种子均值±SD，右注泛化差距）")
        ax.set_title(title_s, pad=8, fontweight="bold")
        for b, m, s, g in zip(bars, means, stds, gaps):
            ax.text(m + s + 0.0007, b.get_y() + b.get_height() / 2, f"{m:.4f}±{s:.4f} (gap {g:+.3f})",
                    va="center", ha="left", fontsize=7.3, color="#1F1F1F")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout(w_pad=2.2)
    fig.savefig(FIG_DIR / "fig2_p3_adjustments_before_after.png")
    fig.savefig(FIG_DIR / "fig2_p3_adjustments_before_after.pdf")
    plt.close(fig)

    print("All 5 Problem 2 & Problem 3 publication figures saved to", FIG_DIR)


if __name__ == "__main__":
    main()
