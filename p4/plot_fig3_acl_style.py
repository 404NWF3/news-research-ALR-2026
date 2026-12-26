"""Render Figure 3 in the exact broken-y-axis 4-metric aesthetic of An et al. (ACL 2019) Fig. 8.

Reads: p4_work/results/p4_masking_grid.json
Outputs:
- p4_work/figures/fig3_p4_masking_ablation.png (300 DPI)
- p4_work/figures/fig3_p4_masking_ablation.pdf (vector)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

P4_DIR = Path(__file__).resolve().parent
GRID_PATH = P4_DIR / "results" / "p4_masking_grid.json"
FIG_DIR = P4_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Exact ACL 2019 Fig. 8 color & marker palette
COL_AUC = "#226060"     # deep teal
COL_MRR = "#C76E1C"     # warm ochre-orange
COL_N5 = "#4B86B4"      # steel blue
COL_N10 = "#C85046"     # coral red


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.8,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.size": 3.2,
            "ytick.major.size": 3.2,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
        }
    )


def draw_panel(fig, outer_spec, mode_data: dict, panel_label: str, y_lims: dict, show_ylabel: bool = True) -> None:
    """Draw one 3-band broken-y-axis panel matching ACL 2019 Fig. 8."""
    gs = gridspec.GridSpecFromSubplotSpec(
        3, 1, subplot_spec=outer_spec, height_ratios=[1.0, 1.0, 1.75], hspace=0.14
    )
    ax_top = fig.add_subplot(gs[0])
    ax_mid = fig.add_subplot(gs[1], sharex=ax_top)
    ax_bot = fig.add_subplot(gs[2], sharex=ax_top)

    ps = np.array([round(0.1 * k, 1) for k in range(10)], dtype=np.float64)

    def extract(metric: str):
        means = np.array([100.0 * mode_data[f"{p:.1f}"][metric]["mean"] for p in ps])
        # Use +/- 1 reader-clustered SE (clean visual scale matching ACL 2019 error bars; noted in caption)
        errs = np.array([100.0 * mode_data[f"{p:.1f}"][metric]["se"] for p in ps])
        return means, errs

    auc_m, auc_e = extract("AUC")
    mrr_m, mrr_e = extract("MRR")
    n5_m, n5_e = extract("nDCG@5")
    n10_m, n10_e = extract("nDCG@10")

    eb_kw = dict(linewidth=1.05, elinewidth=0.85, capsize=2.5, capthick=0.8)

    h_auc = ax_top.errorbar(
        ps, auc_m, yerr=auc_e, color=COL_AUC, marker="o", markersize=4.8,
        markerfacecolor=COL_AUC, markeredgecolor=COL_AUC, label="AUC", **eb_kw
    )
    h_n10 = ax_mid.errorbar(
        ps, n10_m, yerr=n10_e, color=COL_N10, marker="x", markersize=5.4,
        markeredgewidth=1.1, label="nDCG@10", **eb_kw
    )
    h_mrr = ax_bot.errorbar(
        ps, mrr_m, yerr=mrr_e, color=COL_MRR, marker="s", markersize=4.6,
        markerfacecolor=COL_MRR, markeredgecolor=COL_MRR, label="MRR", **eb_kw
    )
    h_n5 = ax_bot.errorbar(
        ps, n5_m, yerr=n5_e, color=COL_N5, marker="o", markersize=4.8,
        markerfacecolor="#7AAED1", markeredgecolor=COL_N5, markeredgewidth=0.9,
        label="nDCG@5", **eb_kw
    )

    # Set limits and crisp horizontal gridlines (exact ACL 2019 %.1f ticks, clear of break bars)
    ax_top.set_ylim(64.2, 67.2)
    ax_top.set_yticks([65.0, 66.0])
    ax_mid.set_ylim(37.6, 40.3)
    ax_mid.set_yticks([38.5, 39.5])
    ax_bot.set_ylim(31.6, 36.6)
    ax_bot.set_yticks([32.0, 33.0, 34.0, 35.0, 36.0])

    for ax in (ax_top, ax_mid, ax_bot):
        ax.yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%.1f"))
        ax.set_xlim(-0.08, 0.98)
        ax.set_xticks([0.0, 0.3, 0.6, 0.9])
        ax.yaxis.grid(True, linestyle="--", linewidth=0.55, color="#D6DADB")
        ax.xaxis.grid(False)
        ax.set_axisbelow(True)

    # Spine & tick styling for broken y-axis
    ax_top.spines["bottom"].set_visible(False)
    ax_top.tick_params(axis="x", which="both", top=True, bottom=False, labelbottom=False)
    ax_mid.spines["top"].set_visible(False)
    ax_mid.spines["bottom"].set_visible(False)
    ax_mid.tick_params(axis="x", which="both", top=False, bottom=False, labelbottom=False)
    ax_bot.spines["top"].set_visible(False)
    ax_bot.tick_params(axis="x", which="both", top=False, bottom=True, labelbottom=True)
    ax_bot.set_xticklabels(["0.0", "0.3", "0.6", "0.9"])
    ax_bot.set_xlabel("长期用户表征随机掩码概率 p", fontsize=9.5, labelpad=5)
    if show_ylabel:
        ax_mid.set_ylabel("验证集宏平均指标（%）", fontsize=9.5, labelpad=11)

    # Draw horizontal double break ticks `===` on left & right spines (matching ACL 2019 Fig. 8)
    dx = 0.042
    for ax_upper, ax_lower in ((ax_top, ax_mid), (ax_mid, ax_bot)):
        for x_edge in (0.0, 1.0):
            ax_upper.plot(
                [x_edge - dx, x_edge + dx], [0.0, 0.0],
                transform=ax_upper.transAxes, color="#222222", linewidth=0.9, clip_on=False
            )
            ax_lower.plot(
                [x_edge - dx, x_edge + dx], [1.0, 1.0],
                transform=ax_lower.transAxes, color="#222222", linewidth=0.9, clip_on=False
            )

    # Top boxed legend across all 4 metrics (exact order: AUC, MRR, nDCG@5, nDCG@10)
    handles = [h_auc[0], h_mrr[0], h_n5[0], h_n10[0]]
    labels = ["AUC", "MRR", "nDCG@5", "nDCG@10"]
    leg = ax_top.legend(
        handles, labels,
        loc="lower center", bbox_to_anchor=(0.5, 1.07),
        ncol=4, frameon=True, fancybox=False,
        edgecolor="#444444", facecolor="#FFFFFF",
        fontsize=8.5, handlelength=1.4, columnspacing=0.95, handletextpad=0.38, borderpad=0.36
    )
    leg.get_frame().set_linewidth(0.75)

    # Panel caption below x-axis (matching Chinese bold style of other figures)
    ax_bot.text(
        0.5, -0.34, panel_label,
        transform=ax_bot.transAxes, ha="center", va="top", fontsize=10.0, fontweight="bold"
    )


def compute_shared_ylims(grid: dict) -> dict:
    """Compute tight, clean shared y-axis limits across both panels."""
    def vals_for(metric: str):
        lo, hi = 1e9, -1e9
        for mode in ("lstur_ini", "lstur_con"):
            for k, d in grid[mode].items():
                m = 100.0 * d[metric]["mean"]
                e = 100.0 * d[metric]["se"]
                lo = min(lo, m - e)
                hi = max(hi, m + e)
        return lo, hi

    a_lo, a_hi = vals_for("AUC")
    n10_lo, n10_hi = vals_for("nDCG@10")
    mrr_lo, mrr_hi = vals_for("MRR")
    n5_lo, n5_hi = vals_for("nDCG@5")
    b_lo, b_hi = min(mrr_lo, n5_lo), max(mrr_hi, n5_hi)

    return {
        "top": (np.floor((a_lo - 0.25) * 2) / 2, np.ceil((a_hi + 0.25) * 2) / 2),
        "mid": (np.floor((n10_lo - 0.25) * 2) / 2, np.ceil((n10_hi + 0.25) * 2) / 2),
        "bot": (np.floor((b_lo - 0.35) * 2) / 2, np.ceil((b_hi + 0.35) * 2) / 2),
    }


def main() -> None:
    configure_style()
    grid = json.loads(GRID_PATH.read_text(encoding="utf-8"))
    y_lims = compute_shared_ylims(grid)

    fig = plt.figure(figsize=(11.0, 4.95))
    outer = gridspec.GridSpec(1, 2, wspace=0.20)
    draw_panel(fig, outer[0], grid["lstur_ini"], "（a）LSTUR-ini（初始化融合）", y_lims, show_ylabel=True)
    draw_panel(fig, outer[1], grid["lstur_con"], "（b）LSTUR-con（拼接融合）", y_lims, show_ylabel=False)

    fig.subplots_adjust(top=0.87, bottom=0.16, left=0.07, right=0.97)
    fig.savefig(FIG_DIR / "fig3_p4_masking_ablation.png")
    fig.savefig(FIG_DIR / "fig3_p4_masking_ablation.pdf")
    plt.close(fig)
    print("Saved ACL 2019 Fig. 8 style figure ->", FIG_DIR / "fig3_p4_masking_ablation.png")


if __name__ == "__main__":
    main()
