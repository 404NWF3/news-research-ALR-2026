"""Generate publication-quality dual-panel figure for Sealed Blind Evaluation on E1 & E2 (2019-11-15).

Panel (a): Locked one-shot blind test on E1 (12.5% seen) & E2 (0.0% seen) across 8 locked models
           (Full 6-day dev refit, plus subgroup callout: cold_click +0.0042/+0.0041 vs warm_only -0.0191/-0.0190).
Panel (b): Exact 7-day (11/09-11/15) post-mortem mechanism diagnosis:
           Daily within-impression mainstream centrality d(e^T mu) vs. Center - Raw nDCG@10,
           visually explaining why hard-centering won 6/6 development days yet reversed on 11/15!

Saves:
  - p2_p3_work/figures/fig_final_e1_e2.{png,pdf}
  - final_report/figures/fig_final_e1_e2.pdf
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

WORK_DIR = Path(__file__).resolve().parent
PROJ_DIR = WORK_DIR.parent
RES_DIR = WORK_DIR / "results"
FIG_DIR = WORK_DIR / "figures"
FINAL_FIG_DIR = PROJ_DIR / "final_report" / "figures"
FIG_DIR.mkdir(exist_ok=True)
FINAL_FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

TEAL = "#1F3B4D"
BLUE = "#2B6CB0"
CORAL = "#D95F43"
AMBER = "#D69E2E"
GREEN = "#2E7D5B"
SLATE = "#64748B"
LIGHT_BG = "#F8FAFC"


def main() -> None:
    d = json.loads((RES_DIR / "final_e1_e2_results.json").read_text(encoding="utf-8"))
    m6 = d["full_dev_6days"]["models"]
    sg = d["full_dev_6days"]["subgroups"]

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.7), dpi=220)
    fig.patch.set_facecolor("white")

    # ---------------- Panel (a): E1 vs E2 Locked Blind Test ----------------
    ax = axes[0]
    ax.set_facecolor(LIGHT_BG)
    keys = ["P1_M3b", "L0_raw", "Center_384", "PCA_128", "PCA128_L1", "PCA128_L2", "L3_res_r64", "P4_ResSTUR_Beh9"]
    labels = [
        "P1 M3b\n(14参)",
        "L0_raw\n(14参)",
        "Center\n(14参)",
        "PCA128\n(14参)",
        "P128_L1\n(142参)",
        "P128_L2\n(270参)",
        "L3_r64\n(4.96万)",
        "ResSTUR\n(2.66万)",
    ]
    e1_vals = [m6[k]["E1"]["nDCG@10"] for k in keys]
    e2_vals = [m6[k]["E2"]["nDCG@10"] for k in keys]

    x = np.arange(len(keys))
    w = 0.36
    b1 = ax.bar(x - w / 2, e1_vals, width=w, color=BLUE, edgecolor="white", linewidth=0.7, label="E1（11/15，12.5%已见读者）")
    b2 = ax.bar(x + w / 2, e2_vals, width=w, color=TEAL, edgecolor="white", linewidth=0.7, label="E2（11/15，0.0%完全未见）")

    # Highlight PCA128_L2 and P1_M3b subtly
    b1[5].set_color(CORAL)
    b2[5].set_color("#A63A24")

    for i, (v1, v2) in enumerate(zip(e1_vals, e2_vals)):
        ax.text(x[i] - w / 2 - 0.03, v1 + 0.0007, f"{v1:.3f}", ha="center", va="bottom", fontsize=6.7, color=BLUE if i != 5 else CORAL, fontweight="bold" if i in (0, 5) else "normal")
        ax.text(x[i] + w / 2 + 0.03, v2 + 0.0007, f"{v2:.3f}", ha="center", va="bottom", fontsize=6.7, color=TEAL if i != 5 else "#A63A24", fontweight="bold" if i in (0, 5) else "normal")

    # Add inset callout box summarizing cold vs warm decomposition of PCA128_L2 - L0_raw
    c1 = sg["E1"]["cold_click"]["delta_PCA128L2_vs_L0"]
    c2 = sg["E2"]["cold_click"]["delta_PCA128L2_vs_L0"]
    w1 = sg["E1"]["warm_only"]["delta_PCA128L2_vs_L0"]
    w2 = sg["E2"]["warm_only"]["delta_PCA128L2_vs_L0"]
    note_txt = (
        f"PCA128_L2 − L0_raw 子群拆解：\n"
        f"• 冷启动点击(56.4%)：E1 {c1:+.4f}，E2 {c2:+.4f}（仍胜）\n"
        f"• 仅热启动(43.6%)：E1 {w1:+.4f}，E2 {w2:+.4f}（反转源）"
    )
    ax.text(
        0.02, 0.04, note_txt, transform=ax.transAxes, fontsize=7.6,
        va="bottom", ha="left", color=TEAL,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="white", edgecolor="#CBD5E1", alpha=0.95),
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.6)
    ax.set_ylim(0.392, 0.438)
    ax.set_ylabel("宏平均 nDCG@10（全开发集 6 天重训锁定）", fontsize=9.2, color=TEAL, fontweight="bold")
    ax.set_title("(a) 封存评估集 E1 与 E2 一次性盲测结果（8 个锁定方案）", fontsize=10.2, color=TEAL, fontweight="bold", pad=8)
    ax.grid(axis="y", linestyle="--", alpha=0.45, color="#CBD5E1")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.8)

    # ---------------- Panel (b): 7-Day Regime-Shift Diagnosis ----------------
    ax2 = axes[1]
    ax2.set_facecolor(LIGHT_BG)

    # Exact values computed from task-972 across all 6 development days + E1 & E2
    day_labels = ["11/09\n训", "11/10\n训", "11/11\n训", "11/12\n训", "11/13\n验证", "11/14\n较晚", "11/15\nE1", "11/15\nE2"]
    d_mu = np.array([+0.00988, -0.01442, +0.00416, -0.00008, +0.00642, +0.00600, +0.02268, +0.02357])
    cen_minus_raw = np.array([+0.0066, +0.0333, +0.0129, +0.0193, +0.0148, +0.0099, -0.0058, -0.0111])
    corr_r = float(np.corrcoef(d_mu, cen_minus_raw)[0, 1])

    xd = np.arange(len(day_labels))
    bar_colors = ["#94A3B8"] * 4 + [BLUE, BLUE, CORAL, "#A63A24"]
    bars = ax2.bar(xd, d_mu * 100, width=0.52, color=bar_colors, alpha=0.72, edgecolor="white", label=r"展示内主流中心度差 $\Delta(\mathbf{e}^\top\hat{\boldsymbol{\mu}})\times 100$")
    ax2.axhline(0.0, color="#64748B", linewidth=0.8)
    ax2.axvline(5.5, color=CORAL, linestyle=":", linewidth=1.2)
    ax2.text(5.6, 2.75, "11/15 封存盲测\n主流热点突变", fontsize=7.8, color=CORAL, fontweight="bold", ha="left", va="top")

    ax2.set_xticks(xd)
    ax2.set_xticklabels(day_labels, fontsize=8.0)
    ax2.set_ylabel(r"点击−未点击主流中心度 $\Delta(\mathbf{e}^\top\hat{\boldsymbol{\mu}})\times 100$", fontsize=8.8, color=SLATE, fontweight="bold")
    ax2.set_ylim(-2.1, 3.0)
    ax2.grid(axis="y", linestyle="--", alpha=0.4, color="#CBD5E1")
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)

    ax2_r = ax2.twinx()
    ax2_r.plot(xd, cen_minus_raw, color=GREEN, marker="o", linewidth=2.1, markersize=5.8, label=r"零参去均值净增（Center $-$ Raw nDCG@10）")
    ax2_r.axhline(0.0, color=GREEN, linestyle="--", linewidth=0.8, alpha=0.55)
    for i, val in enumerate(cen_minus_raw):
        off = 0.0024 if val >= 0 else -0.0036
        ax2_r.text(
            xd[i], val + off, f"{val:+.3f}", ha="center",
            va="bottom" if val >= 0 else "top", fontsize=7.4,
            color=GREEN if val >= 0 else CORAL, fontweight="bold",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.72, pad=0.6),
        )
    ax2_r.set_ylabel(r"零参去均值净增 $\Delta\mathrm{nDCG}@10$", fontsize=8.8, color=GREEN, fontweight="bold")
    ax2_r.set_ylim(-0.022, 0.042)
    ax2_r.spines["top"].set_visible(False)

    ax2.set_title(f"(b) 7 日跨日机制诊断：主流中心度突变解释 11/15 反转（$r={corr_r:.2f}$）", fontsize=10.0, color=TEAL, fontweight="bold", pad=8)

    # Combined legend
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="lower left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.5)

    plt.tight_layout(w_pad=2.2)
    out_png = FIG_DIR / "fig_final_e1_e2.png"
    out_pdf = FIG_DIR / "fig_final_e1_e2.pdf"
    fig.savefig(out_png, dpi=240, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    shutil.copy2(out_pdf, FINAL_FIG_DIR / "fig_final_e1_e2.pdf")
    plt.close(fig)
    print(f"Saved {out_png}, {out_pdf}, and {FINAL_FIG_DIR / 'fig_final_e1_e2.pdf'} | r={corr_r:.4f}")


if __name__ == "__main__":
    main()
