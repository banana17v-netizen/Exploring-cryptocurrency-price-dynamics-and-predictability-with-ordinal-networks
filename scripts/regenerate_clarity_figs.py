"""
regenerate_clarity_figs.py
Regenerates the three low-contrast figures with improved visual differentiation:
  - fig_pe_bootstrap_ci.png   (zoomed axis, sorted, color-coded)
  - fig_model_comparison.png  (zoomed axis, color vs random baseline)
  - fig_metrics_comparison.png (4-panel, zoomed axes, ETH highlighted)

Run: python scripts/regenerate_clarity_figs.py
"""

import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

ROOT = Path(__file__).parent.parent
DATA_DIR = ROOT / "data"

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Figure 1: PE Bootstrap CI  — zoomed, sorted, color-coded
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("Generating fig_pe_bootstrap_ci.png ...")

ci_df = pd.read_csv(DATA_DIR / "pe_bootstrap_ci.csv").sort_values("PE", ascending=True).reset_index(drop=True)

# Color: coins with wider CI (less precise / lower PE) shown in orange-red
pe_vals = ci_df["PE"].values
pe_norm = (pe_vals - pe_vals.min()) / (pe_vals.max() - pe_vals.min() + 1e-12)
bar_colors = plt.cm.RdYlGn(0.3 + 0.55 * pe_norm)   # red→yellow→green

fig, ax = plt.subplots(figsize=(11, 5))

y_pos = np.arange(len(ci_df))
xerr_lo = ci_df["PE"].values - ci_df["CI_low"].values
xerr_hi = ci_df["CI_high"].values - ci_df["PE"].values

ax.barh(y_pos, ci_df["PE"] - 0.993,          # plot as offset from zoom base
        left=0.993,
        xerr=[xerr_lo, xerr_hi],
        color=bar_colors, capsize=5, height=0.55,
        error_kw=dict(elinewidth=1.5, ecolor="black", capthick=1.5))

# PE=1 reference line
ax.axvline(1.0, color="#444", linestyle="--", lw=1.2, label="PE = 1.0 (perfect random)", zorder=5)

# Value labels inside / to the right of each CI upper bound
for i, row in ci_df.iterrows():
    ax.text(row["CI_high"] + 0.00005, i,
            f"PE={row['PE']:.5f}  CI=[{row['CI_low']:.5f}, {row['CI_high']:.5f}]",
            va="center", fontsize=8.5, color="#222")

ax.set_yticks(y_pos)
ax.set_yticklabels(ci_df["coin"], fontsize=12, fontweight="bold")
ax.set_xlabel("Permutation Entropy (PE)", fontsize=12)
ax.set_title(
    "Permutation Entropy with 95% Bootstrap CI\n"
    "(d=3, τ=1, N=1000 block bootstrap — axis zoomed to [0.993, 1.001])",
    fontsize=12, fontweight="bold"
)

# Zoom: show only the interesting range
x_lo = 0.9930
x_hi = 1.0015
ax.set_xlim(x_lo, x_hi)

# Shade the gap between best and worst
ax.axvspan(ci_df["PE"].min() - 0.0001, ci_df["PE"].max() + 0.0001,
           alpha=0.07, color="steelblue", label=f"PE range: {ci_df['PE'].max()-ci_df['PE'].min():.5f}")

ax.legend(fontsize=9, loc="lower right")
ax.grid(axis="x", alpha=0.3)
plt.tight_layout()

out = DATA_DIR / "fig_pe_bootstrap_ci.png"
plt.savefig(out, bbox_inches="tight", dpi=150)
plt.close()
print(f"  Saved {out.name} ({out.stat().st_size // 1024} KB)")

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Figure 2: Model Comparison — zoomed, colored by direction vs 0.5
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("Generating fig_model_comparison.png ...")

wf = pd.read_csv(DATA_DIR / "walkforward_results.csv").rename(
    columns={"acc": "Accuracy", "auc": "AUC", "f1": "F1"})
bl = pd.read_csv(DATA_DIR / "baseline_results.csv").rename(
    columns={"acc": "Accuracy", "auc": "AUC", "f1": "F1"})

oos = pd.concat([wf, bl], ignore_index=True)
model_summary = oos.groupby("model")[["Accuracy", "AUC", "F1"]].mean().reset_index()

# Fixed display order: ordinal models first, ARIMA last
model_order = ["LogReg_ordinal", "GBM_ordinal", "MLP_ordinal", "RF_ordinal", "ARIMA(1,0,1)"]
model_order = [m for m in model_order if m in model_summary["model"].values]
model_summary = model_summary.set_index("model").loc[model_order].reset_index()

RANDOM = 0.50
metrics_cfg = [
    ("Accuracy", 0.484, 0.520),
    ("AUC",      0.484, 0.528),
    ("F1",       0.484, 0.640),
]

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

for ax, (metric, xlo, xhi) in zip(axes, metrics_cfg):
    vals = model_summary[metric].values
    colors = ["#2ecc71" if v >= RANDOM else "#e74c3c" for v in vals]

    bars = ax.barh(model_summary["model"], vals, color=colors, height=0.55, edgecolor="white", linewidth=0.5)

    ax.axvline(RANDOM, color="#333", linestyle="--", lw=1.5, label="Random baseline (0.50)", zorder=5)

    # Value labels
    for bar, v in zip(bars, vals):
        offset = 0.0005
        ha = "left"
        ax.text(v + offset, bar.get_y() + bar.get_height() / 2,
                f"{v:.3f}", va="center", fontsize=9, fontweight="bold")

    ax.set_xlim(xlo, xhi)
    ax.set_xlabel(metric, fontsize=11)
    ax.set_title(f"Mean {metric} (all coins)", fontsize=11, fontweight="bold")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(fontsize=8)

    # Shade the "above random" region
    ax.axvspan(RANDOM, xhi, alpha=0.05, color="green")
    ax.axvspan(xlo, RANDOM, alpha=0.05, color="red")

# Color legend
green_patch = mpatches.Patch(color="#2ecc71", label="Above random (>0.50)")
red_patch   = mpatches.Patch(color="#e74c3c", label="Below random (<0.50)")
fig.legend(handles=[green_patch, red_patch], loc="lower center", ncol=2,
           fontsize=9, bbox_to_anchor=(0.5, -0.04))

fig.suptitle(
    "Out-of-Sample Performance: Ordinal Network Models vs ARIMA Baseline\n"
    "(axes zoomed — all values cluster near 0.50; no model beats random significantly)",
    fontsize=12, fontweight="bold"
)
plt.tight_layout()

out = DATA_DIR / "fig_model_comparison.png"
plt.savefig(out, bbox_inches="tight", dpi=150)
plt.close()
print(f"  Saved {out.name} ({out.stat().st_size // 1024} KB)")

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Figure 3: Network Metrics — 4-panel, zoomed, ETH highlighted
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("Generating fig_metrics_comparison.png ...")

static_df = pd.read_csv(DATA_DIR / "network_metrics_static.csv").sort_values("coin").reset_index(drop=True)

# density=0.600 and mean_pagerank=0.167 are identical for all coins (d=3 fully-connected)
# → drop these uninformative panels; note them in the figure title instead
FOUR_METRICS = [
    ("PE",              "Permutation Entropy",   0.9990, 1.0005, True),
    ("NE",              "Normalised Entropy",     0.9990, 1.0005, True),
    ("spectral_gap",    "Spectral Gap Δλ",   0.475,  0.545,  False),
    ("max_betweenness", "Max Betweenness",         0.185,  0.260,  False),
]

fig, axes = plt.subplots(2, 2, figsize=(14, 9))

for ax, (metric, label, ylo, yhi, add_ref) in zip(axes.flat, FOUR_METRICS):
    coins  = static_df["coin"].values
    vals   = static_df[metric].values
    colors = ["#e31a1c" if c == "ETH" else "steelblue" for c in coins]

    bars = ax.bar(coins, vals, color=colors, edgecolor="white", linewidth=0.5, width=0.6)

    # Zoom y-axis
    ax.set_ylim(ylo, yhi)

    # Value labels on top of each bar
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2,
                v + (yhi - ylo) * 0.008,
                f"{v:.4f}" if metric in ("PE", "NE") else f"{v:.3f}",
                ha="center", va="bottom", fontsize=8.5)

    # Reference line for PE/NE at 1.0
    if add_ref:
        ax.axhline(1.0, color="#555", linestyle="--", lw=1.0, alpha=0.7, label="PE=1 (perfect random)")
        ax.legend(fontsize=8)

    # Highlight ETH label
    for tick, coin in zip(ax.get_xticklabels(), coins):
        tick.set_color("#e31a1c" if coin == "ETH" else "black")
        tick.set_fontweight("bold" if coin == "ETH" else "normal")

    # Cross-coin range annotation
    rng = vals.max() - vals.min()
    ax.annotate(f"Range: {rng:.5f}" if metric in ("PE","NE") else f"Range: {rng:.4f}",
                xy=(0.02, 0.96), xycoords="axes fraction",
                fontsize=8, va="top",
                bbox=dict(fc="white", ec="gray", alpha=0.7, boxstyle="round,pad=0.2"))

    ax.set_title(label, fontsize=12, fontweight="bold")
    ax.set_ylabel(label, fontsize=10)
    ax.grid(axis="y", alpha=0.25)
    ax.tick_params(axis="x", labelsize=10)

# ETH legend
eth_patch   = mpatches.Patch(color="#e31a1c", label="ETH (anomalous in spectral gap & betweenness)")
other_patch = mpatches.Patch(color="steelblue", label="Other coins")
fig.legend(handles=[eth_patch, other_patch], loc="lower center", ncol=2,
           fontsize=10, bbox_to_anchor=(0.5, -0.02))

fig.suptitle(
    "Network Metrics Comparison — 8 Cryptocurrencies (axes zoomed)\n"
    "Note: density=0.600, mean_pagerank=0.167 are identical across all coins (d=3, fully connected) — omitted",
    fontsize=11, fontweight="bold"
)
plt.tight_layout()

out = DATA_DIR / "fig_metrics_comparison.png"
plt.savefig(out, bbox_inches="tight", dpi=150)
plt.close()
print(f"  Saved {out.name} ({out.stat().st_size // 1024} KB)")

print("\nAll three clarity figures regenerated.")
