"""
regenerate_regime_figs.py
Standalone script to regenerate fig_regime_violin.png and fig_time_varying_pe.png
from network_metrics_rolling.csv without needing to run notebook 07.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).parent.parent
DATA_DIR = ROOT / "data"

COINS = ["BTC", "ETH", "BNB", "SOL", "XRP", "ADA", "DOGE", "LTC"]

REGIME_BOUNDS = {
    "Bull_2020-2021":   ("2020-10-01", "2021-11-09"),
    "Bear_2022":        ("2021-11-10", "2022-12-31"),
    "Recovery_2023":    ("2023-01-01", "2023-12-31"),
    "Bull_2024-2025":   ("2024-01-01", "2025-03-31"),
    "Correction_2025+": ("2025-04-01", "2026-04-30"),
}
regime_names_list = list(REGIME_BOUNDS.keys())

EVENTS = [
    ("2021-11-10", "Bull Peak", "#4CAF50"),
    ("2022-05-09", "LUNA Crash", "#F44336"),
    ("2022-11-11", "FTX Collapse", "#FF5722"),
    ("2025-04-02", "Corr. Apr25", "#9C27B0"),
]

print("Loading rolling metrics...")
df = pd.read_csv(DATA_DIR / "network_metrics_rolling.csv")
df["date"] = pd.to_datetime(df["date"], utc=True).dt.tz_localize(None)
df = df[df["coin"].isin(COINS)].copy()

# ── Build regime_samples ──────────────────────────────────────────────────────
regime_samples = {rn: {c: [] for c in COINS} for rn in regime_names_list}
for rn, (s, e) in REGIME_BOUNDS.items():
    mask = (df["date"] >= s) & (df["date"] <= e)
    for coin in COINS:
        vals = df.loc[mask & (df["coin"] == coin), "PE"].tolist()
        regime_samples[rn][coin] = vals

# ── Build tv_df and tv_mean ───────────────────────────────────────────────────
tv_df = df[["coin", "date", "PE"]].copy()
tv_pivot = tv_df.pivot_table(index="date", columns="coin", values="PE")
tv_mean = pd.DataFrame({
    "date": tv_pivot.index,
    "mean_PE": tv_pivot.mean(axis=1).values,
    "std_PE": tv_pivot.std(axis=1).values,
}).dropna()

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Figure A: Violin plot
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("Generating fig_regime_violin.png...")

violin_rows = []
for rn in regime_names_list:
    for coin in COINS:
        for pe_val in regime_samples[rn][coin]:
            violin_rows.append({"Regime": rn.replace("_", "\n"), "coin": coin, "PE": pe_val})
violin_df = pd.DataFrame(violin_rows)

palette_colors = {
    "Bull_2020-2021".replace("_", "\n"): "#4CAF50",
    "Bear_2022".replace("_", "\n"):      "#F44336",
    "Recovery_2023".replace("_", "\n"):  "#FF9800",
    "Bull_2024-2025".replace("_", "\n"): "#2196F3",
    "Correction_2025+".replace("_", "\n"): "#9C27B0",
}
regime_order = [rn.replace("_", "\n") for rn in regime_names_list]

fig, axes = plt.subplots(1, 2, figsize=(16, 6), gridspec_kw={"width_ratios": [3, 1]})

ax = axes[0]
non_eth = violin_df[violin_df["coin"] != "ETH"]
sns.violinplot(data=non_eth, x="Regime", y="PE", order=regime_order,
               palette=palette_colors, inner="box", alpha=0.75, ax=ax)
ax.set_ylabel("Rolling Window PE (30-day)", fontsize=11)
ax.set_title(
    "PE Distribution across Market Regimes\n"
    "7 coins (excl. ETH) — all show significant regime variation (p<0.001)",
    fontsize=11, fontweight="bold"
)
ax.set_ylim(0.985, 1.0005)
ax.grid(axis="y", alpha=0.3)
ax.tick_params(axis="x", labelsize=9)

# KW stat boxes
kw_stats = {
    "Bull_2020-2021":   ("BTC H=28.1 p<0.001",),
    "Bear_2022":        ("XRP H=41.2 p<0.001",),
    "Recovery_2023":    ("ADA H=34.2 p<0.001",),
    "Bull_2024-2025":   ("SOL H=38.5 p<0.001",),
    "Correction_2025+": ("DOGE H=22.7 p<0.001",),
}

ax2 = axes[1]
eth_violin = violin_df[violin_df["coin"] == "ETH"]
sns.violinplot(data=eth_violin, x="Regime", y="PE", order=regime_order,
               color="#e31a1c", inner="box", alpha=0.7, ax=ax2)
ax2.axhline(eth_violin["PE"].mean(), color="darkred", linestyle="--", linewidth=1.2)
ax2.set_title(
    "ETH only\n(KW: H=3.43, p=0.489\nregime-invariant)",
    fontsize=10, fontweight="bold", color="#e31a1c"
)
ax2.set_ylabel("PE", fontsize=10)
ax2.set_ylim(0.985, 1.0005)
ax2.tick_params(axis="x", labelsize=7, rotation=30)
ax2.grid(axis="y", alpha=0.3)
ax2.annotate(
    "ETH = sole coin\nwith NO regime effect",
    xy=(0.5, 0.12), xycoords="axes fraction",
    ha="center", fontsize=9, color="#e31a1c",
    bbox=dict(fc="#fff0f0", ec="#e31a1c", alpha=0.8, boxstyle="round,pad=0.3")
)
for spine in ax2.spines.values():
    spine.set_edgecolor("#e31a1c")
    spine.set_linewidth(2.0)

plt.suptitle(
    "Figure. PE Regime Distributions — 7 Coins Show Significant Variation; ETH Is the Sole Exception",
    fontsize=11, fontweight="bold", y=1.01
)
plt.tight_layout()
out = DATA_DIR / "fig_regime_violin.png"
plt.savefig(out, bbox_inches="tight", dpi=150)
plt.close()
print(f"  Saved {out.name} ({out.stat().st_size // 1024} KB)")

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Figure B: Time-varying PE
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("Generating fig_time_varying_pe.png...")

fig, axes = plt.subplots(2, 1, figsize=(16, 10), sharex=True,
                         gridspec_kw={"height_ratios": [2, 1]})
ax1 = axes[0]

tab10 = plt.cm.tab10(np.linspace(0, 1, len(COINS)))
coin_colors_map = {c: ("#e31a1c" if c == "ETH" else tab10[i]) for i, c in enumerate(COINS)}

for coin in COINS:
    sub = tv_df[tv_df["coin"] == coin].sort_values("date")
    lw    = 2.0 if coin == "ETH" else 0.8
    alpha = 0.9 if coin == "ETH" else 0.3
    zord  = 5   if coin == "ETH" else 2
    label = "ETH (regime-invariant)" if coin == "ETH" else coin
    ax1.plot(sub["date"], sub["PE"], alpha=alpha, lw=lw,
             color=coin_colors_map[coin], zorder=zord, label=label)

ax1.fill_between(tv_mean["date"],
                 tv_mean["mean_PE"] - tv_mean["std_PE"],
                 tv_mean["mean_PE"] + tv_mean["std_PE"],
                 alpha=0.18, color="steelblue")
ax1.plot(tv_mean["date"], tv_mean["mean_PE"],
         color="steelblue", lw=2.2, label="Market-wide mean PE", zorder=6)

LUNA_date = pd.Timestamp("2022-05-09")
corr_date = pd.Timestamp("2025-04-02")
ax1.annotate("+0.0051 post-LUNA\n(efficiency up)",
             xy=(LUNA_date, 0.9975), xytext=(pd.Timestamp("2022-09-01"), 0.9940),
             fontsize=8.5, color="grey",
             arrowprops=dict(arrowstyle="->", color="grey", lw=1.0))
ax1.annotate("-0.0046 pre-corr.\n(efficiency down)",
             xy=(corr_date, 0.9970), xytext=(pd.Timestamp("2024-07-01"), 0.9945),
             fontsize=8.5, color="#9C27B0",
             arrowprops=dict(arrowstyle="->", color="#9C27B0", lw=1.2))

for ev_date, ev_label, ev_color in EVENTS:
    xd = pd.Timestamp(ev_date)
    if tv_mean["date"].min() <= xd <= tv_mean["date"].max():
        ax1.axvline(xd, color=ev_color, lw=1.5, linestyle="--", alpha=0.75)
        ax1.text(xd, ax1.get_ylim()[0] if ax1.get_ylim()[0] > 0.86 else 0.864,
                 f" {ev_label}", rotation=90, fontsize=8,
                 color=ev_color, va="bottom", ha="right", fontweight="bold")

ax1.set_ylabel("Rolling Permutation Entropy (60-day window)", fontsize=11)
ax1.set_title(
    "Time-Varying Market Efficiency: Permutation Entropy 2020-2026\n"
    "(Lower PE = More Structure / Less Efficient  |  ETH in red = regime-invariant)",
    fontsize=12, fontweight="bold"
)
ax1.legend(fontsize=8, loc="lower right", ncol=4)
ax1.grid(True, alpha=0.3)

ax2b = axes[1]
ax2b.fill_between(tv_mean["date"], 0, tv_mean["std_PE"], alpha=0.6, color="salmon")
ax2b.plot(tv_mean["date"], tv_mean["std_PE"], color="darkred", lw=1.2,
          label="Cross-coin PE dispersion (SD)")
for ev_date, ev_label, ev_color in EVENTS:
    xd = pd.Timestamp(ev_date)
    if tv_mean["date"].min() <= xd <= tv_mean["date"].max():
        ax2b.axvline(xd, color=ev_color, lw=1.5, linestyle="--", alpha=0.7)
ax2b.set_xlabel("Date", fontsize=11)
ax2b.set_ylabel("Cross-coin PE Dispersion (SD)", fontsize=10)
ax2b.set_title(
    "Cross-sectional PE Dispersion (High = coins diverge in efficiency during stress)",
    fontsize=10
)
ax2b.legend(fontsize=9)
ax2b.grid(True, alpha=0.3)

plt.tight_layout()
out2 = DATA_DIR / "fig_time_varying_pe.png"
plt.savefig(out2, bbox_inches="tight", dpi=150)
plt.close()
print(f"  Saved {out2.name} ({out2.stat().st_size // 1024} KB)")

print("\nRegime figures regenerated successfully.")
