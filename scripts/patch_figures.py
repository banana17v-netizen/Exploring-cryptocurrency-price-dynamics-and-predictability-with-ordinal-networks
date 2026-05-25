"""
patch_figures.py
Patches notebook 07 figure cells AND runs all improved figure scripts
to regenerate PNG files in data/.

Run:  python scripts/patch_figures.py
"""

import io
import json
import subprocess
import sys
from pathlib import Path

# Force UTF-8 output on Windows
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

ROOT = Path(__file__).parent.parent

# ─────────────────────────────────────────────
# 1. Patch notebook 07 violin + time-varying-PE
# ─────────────────────────────────────────────

NEW_VIOLIN = r"""# === Violin plot: PE distribution per regime  (improved: ETH highlighted) ===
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

fig, axes = plt.subplots(1, 2, figsize=(16, 6), gridspec_kw={'width_ratios': [3, 1]})

# Left: all 7 non-ETH coins pooled
ax = axes[0]
import seaborn as sns
sns.violinplot(data=violin_df[violin_df['coin'] != 'ETH'],
               x="Regime", y="PE", order=regime_order,
               palette=palette_colors, inner="box", alpha=0.75, ax=ax)
ax.axhline(violin_df['PE'].max(), color='black', linestyle=':', linewidth=0.8, alpha=0.5)
ax.set_ylabel("Rolling Window PE (30-day)", fontsize=11)
ax.set_title("PE Distribution across Market Regimes\n7 coins (excl. ETH) — all show significant regime variation (p<0.001)",
             fontsize=11, fontweight='bold')
ax.set_ylim(0.985, 1.0005)
ax.grid(axis="y", alpha=0.3)
ax.tick_params(axis='x', labelsize=9)

# Right: ETH only
ax2 = axes[1]
eth_violin = violin_df[violin_df['coin'] == 'ETH']
sns.violinplot(data=eth_violin, x="Regime", y="PE", order=regime_order,
               color='#e31a1c', inner="box", alpha=0.7, ax=ax2)
ax2.axhline(eth_violin['PE'].mean(), color='darkred', linestyle='--', linewidth=1.2)
ax2.set_title("ETH only\n(KW: H=3.43, p=0.489\nregime-invariant)",
              fontsize=10, fontweight='bold', color='#e31a1c')
ax2.set_ylabel("PE", fontsize=10)
ax2.set_ylim(0.985, 1.0005)
ax2.tick_params(axis='x', labelsize=7, rotation=30)
ax2.grid(axis='y', alpha=0.3)
ax2.annotate("ETH = sole coin\nwith NO regime effect",
             xy=(0.5, 0.12), xycoords='axes fraction',
             ha='center', fontsize=9, color='#e31a1c',
             bbox=dict(fc='#fff0f0', ec='#e31a1c', alpha=0.8, boxstyle='round,pad=0.3'))
for spine in ax2.spines.values():
    spine.set_edgecolor('#e31a1c')
    spine.set_linewidth(2.0)

plt.suptitle("Figure. PE Regime Distributions — 7 Coins Show Significant Variation; ETH Is the Sole Exception",
             fontsize=11, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig(DATA_DIR / "fig_regime_violin.png", bbox_inches="tight", dpi=150)
plt.show()
print("✓ Saved fig_regime_violin.png")

print("\n=== Mean PE per regime (all coins pooled) ===")
for rn in regime_names_list:
    vals = [v for coin in COINS for v in regime_samples[rn][coin]]
    print(f"  {rn:25s}  n={len(vals):4d}  mean={np.mean(vals):.6f}  std={np.std(vals):.6f}")
"""

NEW_TVPE = r"""# ── Figure A: Market-wide time-varying PE with event annotations (improved) ──
fig, axes = plt.subplots(2, 1, figsize=(16, 10), sharex=True,
                         gridspec_kw={"height_ratios": [2, 1]})

ax1 = axes[0]

# Per-coin thin lines — ETH in red, others in tab10
coin_colors_map = {}
tab10 = plt.cm.tab10(np.linspace(0, 1, len(COINS)))
for ci, c in enumerate(COINS):
    coin_colors_map[c] = '#e31a1c' if c == 'ETH' else tab10[ci]

for coin in COINS:
    sub = tv_df[tv_df["coin"] == coin].sort_values("date")
    lw  = 2.0 if coin == 'ETH' else 0.8
    alpha = 0.9 if coin == 'ETH' else 0.3
    zorder = 5 if coin == 'ETH' else 2
    label = 'ETH (regime-invariant)' if coin == 'ETH' else coin
    ax1.plot(sub["date"], sub["PE"], alpha=alpha, lw=lw,
             color=coin_colors_map[coin], zorder=zorder, label=label)

# Market-wide mean band
ax1.fill_between(tv_mean["date"],
                 tv_mean["mean_PE"] - tv_mean["std_PE"],
                 tv_mean["mean_PE"] + tv_mean["std_PE"],
                 alpha=0.18, color="steelblue")
ax1.plot(tv_mean["date"], tv_mean["mean_PE"],
         color="steelblue", lw=2.2, label="Market-wide mean PE", zorder=6)

# Key PE change annotations
LUNA_date = pd.Timestamp('2022-05-09')
corr_date = pd.Timestamp('2025-04-02')
ax1.annotate('+0.0051 post-LUNA\n(efficiency↑)',
             xy=(LUNA_date, 0.9975), xytext=(pd.Timestamp('2022-09-01'), 0.9940),
             fontsize=8.5, color='grey',
             arrowprops=dict(arrowstyle='->', color='grey', lw=1.0))
ax1.annotate('−0.0046 pre-corr.\n(efficiency↓)',
             xy=(corr_date, 0.9970), xytext=(pd.Timestamp('2024-07-01'), 0.9945),
             fontsize=8.5, color='#9C27B0',
             arrowprops=dict(arrowstyle='->', color='#9C27B0', lw=1.2))

# Event annotations
for ev_date, ev_label, ev_color in EVENTS:
    xd = pd.Timestamp(ev_date)
    if xd >= tv_mean["date"].min() and xd <= tv_mean["date"].max():
        ax1.axvline(xd, color=ev_color, lw=1.5, linestyle="--", alpha=0.75)
        y_pos = 0.864
        ax1.text(xd, y_pos, f' {ev_label}', rotation=90, fontsize=8,
                 color=ev_color, va="bottom", ha="right", fontweight='bold')

ax1.set_ylabel("Rolling Permutation Entropy (60-day window)", fontsize=11)
ax1.set_title("Time-Varying Market Efficiency: Permutation Entropy 2020–2026\n"
              "(Lower PE = More Structure / Less Efficient  |  ETH in red = regime-invariant)",
              fontsize=12, fontweight="bold")
ax1.legend(fontsize=8, loc="lower right", ncol=4)
ax1.grid(True, alpha=0.3)

# Panel 2: cross-sectional dispersion
ax2 = axes[1]
ax2.fill_between(tv_mean["date"], 0, tv_mean["std_PE"], alpha=0.6, color="salmon")
ax2.plot(tv_mean["date"], tv_mean["std_PE"], color="darkred", lw=1.2,
         label="Cross-coin PE dispersion (SD)")
for ev_date, ev_label, ev_color in EVENTS:
    xd = pd.Timestamp(ev_date)
    if xd >= tv_mean["date"].min() and xd <= tv_mean["date"].max():
        ax2.axvline(xd, color=ev_color, lw=1.5, linestyle="--", alpha=0.7)

ax2.set_xlabel("Date", fontsize=11)
ax2.set_ylabel("Cross-coin PE Dispersion (SD)", fontsize=10)
ax2.set_title("Cross-sectional PE Dispersion (High = coins diverge in efficiency during stress)",
              fontsize=10)
ax2.legend(fontsize=9)
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(DATA_DIR / "fig_time_varying_pe.png", bbox_inches="tight", dpi=150)
plt.show()
print("✓ Saved fig_time_varying_pe.png")
"""

# ─────────────────────────────────────────────
# 2. Apply patches to notebook 07
# ─────────────────────────────────────────────
nb07_path = ROOT / "07_advanced_analysis.ipynb"
with open(nb07_path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

patched = 0
for cell in nb['cells']:
    cid = cell.get('id', '')
    if cid == 'b91fbb19':   # violin
        cell['source'] = NEW_VIOLIN
        cell['outputs'] = []
        cell['execution_count'] = None
        patched += 1
        print("  ✓ Patched violin cell (b91fbb19)")
    elif cid == 'e754ecc7': # time_varying_pe
        cell['source'] = NEW_TVPE
        cell['outputs'] = []
        cell['execution_count'] = None
        patched += 1
        print("  ✓ Patched time_varying_pe cell (e754ecc7)")

with open(nb07_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)

print(f"\nNotebook 07 patched ({patched}/2 cells updated).")

# ─────────────────────────────────────────────
# 3. Run the figure generators
# ─────────────────────────────────────────────
print("\n" + "="*55)
print("Running improved figure scripts...")
print("="*55)

venv_python = ROOT / ".venv" / "Scripts" / "python.exe"
py = str(venv_python) if venv_python.exists() else sys.executable

for script_name in ("regenerate_spectral_figs.py", "regenerate_regime_figs.py"):
    script = ROOT / "scripts" / script_name
    result = subprocess.run([py, str(script)], capture_output=True, text=True,
                            cwd=str(ROOT), env={**__import__("os").environ, "PYTHONIOENCODING": "utf-8"})
    print(result.stdout)
    if result.returncode != 0:
        print(f"STDERR ({script_name}):", result.stderr[-2000:])
        sys.exit(result.returncode)

print("\nAll done.")
