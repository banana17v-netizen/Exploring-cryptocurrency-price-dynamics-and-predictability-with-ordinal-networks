"""
regenerate_spectral_figs.py
───────────────────────────
Regenerates the three improved spectral-gap figures for the manuscript
(Fig 9, 10, 11) by re-running the improved code from notebook 04.

Run:  python scripts/regenerate_spectral_figs.py
"""

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
from statsmodels.tsa.stattools import grangercausalitytests
from pathlib import Path

DATA_DIR = Path('data')
np.random.seed(42)

plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 10,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'figure.dpi': 150,
})

COINS = ['BTC', 'ETH', 'BNB', 'SOL', 'XRP', 'ADA', 'DOGE', 'LTC']
COLORS = plt.cm.tab10(np.linspace(0, 0.9, 8))
COIN_COLOR = dict(zip(COINS, COLORS))

# ── Load data ──────────────────────────────────────────────────────────────
print("Loading data...")
metrics = pd.read_csv(DATA_DIR / 'network_metrics_rolling.csv')
metrics['date'] = pd.to_datetime(metrics['date'], utc=True)
metrics = metrics.sort_values(['coin', 'date']).reset_index(drop=True)

returns = pd.read_csv(DATA_DIR / 'preprocessed_log_returns.csv',
                      index_col=0, parse_dates=True)
returns.index = pd.to_datetime(returns.index, utc=True)
returns = returns.sort_index()

# ── Calm-period baseline ────────────────────────────────────────────────────
calm_start = pd.Timestamp('2023-01-01', tz='UTC')
calm_end   = pd.Timestamp('2023-12-31', tz='UTC')
calm       = metrics[(metrics['date'] >= calm_start) & (metrics['date'] <= calm_end)]
baseline   = calm.groupby('coin')['spectral_gap'].agg(mu='mean', sigma='std').reset_index()
full_b     = metrics.groupby('coin')['spectral_gap'].agg(mu_full='mean', sigma_full='std').reset_index()
baseline   = baseline.merge(full_b, on='coin')

# ── Event definitions ───────────────────────────────────────────────────────
EVENTS = {
    'Bear Start\n(Nov 2021)':    pd.Timestamp('2021-11-08', tz='UTC'),
    'LUNA Collapse\n(May 2022)': pd.Timestamp('2022-05-09', tz='UTC'),
    'FTX Bankruptcy\n(Nov 2022)':pd.Timestamp('2022-11-11', tz='UTC'),
    'Correction\n(Apr 2025)':   pd.Timestamp('2025-04-02', tz='UTC'),
}
WINDOW_DAYS = 100

# ── Event study windows ─────────────────────────────────────────────────────
event_study = {}
for event_name, event_date in EVENTS.items():
    lo = event_date - pd.Timedelta(days=WINDOW_DAYS)
    hi = event_date + pd.Timedelta(days=WINDOW_DAYS)
    w  = metrics[(metrics['date'] >= lo) & (metrics['date'] <= hi)].copy()
    w['days_to_event'] = (w['date'] - event_date).dt.days
    w = w.merge(baseline[['coin', 'mu', 'sigma']], on='coin')
    w['sg_z'] = (w['spectral_gap'] - w['mu']) / w['sigma']
    event_study[event_name] = w

# ── Realized-volatility panel ───────────────────────────────────────────────
print("Building realized volatility panel...")
vol_rows = []
for coin in COINS:
    coin_metrics = metrics[metrics['coin'] == coin].sort_values('date').copy()
    if coin not in returns.columns:
        continue
    ret_series = returns[coin].dropna()
    for _, row in coin_metrics.iterrows():
        t = row['date']
        fwd = ret_series[(ret_series.index > t) &
                         (ret_series.index <= t + pd.Timedelta(days=30))]
        rv = fwd.std() * np.sqrt(252) if len(fwd) >= 10 else np.nan
        bwd = ret_series[(ret_series.index >= t - pd.Timedelta(days=30)) &
                         (ret_series.index < t)]
        rv_back = bwd.std() * np.sqrt(252) if len(bwd) >= 10 else np.nan
        vol_rows.append({'coin': coin, 'date': t,
                         'spectral_gap': row['spectral_gap'],
                         'PE': row['PE'],
                         'rv_forward_30d': rv,
                         'rv_backward_30d': rv_back})
vol_df = pd.DataFrame(vol_rows).dropna(subset=['rv_forward_30d'])

# ── Cross-sectional mean + rolling z ───────────────────────────────────────
xsec = metrics.groupby('date')['spectral_gap'].mean().reset_index()
xsec = xsec.sort_values('date').reset_index(drop=True)
xsec.columns = ['date', 'sg_mean']
ROLL_WIN = 6
THRESHOLD = -1.0
xsec['sg_roll_mean'] = xsec['sg_mean'].shift(1).rolling(ROLL_WIN).mean()
xsec['sg_roll_std']  = xsec['sg_mean'].shift(1).rolling(ROLL_WIN).std()
xsec['sg_z_roll']   = (xsec['sg_mean'] - xsec['sg_roll_mean']) / xsec['sg_roll_std']
xsec['warning']     = xsec['sg_z_roll'] < THRESHOLD
warn_dates = xsec[xsec['warning']]['date'].tolist()

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 9 — 4-panel event study  (annotated p-values, highlighted Apr 2025)
# ══════════════════════════════════════════════════════════════════════════════
print("Generating Figure 9 (event study)...")

PANEL_STYLE = {
    'Bear Start\n(Nov 2021)':    {'border': '#aaaaaa', 'lw': 1.0, 'star': False},
    'LUNA Collapse\n(May 2022)': {'border': '#aaaaaa', 'lw': 1.0, 'star': False},
    'FTX Bankruptcy\n(Nov 2022)':{'border': '#d95f02', 'lw': 2.0, 'star': False},
    'Correction\n(Apr 2025)':   {'border': '#1b7837', 'lw': 2.5, 'star': True},
}
MW_P = {
    'Bear Start\n(Nov 2021)':    0.305,
    'LUNA Collapse\n(May 2022)': 0.809,
    'FTX Bankruptcy\n(Nov 2022)': 0.992,
    'Correction\n(Apr 2025)':   0.007,
}

fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), sharey=False)
axes = axes.flatten()

for ax_idx, (event_name, event_date) in enumerate(EVENTS.items()):
    ax = axes[ax_idx]
    w  = event_study[event_name]
    style = PANEL_STYLE[event_name]

    for coin in COINS:
        sub = w[w['coin'] == coin].sort_values('days_to_event')
        ax.plot(sub['days_to_event'], sub['spectral_gap'],
                color=COIN_COLOR[coin], alpha=0.45, linewidth=1.0, label=coin)

    cs = w.groupby('days_to_event')['spectral_gap'].mean()
    ax.plot(cs.index, cs.values, color='black', linewidth=2.4,
            label='Cross-sec. mean', zorder=5)
    ax.axvline(0, color='crimson', linestyle='--', linewidth=1.6, label='Event', zorder=6)

    mu_calm  = baseline['mu'].mean()
    sig_calm = baseline['sigma'].mean()
    ax.axhspan(mu_calm - sig_calm, mu_calm + sig_calm,
               color='steelblue', alpha=0.10, label='Calm baseline ±1σ')
    ax.axhline(mu_calm, color='steelblue', linestyle=':', linewidth=1.0)

    far_pre  = w[(w['days_to_event'] >= -90) & (w['days_to_event'] < -30)]['spectral_gap'].mean()
    near_pre = w[(w['days_to_event'] >= -30) & (w['days_to_event'] <  0)]['spectral_gap'].mean()
    pct = (near_pre - far_pre) / far_pre * 100 if not np.isnan(far_pre) else np.nan
    mw_p = MW_P[event_name]

    for spine in ax.spines.values():
        spine.set_edgecolor(style['border'])
        spine.set_linewidth(style['lw'])

    sig_label = f'Δ = {pct:+.1f}%\nMW p = {mw_p:.3f}'
    if style['star']:
        sig_label += '  ✓ sig.'
        bbox_color = '#d5f5e3'
    elif mw_p > 0.5:
        bbox_color = '#fef9e7'
    else:
        bbox_color = '#fdebd0'

    ax.annotate(sig_label, xy=(0.97, 0.97), xycoords='axes fraction',
                ha='right', va='top', fontsize=8.5,
                bbox=dict(boxstyle='round,pad=0.3', fc=bbox_color, ec='grey', alpha=0.85))

    if style['star']:
        ax.annotate('← 18-day lead\n(warning: Mar 15)',
                    xy=(-18, near_pre), xycoords='data',
                    xytext=(-70, near_pre + 0.022),
                    fontsize=7.5, color='#1b7837',
                    arrowprops=dict(arrowstyle='->', color='#1b7837', lw=1.2))

    ax.set_title(event_name.replace('\n', ' '), fontsize=10, fontweight='bold',
                 color='#1b7837' if style['star'] else
                 ('#d95f02' if 'FTX' in event_name else '#555555'))
    ax.set_xlabel('Days relative to event', fontsize=9)
    ax.set_ylabel('Spectral gap Δλ', fontsize=9)
    ax.set_xlim(-105, 105)
    ax.tick_params(labelsize=8)
    if ax_idx == 0:
        ax.legend(fontsize=7, ncol=2, loc='upper left')

plt.suptitle(
    'Figure 9. Spectral Gap Δλ Around Major Market Stress Events\n'
    'Green = significant pre-event decline (MW p=0.007, 18-day lead)  |  '
    'Orange = FTX idiosyncratic shock (spectral gap rose +8.9%)',
    fontsize=9.5, y=1.01)
plt.tight_layout()
plt.savefig(DATA_DIR / 'fig_spectral_gap_event_study.png', bbox_inches='tight', dpi=150)
plt.close()
print("  ✓ Saved fig_spectral_gap_event_study.png")

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 10 — full-sample timeline  (plateau-cliff annotation, z=-3.59 label)
# ══════════════════════════════════════════════════════════════════════════════
print("Generating Figure 10 (timeline)...")

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True,
                                gridspec_kw={'height_ratios': [2, 1]})

for coin in COINS:
    sub = metrics[metrics['coin'] == coin].sort_values('date')
    ax1.plot(sub['date'], sub['spectral_gap'],
             color=COIN_COLOR[coin], alpha=0.40, linewidth=0.9, label=coin)
ax1.plot(xsec['date'], xsec['sg_mean'], color='black', linewidth=2.3,
         label='Cross-sec. mean', zorder=5)
ax1.fill_between(xsec['date'],
                  xsec['sg_roll_mean'] + THRESHOLD * xsec['sg_roll_std'],
                  0.30,
                  where=~xsec['sg_roll_mean'].isna(),
                  alpha=0.07, color='crimson', label=f'Warning zone (z<{THRESHOLD})')

ev_info = {
    'Bear\nStart':   ('2021-11-08', 'grey'),
    'LUNA':          ('2022-05-09', 'grey'),
    'FTX\n(+8.9%)':  ('2022-11-11', '#d95f02'),
    'Apr 2025\n(-9.5%★)': ('2025-04-02', '#1b7837'),
}
ylim_top = 0.76
for label, (ds, col) in ev_info.items():
    d = pd.Timestamp(ds, tz='UTC')
    ax1.axvline(d, color=col, linestyle='--', linewidth=1.3, alpha=0.8)
    ax1.text(d, ylim_top - 0.01, label, ha='center', fontsize=8, color=col,
             va='top', fontweight='bold' if col != 'grey' else 'normal',
             bbox=dict(fc='white', ec=col, alpha=0.7, boxstyle='round,pad=0.15'))

# Plateau-then-cliff arrow
ax1.annotate('',
             xy=(pd.Timestamp('2025-04-02', tz='UTC'), 0.555),
             xytext=(pd.Timestamp('2025-01-01', tz='UTC'), 0.635),
             arrowprops=dict(arrowstyle='->', color='#1b7837', lw=1.5,
                             connectionstyle='arc3,rad=-0.15'))
ax1.text(pd.Timestamp('2024-09-01', tz='UTC'), 0.685,
         'Plateau (2024 bull)\nthen cliff (2025 macro)',
         ha='center', fontsize=8, color='#1b7837',
         bbox=dict(fc='#eafaf1', ec='#1b7837', alpha=0.75, boxstyle='round,pad=0.2'))

# Warning date
warn_d = pd.Timestamp('2025-03-15', tz='UTC')
ax1.axvline(warn_d, color='#1b7837', linestyle=':', linewidth=1.5, alpha=0.9)
ax1.text(warn_d, 0.590, '  Warning fired\n  (15 Mar 2025)', fontsize=7.5,
         color='#1b7837', va='bottom')

ax1.set_ylabel('Spectral gap Δλ', fontsize=10)
ax1.set_title('Spectral Gap Time Series (2020–2026) with Early Warning Zones',
              fontweight='bold', fontsize=11)
ax1.set_ylim(0.30, ylim_top)
ax1.legend(fontsize=8, ncol=5, loc='lower right')

xsec_plot = xsec.dropna(subset=['sg_z_roll'])
ax2.plot(xsec_plot['date'], xsec_plot['sg_z_roll'],
         color='navy', linewidth=1.5, label='Rolling z-score (6-window)')
ax2.axhline(THRESHOLD, color='crimson', linestyle='--', linewidth=1.3,
            label=f'Warning threshold (z={THRESHOLD})')
ax2.fill_between(xsec_plot['date'], xsec_plot['sg_z_roll'], THRESHOLD,
                 where=xsec_plot['sg_z_roll'] < THRESHOLD,
                 alpha=0.35, color='crimson', label='Active warning')
ax2.axhline(0, color='gray', linewidth=0.7, linestyle=':')
for _, (ds, col) in ev_info.items():
    ax2.axvline(pd.Timestamp(ds, tz='UTC'), color=col,
                linestyle='--', linewidth=1.3, alpha=0.8)

# Annotate z=-3.59
spike = xsec_plot[xsec_plot['date'] == warn_d]
if len(spike) > 0:
    ax2.annotate('z = −3.59',
                 xy=(warn_d, float(spike['sg_z_roll'].iloc[0])),
                 xytext=(pd.Timestamp('2024-08-01', tz='UTC'), -3.1),
                 fontsize=8, color='crimson',
                 arrowprops=dict(arrowstyle='->', color='crimson', lw=1.2))

ax2.set_ylabel('z-score', fontsize=10)
ax2.set_xlabel('Date', fontsize=10)
ax2.set_ylim(-4.5, 4.0)
ax2.legend(fontsize=8, loc='lower right')

plt.tight_layout()
plt.savefig(DATA_DIR / 'fig_spectral_gap_timeline.png', bbox_inches='tight', dpi=150)
plt.close()
print("  ✓ Saved fig_spectral_gap_timeline.png")

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 11 — Scatter Δλ vs forward RV  (ETH highlighted as outlier)
# ══════════════════════════════════════════════════════════════════════════════
print("Generating Figure 11 (scatter)...")

PEARSON_R = {
    'BTC': (-0.129, 0.296),
    'ETH': (+0.345, 0.004),
    'BNB': (-0.090, 0.464),
    'SOL': (-0.114, 0.357),
    'XRP': (-0.087, 0.483),
    'ADA': (+0.123, 0.318),
    'DOGE':(-0.237, 0.052),
    'LTC': (-0.217, 0.075),
}

fig, axes = plt.subplots(2, 4, figsize=(14, 7), sharey=False)
axes = axes.flatten()

for i, coin in enumerate(COINS):
    ax = axes[i]
    sub = vol_df[vol_df['coin'] == coin][['spectral_gap', 'rv_forward_30d']].dropna()
    if len(sub) < 5:
        continue

    r, p = PEARSON_R[coin]
    is_eth = (coin == 'ETH')
    point_color = '#1f78b4' if not is_eth else '#e31a1c'
    bg_color = '#fff0f0' if is_eth else 'white'

    ax.set_facecolor(bg_color)
    ax.scatter(sub['spectral_gap'], sub['rv_forward_30d'],
               color=point_color, alpha=0.65, s=22, edgecolors='white', linewidths=0.3)

    m, b, _, _, _ = stats.linregress(sub['spectral_gap'], sub['rv_forward_30d'])
    xs = np.linspace(sub['spectral_gap'].min(), sub['spectral_gap'].max(), 50)
    ax.plot(xs, m * xs + b,
            color='#e31a1c' if is_eth else '#444444', linewidth=1.6, linestyle='--')

    sig = '**' if p < 0.01 else ('*' if p < 0.05 else ('†' if p < 0.10 else ''))
    direction = '▲' if r > 0 else '▼'
    ax.set_title(f'{coin}  r={r:+.2f}{sig}  {direction}',
                 fontsize=9.5, fontweight='bold',
                 color='#e31a1c' if is_eth else 'black')
    ax.set_xlabel('Δλ', fontsize=8.5)
    if i % 4 == 0:
        ax.set_ylabel('30d fwd RV (annualised)', fontsize=8)
    ax.tick_params(labelsize=7.5)

    if is_eth:
        ax.annotate('ETH: positive r\n(DeFi cycle effect)',
                    xy=(0.05, 0.95), xycoords='axes fraction',
                    ha='left', va='top', fontsize=7, color='#e31a1c',
                    bbox=dict(fc='#fff0f0', ec='#e31a1c', alpha=0.8, boxstyle='round,pad=0.2'))
    for spine in ax.spines.values():
        spine.set_edgecolor('#e31a1c' if is_eth else '#cccccc')
        spine.set_linewidth(2.0 if is_eth else 0.8)

plt.suptitle(
    'Figure 11. Spectral Gap Δλ vs. 30-day Forward Realised Volatility\n'
    '** p<0.01, * p<0.05, † p<0.10  |  ▲/▼ = positive/negative slope  |  '
    'Red panel (ETH) = only coin with significant positive r (+0.345)',
    fontsize=9, y=1.01)
plt.tight_layout()
plt.savefig(DATA_DIR / 'fig_spectral_gap_vs_rv.png', bbox_inches='tight', dpi=150)
plt.close()
print("  ✓ Saved fig_spectral_gap_vs_rv.png")

print("\nAll three spectral gap figures regenerated successfully.")
