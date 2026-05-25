# Exploring Cryptocurrency Price Dynamics and Predictability with Ordinal Networks

[![Python 3.13](https://img.shields.io/badge/python-3.13-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> Companion code for the manuscript *"Exploring Cryptocurrency Price Dynamics and Predictability with Ordinal Networks"* (submitted to *Physica A: Statistical Mechanics and its Applications*).

---

## Overview

This repository applies **ordinal network analysis** — combining permutation entropy (PE), ordinal transition matrices, and spectral gap analysis — to characterise price dynamics and return predictability for eight major cryptocurrencies over a six-year period (April 2020 – April 2026, **2,210 daily observations**).

**Cryptocurrencies studied:** BTC, ETH, BNB, SOL, XRP, ADA, DOGE, LTC

---

## Key Findings

1. **Near-maximal ordinal entropy across all coins** — PE ∈ [0.9995, 0.9999] with no forbidden ordinal patterns, consistent with weak-form market efficiency at the daily scale.

2. **No nonlinear structure detectable** — Surrogate tests (500 IAAFT surrogates per coin) yield z-scores ∈ [−1.14, +0.24]; all p > 0.05. Daily returns are statistically indistinguishable from phase-randomised processes.

3. **Regime-dependent efficiency** — 7/8 coins show significant PE variation across five market regimes (Kruskal-Wallis, p < 0.001); ETH is the sole exception (H = 3.43, p = 0.489), exhibiting regime-invariant efficiency consistent with superior liquidity and market integration.

4. **Predictability is near chance** — Walk-forward accuracy: 48–53% across all models (ordinal classifiers, ARIMA, GARCH, naïve, LSTM, Transformer). No model significantly outperforms any other after Bonferroni-corrected Diebold-Mariano testing (40 simultaneous tests, α/40 = 0.00125).

5. **Spectral gap as selective early warning** — Rolling spectral gap Δλ provides a statistically significant early warning *only* for macroeconomically-driven corrections: a 9.5% cross-sectional decline preceded the April 2025 correction by 18 days (Mann-Whitney p = 0.007). By contrast, idiosyncratic crypto-specific shocks (FTX bankruptcy, LUNA collapse) leave no prior signal — the spectral gap rose +8.9% before FTX, confirming the distinction is economically meaningful.

---

## Repository Structure

```
.
├── data.ipynb                           # Data download from CryptoCompare API
├── 01_preprocessing.ipynb               # Log-return computation, stationarity tests, outlier handling
├── 02_ordinal_network.ipynb             # Ordinal pattern encoding & network construction
├── 03_network_metrics.ipynb             # PE, spectral gap, bootstrap CIs, surrogate tests
├── 04_spectral_gap_early_warning.ipynb  # Spectral gap event study & early warning analysis
├── 05_predictability.ipynb             # Walk-forward prediction (LogReg, RF, GBM, MLP)
├── 06_evaluation.ipynb                 # ARIMA(1,0,1) baseline & DM tests
├── 07_advanced_analysis.ipynb          # Rolling PE, regime analysis, multiscale PE, robustness
├── 08_enhanced_baseline.ipynb          # Extended baselines: GARCH(1,1), Persistence,
│                                       #   Majority Vote, Random Walk
├── 09_lstm_transformer.ipynb           # LSTM & Transformer walk-forward results
├── 10_manuscript.ipynb                 # Full manuscript draft (Physica A format)
├── 11_paper_outline.ipynb              # Paper outline and section planning
├── scripts/
│   └── run_lstm.py                     # Standalone LSTM/Transformer walk-forward script
├── data/
│   ├── preprocessed_log_returns.csv           # Daily log-returns (8 coins × 2,210 days)
│   ├── network_metrics_static.csv             # Static PE, spectral gap, forbidden patterns
│   ├── network_metrics_rolling.csv            # Rolling spectral gap and PE per coin (68 windows)
│   ├── walkforward_results.csv                # 1,920 rows: ordinal classifier results
│   ├── baseline_results.csv                   # ARIMA(1,0,1) walk-forward results
│   ├── enhanced_baseline_results.csv          # GARCH + naïve baselines
│   ├── dl_baseline_results.csv                # LSTM + Transformer results
│   ├── dl_dm_results.csv                      # DM tests for LSTM/Transformer
│   ├── surrogate_test_results.csv             # PE z-scores and p-values
│   ├── regime_kruskal_wallis.csv              # KW test results per coin
│   ├── spectral_gap_event_study.csv           # Event study results (Table 5 in manuscript)
│   ├── spectral_gap_granger_results.csv       # Granger causality results (Table 6)
│   ├── crosscoin_correlation.csv              # Cross-coin PE lead-lag analysis
│   ├── diebold_mariano_results.csv            # Full DM test table
│   ├── fig_*.png                              # All manuscript figures (35+)
│   └── ...
├── requirements.txt                    # Pinned Python dependencies
└── README.md
```

---

## Setup

### Requirements

- Python 3.13
- pip

### Installation

```bash
git clone https://github.com/banana17v-netizen/Exploring-cryptocurrency-price-dynamics-and-predictability-with-ordinal-networks.git
cd Exploring-cryptocurrency-price-dynamics-and-predictability-with-ordinal-networks

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### Key Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| numpy | 2.4.4 | Numerical computation |
| pandas | 3.0.2 | Data handling |
| scipy | 1.17.1 | Statistical tests (Mann-Whitney, Kruskal-Wallis) |
| statsmodels | 0.14.6 | ARIMA, Granger causality |
| arch | 8.0.0 | GARCH models |
| scikit-learn | 1.8.0 | ML classifiers (LogReg, RF, GBM, MLP) |
| torch | 2.11.0+cpu | LSTM & Transformer models |
| networkx | 3.6.1 | Network analysis & visualisation |
| matplotlib | 3.10.9 | Figures |
| seaborn | 0.13.2 | Statistical plots |

---

## Reproducing the Analysis

Run notebooks **in order**:

```bash
jupyter lab
```

| Step | Notebook | Output |
|------|----------|--------|
| 0 | `data.ipynb` | Raw price CSVs *(requires free CryptoCompare API key)* |
| 1 | `01_preprocessing.ipynb` | `preprocessed_log_returns.csv`, stationarity tables |
| 2 | `02_ordinal_network.ipynb` | Ordinal pattern sequences, transition matrices |
| 3 | `03_network_metrics.ipynb` | `network_metrics_static.csv`, `network_metrics_rolling.csv`, surrogate test results |
| 4 | `04_spectral_gap_early_warning.ipynb` | `spectral_gap_event_study.csv`, Granger results, Figures 9–11 |
| 5 | `05_predictability.ipynb` | `walkforward_results.csv`, Figures 7–8 |
| 6 | `06_evaluation.ipynb` | `diebold_mariano_results.csv`, DM test tables |
| 7 | `07_advanced_analysis.ipynb` | Rolling PE figures, regime analysis, robustness checks |
| 8 | `08_enhanced_baseline.ipynb` | `enhanced_baseline_results.csv` |
| 9 | `09_lstm_transformer.ipynb` | `dl_baseline_results.csv`, `dl_dm_results.csv` |
| 10 | `10_manuscript.ipynb` | Full manuscript draft (view only) |

> **Note:** All intermediate outputs are already saved in `data/`, so notebooks `01`–`09` can be read without re-running.

To re-run the LSTM/Transformer walk-forward experiments from scratch (~40 min on CPU):

```bash
python scripts/run_lstm.py
```

---

## Data Sources

Daily closing prices obtained from the [CryptoCompare API](https://www.cryptocompare.com/) (non-commercial research licence). The balanced panel covers **April 10, 2020 – April 29, 2026** with no missing values.

---

## Results Summary

### Permutation Entropy (d = 3, τ = 1, T = 2,210)

| Coin | PE | 95% CI | Spectral Gap Δλ | Forbidden Patterns |
|------|----|--------|------------------|--------------------|
| BTC  | 0.99977 | [0.99815, 0.99992] | 0.534 | 0/6 |
| ETH  | 0.99976 | [0.99811, 0.99993] | 0.491 | 0/6 |
| BNB  | 0.99981 | [0.99819, 0.99992] | 0.505 | 0/6 |
| SOL  | 0.99979 | [0.99853, 0.99993] | 0.522 | 0/6 |
| XRP  | 0.99955 | [0.99755, 0.99987] | 0.522 | 0/6 |
| ADA  | 0.99946 | [0.99714, 0.99992] | 0.519 | 0/6 |
| DOGE | 0.99992 | [0.99838, 0.99994] | 0.514 | 0/6 |
| LTC  | 0.99952 | [0.99748, 0.99988] | 0.495 | 0/6 |
| **Mean** | **0.99970** | — | **0.513** | **0/6** |

### Spectral Gap Event Study

| Event | Δλ change (pre-event) | MW p-value | Lead time |
|-------|-----------------------|------------|-----------|
| Bear Start (Nov 2021) | −1.4% | 0.305 | 37 days |
| LUNA Collapse (May 2022) | +2.5% | 0.809 | — |
| FTX Bankruptcy (Nov 2022) | **+8.9%** | 0.992 | — |
| **Correction (Apr 2025)** | **−9.5%** | **0.007** | **18 days** |

*Only the April 2025 macroeconomic correction yields a statistically significant pre-event spectral gap decline. FTX and LUNA are idiosyncratic shocks — no ordinal precursor is expected or observed.*

---

## License

This project is released under the [MIT License](LICENSE).
