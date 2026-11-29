# Systemic_Risk_UnitedFidelityBank
# Systemic Risk, Tail Vulnerability, and Contagion Networks in U.S. Banking

Empirical quantitative risk management pipeline investigating univariate tail risk, systemic risk contribution, and directional contagion across U.S. regional and money-center banks (`2018–2026`, $T = 2238$ trading days).

## Case Study Context: Regional Bank Distress & FDIC Resolution Dynamics

When a distressed U.S. regional bank is placed into Federal Deposit Insurance Corporation (FDIC) receivership, its equity is suspended and delisted, preventing continuous return modeling on the failed entity itself. To evaluate both **sector-wide contagion** and **post-resolution acquirer stability**, this project structures the empirical analysis around three complementary groups:

1. **Regional Banking Peers (`KRE`, `ZION`, `KEY`, `RF`, `HBAN`, `CFG`):** Captures tail-risk persistence and spillover vulnerability among regional lenders exposed to deposit-flight and interest-rate duration risks.
2. **FDIC-Resolution Acquirer Benchmark (`FCNCA` — First Citizens BancShares):** Evaluates how an acquiring bank absorbing failed regional bank assets under FDIC resolution behaves in terms of downside vulnerability ($\text{MES}$), systemic spillover ($-\Delta\text{CoVaR}$), and network insulation.
3. **Systemic Benchmark & Money-Center Banks (`XLF`, `JPM`, `BAC`, `C`, `WFC`, `GS`, `MS`):** Measures bidirectional tail co-dependence and lead–lag contagion between global systemically important banks (*Too-Big-To-Fail*) and the regional banking segment.

---

## Repository Structure

```text
Systemic_Risk_UnitedFidelityBank/
├── data/
│   ├── raw/                  # Raw LSEG equity panels and FRED macro series
│   └── processed/            # Cleaned, aligned daily log-returns, Parkinson volatility, and M_{t-1}
├── src/
│   ├── preprocessing.py      # Module 0: Data cleaning, Parkinson range volatility, and lag alignment
│   ├── quantile_var.py       # Module 1: Conditional Quantile Regression, Quantile Process & CAViaR-SAV
│   ├── systemic_risk.py      # Module 2: Marginal Expected Shortfall (MES) and ΔCoVaR vs XLF
│   └── networks.py           # Module 3: Bivariate Granger Causality & Diebold-Yilmaz GFEVD Networks
├── output/
│   ├── module1_quantile_var/ # Figures (.png) and parameter/backtest tables (.csv) for Module 1
│   ├── module2_systemic_risk/# MES vs ΔCoVaR scatter/time-series plots and systemic rankings (.csv)
│   └── module3_networks/     # GFEVD spillover heatmap, Net Spillover bar chart, and network matrices
├── data_load.py              # LSEG Workspace API data downloader
├── main.py                   # End-to-end execution pipeline
├── report.tex                # Complete LaTeX research report
└── README.md