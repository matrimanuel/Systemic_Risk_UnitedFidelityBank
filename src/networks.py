from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import grangercausalitytests

PROC_DIR = Path("data/processed")
OUT_DIR = Path("output/module3_networks")
FIGS_DIR = OUT_DIR / "figs"
TABLES_DIR = OUT_DIR / "tables"

REGIONAL_BANKS = ["ZION", "KEY", "RF", "HBAN", "CFG", "FCNCA"]
BIG_BANKS = ["JPM", "BAC", "C", "WFC", "GS", "MS"]
ALL_BANKS = REGIONAL_BANKS + BIG_BANKS


def compute_diebold_yilmaz_gfevd(returns_df: pd.DataFrame, lags: int = 2, horizon: int = 10) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    """Calcola la matrice GFEVD normalizzata (Diebold & Yilmaz, 2012) e le metriche TO, FROM, NET."""
    # reset_index(drop=True) evita il ValueWarning sulla frequenza irregolare dei giorni di borsa
    model = VAR(returns_df.reset_index(drop=True))
    res = model.fit(lags)

    phi = res.ma_rep(maxn=horizon - 1)
    sigma = np.asarray(res.sigma_u)
    n_vars = returns_df.shape[1]
    tickers = list(returns_df.columns)

    theta = np.zeros((n_vars, n_vars))
    for i in range(n_vars):
        denom = 0.0
        for h in range(horizon):
            denom += float(phi[h, i, :] @ sigma @ phi[h, i, :].T)
        for j in range(n_vars):
            num = 0.0
            for h in range(horizon):
                shock_ij = float(phi[h, i, :] @ sigma[:, j])
                num += shock_ij ** 2
            theta[i, j] = (num / sigma[j, j]) / denom

    row_sums = theta.sum(axis=1, keepdims=True)
    theta_norm = 100.0 * (theta / row_sums)
    gfevd_df = pd.DataFrame(theta_norm, index=tickers, columns=tickers)

    off_diag = theta_norm.copy()
    np.fill_diagonal(off_diag, 0.0)

    to_others = off_diag.sum(axis=0)
    from_others = off_diag.sum(axis=1)
    net_spillover = to_others - from_others
    total_spillover_index = float(off_diag.sum() / n_vars)

    summary = pd.DataFrame({
        "group": ["Regional" if t in REGIONAL_BANKS else "Big Bank" for t in tickers],
        "own_variance_pct": np.diag(theta_norm),
        "FROM_received_pct": from_others,
        "TO_transmitted_pct": to_others,
        "NET_spillover_pct": net_spillover,
    }, index=tickers).sort_values("NET_spillover_pct", ascending=False)

    return gfevd_df, summary, total_spillover_index


def compute_granger_matrix(returns_df: pd.DataFrame, maxlag: int = 2) -> pd.DataFrame:
    """Restituisce la matrice dei p-value (F-test): cella (j, i) = p-value che i Granger-causi j."""
    tickers = list(returns_df.columns)
    pvals = pd.DataFrame(np.nan, index=tickers, columns=tickers)

    for target in tickers:
        for source in tickers:
            if target == source:
                continue
            pair = returns_df[[target, source]].dropna()
            test_res = grangercausalitytests(pair, maxlag=maxlag)
            pvals.loc[target, source] = float(test_res[maxlag][0]["ssr_ftest"][1])

    return pvals


def run_module3(lags: int = 2, horizon: int = 10, granger_alpha: float = 0.05) -> dict:
    reg = pd.read_csv(PROC_DIR / "regional_metrics.csv", index_col="Date", parse_dates=True)
    sys = pd.read_csv(PROC_DIR / "system_metrics.csv", index_col="Date", parse_dates=True)
    equities = pd.concat([reg, sys], axis=1)

    ret_cols = [f"{t}_log_ret" for t in ALL_BANKS]
    returns_df = equities[ret_cols].dropna()
    returns_df.columns = ALL_BANKS

    gfevd_df, dy_summary, tsi = compute_diebold_yilmaz_gfevd(returns_df, lags=lags, horizon=horizon)

    granger_pvals = compute_granger_matrix(returns_df, maxlag=lags)
    granger_adj = (granger_pvals < granger_alpha).astype(int)
    dy_summary["Granger_out_degree"] = granger_adj.sum(axis=0)
    dy_summary["Granger_in_degree"] = granger_adj.sum(axis=1)

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    gfevd_df.round(4).to_csv(TABLES_DIR / "diebold_yilmaz_gfevd_matrix.csv")
    dy_summary.round(4).to_csv(TABLES_DIR / "network_centrality_summary.csv")
    granger_pvals.round(6).to_csv(TABLES_DIR / "granger_pvalues_matrix.csv")

    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8), gridspec_kw={"width_ratios": [1.35, 1]})

    im = axes[0].imshow(gfevd_df.values, cmap="YlOrRd", aspect="auto", vmin=0, vmax=15)
    axes[0].set_xticks(range(len(ALL_BANKS)))
    axes[0].set_yticks(range(len(ALL_BANKS)))
    axes[0].set_xticklabels(ALL_BANKS, rotation=45, ha="right", fontsize=8.5)
    axes[0].set_yticklabels(ALL_BANKS, fontsize=8.5)
    for r_idx in range(len(ALL_BANKS)):
        for c_idx in range(len(ALL_BANKS)):
            val = gfevd_df.iloc[r_idx, c_idx]
            axes[0].text(c_idx, r_idx, f"{val:.1f}", ha="center", va="center", fontsize=6.8, color="black" if val < 10 else "white")
    axes[0].set_title(f"Diebold-Yilmaz GFEVD (%) — Total Spillover Index: {tsi:.2f}%\n(Colonna j trasmette → Riga i riceve)")
    plt.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)

    ordered = dy_summary.sort_values("NET_spillover_pct", ascending=True)
    bar_colors = ["darkorange" if g == "Regional" else "steelblue" for g in ordered["group"]]
    axes[1].barh(ordered.index, ordered["NET_spillover_pct"], color=bar_colors, alpha=0.88)
    axes[1].axvline(0, color="black", lw=0.9)
    axes[1].set_title("Net Directional Spillover (TO - FROM, %)\n(> 0 Trasmettitore netto | < 0 Recettore netto)")
    axes[1].set_xlabel("Net Spillover (%)")
    axes[1].grid(axis="x", alpha=0.25)

    plt.tight_layout()
    plt.savefig(FIGS_DIR / "spillover_network_summary.png", dpi=150)
    plt.close(fig)

    return {
        "tsi": tsi,
        "summary": dy_summary,
        "gfevd": gfevd_df,
        "granger_pvals": granger_pvals,
    }