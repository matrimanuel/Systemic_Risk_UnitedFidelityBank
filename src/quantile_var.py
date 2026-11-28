from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy.optimize import minimize

PROC_DIR = Path("data/processed")
OUT_DIR = Path("output/module1_quantile_var")
FIGS_DIR = OUT_DIR / "figs"
TABLES_DIR = OUT_DIR / "tables"


def load_processed_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    reg = pd.read_csv(PROC_DIR / "regional_metrics.csv", index_col="Date", parse_dates=True)
    sys = pd.read_csv(PROC_DIR / "system_metrics.csv", index_col="Date", parse_dates=True)
    macro = pd.read_csv(PROC_DIR / "macro_metrics.csv", index_col="Date", parse_dates=True)
    return reg, sys, macro


def _pinball_loss(u: np.ndarray, tau: float) -> float:
    return float(np.mean(u * (tau - (u < 0).astype(float))))


def fit_caviar_sav(returns: pd.Series, tau: float = 0.05) -> tuple[pd.Series, dict[str, float]]:
    """Stima CAViaR Symmetric Absolute Value: q_t = b0 + b1 * q_{t-1} + b2 * |r_{t-1}|."""
    r = returns.to_numpy(dtype=float)
    n = len(r)
    q0 = float(np.quantile(r[: min(250, n)], tau))

    def objective(params: np.ndarray) -> float:
        b0, b1, b2 = params
        if not (0.0 <= b1 < 0.999):
            return 1e9
        q = np.empty(n)
        q[0] = q0
        for t in range(1, n):
            q[t] = b0 + b1 * q[t - 1] + b2 * abs(r[t - 1])
        return _pinball_loss(r - q, tau)

    best_res = None
    for b1_init in (0.75, 0.85, 0.92):
        init = np.array([q0 * (1.0 - b1_init), b1_init, -0.15])
        res = minimize(objective, init, method="Nelder-Mead", options={"maxiter": 3000})
        if best_res is None or res.fun < best_res.fun:
            best_res = res

    b0, b1, b2 = best_res.x
    q_hat = np.empty(n)
    q_hat[0] = q0
    for t in range(1, n):
        q_hat[t] = b0 + b1 * q_hat[t - 1] + b2 * abs(r[t - 1])

    q_series = pd.Series(q_hat, index=returns.index, name=f"CAViaR_{int(tau*100)}")
    params_dict = {"beta0": float(b0), "beta1_pers": float(b1), "beta2_shock": float(b2)}
    return q_series, params_dict


def run_quantile_analysis(ticker: str = "KRE", tau: float = 0.05) -> dict:
    reg, sys, macro = load_processed_data()
    equities = pd.concat([reg, sys], axis=1)

    ret_col = f"{ticker}_log_ret"
    park_col = f"{ticker}_parkinson"
    if ret_col not in equities.columns:
        raise ValueError(f"Ticker {ticker} non trovato nei dataset processati.")

    df = pd.DataFrame(index=equities.index)
    df["y"] = equities[ret_col]
    df["ret_lag1"] = equities[ret_col].shift(1)
    df["park_lag1"] = equities[park_col].shift(1)
    df = df.join(macro).dropna()

    y = df["y"]
    X = sm.add_constant(df.drop(columns=["y"]))

    # 1. Quantile Regression al livello tau (es. 5%)
    qr_model = sm.QuantReg(y, X).fit(q=tau, max_iter=5000)
    q_qr = pd.Series(qr_model.predict(X), index=df.index, name=f"QR_{int(tau*100)}")

    qr_table = pd.DataFrame({
        "coef": qr_model.params,
        "std_err": qr_model.bse,
        "p_value": qr_model.pvalues,
    })

    # 2. Quantile Process su griglia di quantili
    taus = [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
    process_rows = []
    for t_val in taus:
        fit_t = sm.QuantReg(y, X).fit(q=t_val, max_iter=5000)
        ci = fit_t.conf_int()
        process_rows.append({
            "tau": t_val,
            "park_lag1": fit_t.params["park_lag1"],
            "park_ci_low": ci.loc["park_lag1", 0],
            "park_ci_high": ci.loc["park_lag1", 1],
            "d_vix_lag1": fit_t.params["d_vix_lag1"],
        })
    q_process = pd.DataFrame(process_rows)

    # 3. CAViaR (SAV)
    q_caviar, caviar_params = fit_caviar_sav(y, tau=tau)

    # 4. Backtest violazioni
    hit_qr = float((y < q_qr).mean())
    hit_cav = float((y < q_caviar).mean())

    # 5. Salvataggio tabelle in output/module1_quantile_var/tables/
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    qr_table.round(6).to_csv(TABLES_DIR / f"qr_params_{ticker}.csv", index_label="variable")
    q_process.round(6).to_csv(TABLES_DIR / f"quantile_process_{ticker}.csv", index=False)

    # 6. Salvataggio grafico in output/module1_quantile_var/figs/
    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), gridspec_kw={"height_ratios": [2, 1.2]})

    axes[0].plot(y.index, y, color="steelblue", alpha=0.55, lw=0.8, label=f"{ticker} log-return (%)")
    axes[0].plot(q_qr.index, q_qr, color="darkorange", lw=1.1, label=f"Quantile Reg ({int(tau*100)}%) - Hit: {hit_qr:.2%}")
    axes[0].plot(q_caviar.index, q_caviar, color="crimson", lw=1.2, label=f"CAViaR SAV ({int(tau*100)}%) - Hit: {hit_cav:.2%}")
    axes[0].set_title(f"{ticker}: Rendimenti giornalieri e Quantili di Rischio ({int(tau*100)}%)")
    axes[0].set_ylabel("%")
    axes[0].legend(loc="lower left")
    axes[0].grid(alpha=0.25)

    axes[1].plot(q_process["tau"], q_process["park_lag1"], marker="o", color="black", label="Coeff. Parkinson(t-1)")
    axes[1].fill_between(
        q_process["tau"],
        q_process["park_ci_low"],
        q_process["park_ci_high"],
        color="gray",
        alpha=0.25,
        label="IC 95%",
    )
    axes[1].axhline(0, color="red", linestyle="--", lw=0.8)
    axes[1].set_title(f"{ticker}: Quantile Process — Effetto asimmetrico della volatilità intraday")
    axes[1].set_xlabel("Quantile τ")
    axes[1].set_ylabel("Coefficiente β_park(τ)")
    axes[1].legend(loc="lower left")
    axes[1].grid(alpha=0.25)

    plt.tight_layout()
    fig_path = FIGS_DIR / f"var_quantile_process_{ticker}.png"
    plt.savefig(fig_path, dpi=150)
    plt.close(fig)

    return {
        "ticker": ticker,
        "tau": tau,
        "qr_summary_table": qr_table,
        "caviar_params": caviar_params,
        "hit_rate_qr": hit_qr,
        "hit_rate_caviar": hit_cav,
        "fig_path": fig_path,
    }


def run_module1(tickers: list[str], tau: float = 0.05) -> pd.DataFrame:
    """Esegue il Modulo 1 su una lista di titoli e salva la tabella riepilogativa."""
    summary_rows = []
    for ticker in tickers:
        res = run_quantile_analysis(ticker=ticker, tau=tau)
        summary_rows.append({
            "ticker": ticker,
            "tau": tau,
            "caviar_beta0": res["caviar_params"]["beta0"],
            "caviar_beta1_pers": res["caviar_params"]["beta1_pers"],
            "caviar_beta2_shock": res["caviar_params"]["beta2_shock"],
            "hit_rate_qr": res["hit_rate_qr"],
            "hit_rate_caviar": res["hit_rate_caviar"],
        })

    summary_df = pd.DataFrame(summary_rows).set_index("ticker")
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    summary_df.round(6).to_csv(TABLES_DIR / "summary_var_backtest.csv")
    return summary_df