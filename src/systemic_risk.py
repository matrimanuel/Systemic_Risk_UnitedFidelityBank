from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm

PROC_DIR = Path("data/processed")
OUT_DIR = Path("output/module2_systemic_risk")
FIGS_DIR = OUT_DIR / "figs"
TABLES_DIR = OUT_DIR / "tables"

REGIONAL_TICKERS = ["KRE", "ZION", "KEY", "RF", "HBAN", "CFG", "FCNCA"]
SYSTEM_BANKS = ["JPM", "BAC", "C", "WFC", "GS", "MS"]


def run_module2(tau: float = 0.05, system_proxy: str = "XLF") -> pd.DataFrame:
    reg = pd.read_csv(PROC_DIR / "regional_metrics.csv", index_col="Date", parse_dates=True)
    sys = pd.read_csv(PROC_DIR / "system_metrics.csv", index_col="Date", parse_dates=True)
    macro = pd.read_csv(PROC_DIR / "macro_metrics.csv", index_col="Date", parse_dates=True)

    equities = pd.concat([reg, sys], axis=1)
    sys_ret = equities[f"{system_proxy}_log_ret"]

    # Soglia di crisi sistemica (quantile 5% incondizionato del sistema)
    sys_var_threshold = float(sys_ret.quantile(tau))
    tail_days = sys_ret <= sys_var_threshold

    X_macro = sm.add_constant(macro)
    rows = []
    dcovar_series = {}

    all_tickers = REGIONAL_TICKERS + SYSTEM_BANKS
    for ticker in all_tickers:
        r_i = equities[f"{ticker}_log_ret"]
        group = "Regional" if ticker in REGIONAL_TICKERS else "Big Bank"

        # 1. MES: perdita media attesa della banca i nei giorni di crisi del sistema
        mes_val = float(-r_i.loc[tail_days].mean())

        # 2. Delta-CoVaR (Adrian & Brunnermeier, 2016)
        qr_i_05 = sm.QuantReg(r_i, X_macro).fit(q=tau, max_iter=5000)
        qr_i_50 = sm.QuantReg(r_i, X_macro).fit(q=0.50, max_iter=5000)
        q_i_05 = qr_i_05.predict(X_macro)
        q_i_50 = qr_i_50.predict(X_macro)

        X_sys = pd.concat([X_macro, r_i.rename("r_i")], axis=1)
        qr_sys = sm.QuantReg(sys_ret, X_sys).fit(q=tau, max_iter=5000)
        beta_sys_i = float(qr_sys.params["r_i"])

        # Valore positivo = contributo aggiuntivo al VaR del sistema (in %)
        dcovar_t = -beta_sys_i * (q_i_05 - q_i_50)
        dcovar_series[ticker] = dcovar_t

        rows.append({
            "ticker": ticker,
            "group": group,
            "MES_5pct": mes_val,
            "beta_sys_given_i": beta_sys_i,
            "mean_DeltaCoVaR_5pct": float(dcovar_t.mean()),
            "max_DeltaCoVaR_5pct": float(dcovar_t.max()),
        })

    summary_df = pd.DataFrame(rows).set_index("ticker").sort_values("mean_DeltaCoVaR_5pct", ascending=False)

    # Salvataggio tabelle
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    summary_df.round(6).to_csv(TABLES_DIR / "systemic_risk_ranking.csv")
    pd.DataFrame(dcovar_series, index=equities.index).round(6).to_csv(TABLES_DIR / "dcovar_timeseries.csv")

    # Grafico 1: Scatter MES vs Delta-CoVaR + Grafico 2: Dinamica temporale Delta-CoVaR
    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    colors = {"Regional": "darkorange", "Big Bank": "steelblue"}
    for grp, sub in summary_df.groupby("group"):
        axes[0].scatter(sub["MES_5pct"], sub["mean_DeltaCoVaR_5pct"], color=colors[grp], s=75, label=grp, alpha=0.85)
        for tk, r_row in sub.iterrows():
            axes[0].annotate(tk, (r_row["MES_5pct"], r_row["mean_DeltaCoVaR_5pct"]), fontsize=8.5, xytext=(4, 3), textcoords="offset points")

    axes[0].set_title(f"Vulnerabilità (MES) vs Contributo Sistemico (-ΔCoVaR) vs {system_proxy}")
    axes[0].set_xlabel("MES 5% — Perdita attesa in crisi di sistema (%)")
    axes[0].set_ylabel("Media -ΔCoVaR 5% — Impatto sul VaR del sistema (%)")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    for tk, col in [("KRE", "darkorange"), ("ZION", "crimson"), ("FCNCA", "seagreen"), ("JPM", "steelblue")]:
        axes[1].plot(equities.index, dcovar_series[tk], label=tk, color=col, lw=1.0, alpha=0.85)

    axes[1].set_title("Dinamica temporale del contributo sistemico (-ΔCoVaR 5%)")
    axes[1].set_ylabel("-ΔCoVaR 5% (%)")
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(FIGS_DIR / "mes_vs_dcovar.png", dpi=150)
    plt.close(fig)

    return summary_df