from pathlib import Path
from src.preprocessing import run_preprocessing
from src.quantile_var import run_module1
from src.systemic_risk import run_module2
from src.networks import run_module3

PROC_DIR = Path("data/processed")


def main() -> None:
    required_files = ["regional_metrics.csv", "system_metrics.csv", "macro_metrics.csv"]
    if not all((PROC_DIR / f).exists() for f in required_files):
        reg_df, _, _ = run_preprocessing()
        print(f"Preprocessing completato: {len(reg_df)} righe allineate.")

    tickers = ["KRE", "ZION", "FCNCA", "JPM", "BAC"]
    summary_m1 = run_module1(tickers=tickers, tau=0.05)
    print("\n=== Modulo 1: VaR 5% (QR vs CAViaR) ===")
    print(summary_m1.round(4))

    summary_m2 = run_module2(tau=0.05, system_proxy="XLF")
    print("\n=== Modulo 2: Rischio Sistemico (MES & -ΔCoVaR 5% vs XLF) ===")
    print(summary_m2.round(4))

    res_m3 = run_module3(lags=2, horizon=10, granger_alpha=0.05)
    print(f"\n=== Modulo 3: Network Spillover (Total Spillover Index = {res_m3['tsi']:.2f}%) ===")
    print(res_m3["summary"].round(4))


if __name__ == "__main__":
    main()