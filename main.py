from pathlib import Path
from src.preprocessing import run_preprocessing
from src.quantile_var import run_module1
from src.systemic_risk import run_module2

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


if __name__ == "__main__":
    main()