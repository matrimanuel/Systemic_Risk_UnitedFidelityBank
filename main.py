from pathlib import Path
from src.preprocessing import run_preprocessing
from src.quantile_var import run_module1

PROC_DIR = Path("data/processed")


def main() -> None:
    #Modulo 0: genera i CSV processati solo se non esistono già
    required_files = ["regional_metrics.csv", "system_metrics.csv", "macro_metrics.csv"]
    if not all((PROC_DIR / f).exists() for f in required_files):
        reg_df, sys_df, macro_df = run_preprocessing()
        print(f"Preprocessing completato: {len(reg_df)} righe allineate.")

    #Modulo 1: Quantile Regression, Quantile Process e CAViaR (salva grafici e tabelle)
    tickers = ["KRE", "ZION", "FCNCA", "JPM", "BAC"]
    summary_df = run_module1(tickers=tickers, tau=0.05)

    print("\n=== Riepilogo Modulo 1 (VaR 5% - QR vs CAViaR) ===")
    print(summary_df.round(4))


if __name__ == "__main__":
    main()