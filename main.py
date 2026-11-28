from src.preprocessing import run_preprocessing


def main() -> None:
    reg_df, sys_df, macro_df = run_preprocessing()
    print("regional_metrics:", reg_df.shape)
    print("system_metrics:  ", sys_df.shape)
    print("macro_metrics:   ", macro_df.shape)
    print("\nPrime 3 righe macro_metrics:")
    print(macro_df.head(3).round(4))


if __name__ == "__main__":
    main()

    from src.quantile_var import run_quantile_analysis


def main() -> None:
    for ticker in ["KRE", "JPM"]:
        res = run_quantile_analysis(ticker=ticker, tau=0.05)
        print(f"\n==================== {ticker} (VaR 5%) ====================")
        print(res["qr_summary_table"].round(4))
        print("Parametri CAViaR:", {k: round(v, 4) for k, v in res["caviar_params"].items()})
        print(f"Hit Rate (target 5.00%): QR = {res['hit_rate_qr']:.2%} | CAViaR = {res['hit_rate_caviar']:.2%}")
        print(f"Grafico salvato in: {res['fig_path']}")


if __name__ == "__main__":
    main()