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