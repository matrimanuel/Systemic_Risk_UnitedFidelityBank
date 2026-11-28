from pathlib import Path
import numpy as np
import pandas as pd

RAW_DIR = Path("data/raw")
PROC_DIR = Path("data/processed")
DATE_COL = "Date"
DATE_FMT = "%Y-%m-%d"


def _read_lseg_panel(filepath: Path) -> dict[str, pd.DataFrame]:
    raw = pd.read_csv(filepath, skiprows=[1, 2], index_col=0)
    raw.index = pd.to_datetime(raw.index, format=DATE_FMT, errors="coerce")
    raw = raw[raw.index.notna()].sort_index()
    raw.index.name = DATE_COL

    cols = list(raw.columns)
    close_df = raw[cols[0::3]].apply(pd.to_numeric, errors="coerce")
    high_df = raw[cols[1::3]].apply(pd.to_numeric, errors="coerce")
    low_df = raw[cols[2::3]].apply(pd.to_numeric, errors="coerce")

    clean_names = [c.lstrip(".").split(".")[0] for c in close_df.columns]
    close_df.columns = clean_names
    high_df.columns = clean_names
    low_df.columns = clean_names

    return {"close": close_df, "high": high_df, "low": low_df}


def build_equity_metrics(filepath: Path, out_filename: str) -> pd.DataFrame:
    panel = _read_lseg_panel(filepath)

    close = panel["close"].dropna(how="all").ffill()
    high = panel["high"].reindex(close.index).ffill()
    low = panel["low"].reindex(close.index).ffill()

    log_ret = 100.0 * np.log(close / close.shift(1))
    log_ret.columns = [f"{col}_log_ret" for col in log_ret.columns]

    ratio_hl = (high / low).where((high > 0) & (low > 0))
    parkinson = 100.0 * np.sqrt((np.log(ratio_hl) ** 2) / (4.0 * np.log(2.0)))
    parkinson.columns = [f"{col}_parkinson" for col in parkinson.columns]

    metrics = pd.concat([log_ret, parkinson], axis=1).iloc[1:]
    metrics.index = metrics.index.strftime(DATE_FMT)
    metrics.index.name = DATE_COL

    PROC_DIR.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(PROC_DIR / out_filename)
    return metrics


def _read_fred_series(filename_candidates: list[str], col_name: str) -> pd.Series:
    for fname in filename_candidates:
        fpath = RAW_DIR / fname
        if fpath.exists():
            df = pd.read_csv(fpath)
            s = pd.to_numeric(df.iloc[:, 1], errors="coerce")
            s.index = pd.to_datetime(df.iloc[:, 0], format=DATE_FMT, errors="coerce")
            s = s[s.index.notna()].sort_index()
            s.name = col_name
            return s
    raise FileNotFoundError(f"Nessun file trovato tra {filename_candidates} in {RAW_DIR}")


def build_macro_metrics(target_dates: pd.Index, out_filename: str = "macro_metrics.csv") -> pd.DataFrame:
    dgs10 = _read_fred_series(["DGS10.csv"], "dgs10")
    dtb3 = _read_fred_series(["DTB3.csv", "TB3MS.csv"], "dtb3")
    vix = _read_fred_series(["VIXCLS.csv"], "vix")

    # Include anche il giorno precedente al primo rendimento (2018-01-02) per calcolare diff e lag senza buchi
    target_dt = pd.to_datetime(target_dates, format=DATE_FMT)
    full_dt = target_dt.insert(0, target_dt.min() - pd.Timedelta(days=1)).unique().sort_values()

    raw_macro = pd.concat([dgs10, dtb3, vix], axis=1).reindex(full_dt).ffill()

    macro = pd.DataFrame(index=full_dt)
    macro["d_tbill_3m"] = raw_macro["dtb3"].diff()
    macro["term_spread"] = raw_macro["dgs10"] - raw_macro["dtb3"]
    macro["d_term_spread"] = macro["term_spread"].diff()
    macro["d_vix"] = raw_macro["vix"].diff()

    # Ritardo di 1 giorno (M_{t-1}) e riallineamento alle date esatte dei file azionari
    macro_lag = macro.shift(1).reindex(target_dt).bfill()
    macro_lag.columns = [f"{c}_lag1" for c in macro_lag.columns]
    macro_lag.index = macro_lag.index.strftime(DATE_FMT)
    macro_lag.index.name = DATE_COL

    PROC_DIR.mkdir(parents=True, exist_ok=True)
    macro_lag.to_csv(PROC_DIR / out_filename)
    return macro_lag


def run_preprocessing() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    reg_df = build_equity_metrics(RAW_DIR / "regional_banks.csv", "regional_metrics.csv")
    sys_df = build_equity_metrics(RAW_DIR / "system_equities.csv", "system_metrics.csv")
    macro_df = build_macro_metrics(reg_df.index, "macro_metrics.csv")
    return reg_df, sys_df, macro_df