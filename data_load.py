from pathlib import Path
import lseg.data as ld

RAW_DIR = Path("data/raw")
RAW_DIR.mkdir(parents=True, exist_ok=True)


def download_group(
    rics: list[str],
    output_filename: str,
    fields: list[str],
    start: str = "2018-01-01",
    end: str = "2026-11-28",
    skip_if_exists: bool = True,
) -> None:
    out_path = RAW_DIR / output_filename
    if skip_if_exists and out_path.exists():
        print(f"[{output_filename}] Già presente in {out_path}, download saltato.")
        return

    df = ld.get_history(
        universe=rics,
        fields=fields,
        start=start,
        end=end,
    )
    df.to_csv(out_path)
    print(f"[{output_filename}] Righe: {len(df)} -> salvato in {out_path}")


if __name__ == "__main__":
    regional_rics = [
        "KRE.P",
        "ZION.OQ",
        "KEY.N",
        "RF.N",
        "HBAN.OQ",
        "CFG.N",
        "FCNCA.OQ",
    ]

    system_rics = [
        "XLF.P",
        "JPM.N",
        "BAC.N",
        "C.N",
        "WFC.N",
        "GS.N",
        "MS.N",
    ]

    # Per i tassi e il VIX conviene scaricare i CSV da FRED in data/raw/
    # piuttosto che forzare RIC obbligazionari o indici senza permessi su Workspace.
    batches = [
        (regional_rics, "regional_banks.csv", ["TRDPRC_1", "HIGH_1", "LOW_1"]),
        (system_rics, "system_equities.csv", ["TRDPRC_1", "HIGH_1", "LOW_1"]),
    ]

    ld.open_session()
    try:
        for rics, filename, fields in batches:
            download_group(
                rics=rics,
                output_filename=filename,
                fields=fields,
                start="2018-01-01",
                end="2026-11-28",
                skip_if_exists=True,
            )
    finally:
        ld.close_session()