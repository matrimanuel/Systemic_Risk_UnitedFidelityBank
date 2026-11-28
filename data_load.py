from pathlib import Path
import lseg.data as ld

RAW_DIR = Path("data/raw")
RAW_DIR.mkdir(parents=True, exist_ok=True)


def download_universe(
    rics: list[str],
    output_filename: str,
    fields: list[str] | None = None,
    start: str = "2022-01-01",
    end: str = "2026-11-27",
) -> None:
    if fields is None:
        fields = ["TRDPRC_1", "HIGH_1", "LOW_1"]

    df = ld.get_history(
        universe=rics,
        fields=fields,
        start=start,
        end=end,
    )
    out_path = RAW_DIR / output_filename
    df.to_csv(out_path)
    print(f"[{output_filename}] Righe: {len(df)} -> salvato in {out_path}")


if __name__ == "__main__":
    # Decidi qui l'elenco dei RIC (meglio RIC di LSEG Workspace che ISIN/ticker grezzi)
    regional_rics = ["KRE.P", "ZION.OQ"]

    ld.open_session()
    try:
        # Opzione A: un CSV per ogni singolo RIC usando un ciclo for
        for ric in regional_rics:
            safe_name = ric.replace(".", "_").lower() + ".csv"
            download_universe(rics=[ric], output_filename=safe_name)
    finally:
        ld.close_session()