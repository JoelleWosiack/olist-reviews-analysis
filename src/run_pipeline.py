"""Orquestrador ponta a ponta do pipeline de análise."""

from __future__ import annotations

from src.build_report import build_html_report
from src.config import PROCESSED_DIR, RAW_DIR
from src.data_prep import build_consolidated_dataset
from src.eda import run_eda
from src.llm_extraction import run_llm_extraction
from src.modeling_classic import run_classic_models


def main() -> None:
    clean_csv = PROCESSED_DIR / "olist_reviews_clean.csv"
    if (RAW_DIR / "olist_order_reviews_dataset.csv").is_file():
        df = build_consolidated_dataset()
    elif clean_csv.is_file():
        import pandas as pd

        df = pd.read_csv(clean_csv)
    else:
        raise FileNotFoundError(
            "Nenhum dado encontrado. Coloque os CSVs da Olist em data/raw/ "
            "ou execute `python data/download_data.py`."
        )

    run_eda(df)
    run_classic_models(df)
    run_llm_extraction(df)
    build_html_report()
    print("Pipeline completo executado com sucesso.")


if __name__ == "__main__":
    main()
