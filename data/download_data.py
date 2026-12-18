"""Script de obtenção e validação dos arquivos brutos do dataset Olist."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parent / "raw"
REQUIRED_FILES = [
    "olist_order_reviews_dataset.csv",
    "olist_orders_dataset.csv",
    "olist_order_items_dataset.csv",
    "olist_products_dataset.csv",
]


def check_raw_files() -> list[str]:
    """Retorna a lista de arquivos obrigatórios ausentes em data/raw/."""
    return [f for f in REQUIRED_FILES if not (RAW_DIR / f).is_file()]


def download_via_kaggle() -> None:
    """Baixa o dataset via CLI oficial do Kaggle se credenciais estiverem disponíveis."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    cmd = [
        "kaggle",
        "datasets",
        "download",
        "-d",
        "olistbr/brazilian-ecommerce",
        "-p",
        str(RAW_DIR),
        "--unzip",
    ]
    print("Baixando dataset Olist via Kaggle CLI...")
    subprocess.run(cmd, check=True)


def main() -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    missing = check_raw_files()
    if not missing:
        print(f"Todos os {len(REQUIRED_FILES)} arquivos obrigatórios já estão em {RAW_DIR}.")
        return 0

    has_kaggle_creds = (
        (Path.home() / ".kaggle" / "kaggle.json").is_file()
        or (os.getenv("KAGGLE_USERNAME") and os.getenv("KAGGLE_KEY"))
    )

    if has_kaggle_creds:
        try:
            download_via_kaggle()
            missing = check_raw_files()
            if not missing:
                print("Download concluído e validado com sucesso.")
                return 0
        except Exception as exc:
            print(f"Falha ao baixar via Kaggle CLI: {exc}", file=sys.stderr)

    print("Arquivos ausentes em data/raw/:", ", ".join(missing))
    print(
        "\nComo obter os dados:\n"
        "1. Acesse https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce\n"
        "2. Faça o download e extraia os CSVs em data/raw/\n"
        "3. Execute novamente: python data/download_data.py"
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
