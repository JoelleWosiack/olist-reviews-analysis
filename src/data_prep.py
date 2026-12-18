"""Preparação, validação de contrato e consolidação dos dados da Olist."""

from __future__ import annotations

import re
from pathlib import Path
import numpy as np
import pandas as pd

from src.config import PROCESSED_DIR, RAW_DIR

REQUIRED_REVIEWS_COLS = {
    "review_id",
    "order_id",
    "review_score",
    "review_comment_title",
    "review_comment_message",
}
REQUIRED_ORDERS_COLS = {
    "order_id",
    "order_status",
    "order_purchase_timestamp",
    "order_delivered_customer_date",
    "order_estimated_delivery_date",
}
REQUIRED_ITEMS_COLS = {"order_id", "product_id", "price", "freight_value"}
REQUIRED_PRODUCTS_COLS = {"product_id", "product_category_name"}


def _validate_columns(df: pd.DataFrame, required: set[str], name: str) -> None:
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Colunas ausentes em {name}: {sorted(missing)}")


def clean_text(text: str) -> str:
    """Normaliza espaços e quebras de linha preservando pontuação e acentuação."""
    if not isinstance(text, str):
        return ""
    text = re.sub(r"\s+", " ", text).strip()
    return text


def build_consolidated_dataset(
    raw_dir: Path = RAW_DIR,
    output_path: Path = PROCESSED_DIR / "olist_reviews_clean.csv",
) -> pd.DataFrame:
    """Carrega os CSVs da Olist, valida o schema, faz o join e gera features."""
    reviews = pd.read_csv(raw_dir / "olist_order_reviews_dataset.csv")
    orders = pd.read_csv(raw_dir / "olist_orders_dataset.csv")
    items = pd.read_csv(raw_dir / "olist_order_items_dataset.csv")
    products = pd.read_csv(raw_dir / "olist_products_dataset.csv")

    _validate_columns(reviews, REQUIRED_REVIEWS_COLS, "reviews")
    _validate_columns(orders, REQUIRED_ORDERS_COLS, "orders")
    _validate_columns(items, REQUIRED_ITEMS_COLS, "items")
    _validate_columns(products, REQUIRED_PRODUCTS_COLS, "products")

    # Consolida texto da avaliação e mantém apenas avaliações com comentário real
    title = reviews["review_comment_title"].fillna("").astype(str)
    msg = reviews["review_comment_message"].fillna("").astype(str)
    reviews["review_text"] = (title + " " + msg).map(clean_text)
    reviews = reviews[reviews["review_text"].str.len() >= 5].copy()
    reviews = reviews.drop_duplicates(subset=["order_id"], keep="first")

    # Features logísticas de pedidos entregues
    orders = orders[orders["order_status"] == "delivered"].copy()
    for col in [
        "order_purchase_timestamp",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ]:
        orders[col] = pd.to_datetime(orders[col], errors="coerce")

    orders["delivery_delay_days"] = (
        orders["order_delivered_customer_date"] - orders["order_estimated_delivery_date"]
    ).dt.total_seconds() / 86400.0
    orders["delivery_time_days"] = (
        orders["order_delivered_customer_date"] - orders["order_purchase_timestamp"]
    ).dt.total_seconds() / 86400.0

    # Agrega itens e categoria principal por pedido
    items_prod = items.merge(
        products[["product_id", "product_category_name"]],
        on="product_id",
        how="left",
    )
    items_agg = (
        items_prod.groupby("order_id", as_index=False)
        .agg(
            total_price=("price", "sum"),
            total_freight=("freight_value", "sum"),
            n_items=("product_id", "count"),
            product_category_name=("product_category_name", "first"),
        )
    )

    df = (
        reviews[["review_id", "order_id", "review_score", "review_text"]]
        .merge(
            orders[["order_id", "delivery_delay_days", "delivery_time_days"]],
            on="order_id",
            how="inner",
        )
        .merge(items_agg, on="order_id", how="inner")
    )

    df = df.dropna(subset=["delivery_delay_days", "delivery_time_days", "total_price"]).copy()
    df["product_category_name"] = df["product_category_name"].fillna("desconhecida")
    df["is_negative"] = (df["review_score"] <= 2).astype(int)
    df["text_len"] = df["review_text"].str.len()
    df["delivery_delay_days"] = np.clip(df["delivery_delay_days"], -60, 120)
    df["delivery_time_days"] = np.clip(df["delivery_time_days"], 0, 180)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Dataset consolidado salvo em {output_path} ({len(df):,} linhas).")
    return df


if __name__ == "__main__":
    build_consolidated_dataset()
