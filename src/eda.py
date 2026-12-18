"""Análise Exploratória de Dados (EDA) e geração de figuras."""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import FIGURES_DIR, PROCESSED_DIR

sns.set_theme(style="whitegrid")


def run_eda(
    df: pd.DataFrame,
    figures_dir: Path = FIGURES_DIR,
    stats_path: Path = PROCESSED_DIR / "eda_summary.json",
) -> dict:
    """Gera estatísticas descritivas e gráficos exploratórios."""
    figures_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "n_rows": int(len(df)),
        "negative_rate": float(df["is_negative"].mean()),
        "avg_text_len": float(df["text_len"].mean()),
        "pct_delayed_orders": float((df["delivery_delay_days"] > 0).mean()),
        "negative_rate_if_delayed": float(
            df.loc[df["delivery_delay_days"] > 0, "is_negative"].mean()
        ),
        "negative_rate_if_on_time": float(
            df.loc[df["delivery_delay_days"] <= 0, "is_negative"].mean()
        ),
    }

    # Figura 1: Distribuição das notas e taxa de negatividade por atraso
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    score_counts = df["review_score"].value_counts().sort_index()
    sns.barplot(x=score_counts.index, y=score_counts.values, ax=axes[0], color="#2b6cb0")
    axes[0].set_title("Distribuição das Notas de Avaliação (Olist)")
    axes[0].set_xlabel("Nota (1 a 5 estrelas)")
    axes[0].set_ylabel("Quantidade de avaliações")

    delay_flag = df["delivery_delay_days"].gt(0).map({True: "Com atraso", False: "No prazo"})
    neg_by_delay = df.groupby(delay_flag)["is_negative"].mean() * 100
    sns.barplot(x=neg_by_delay.index, y=neg_by_delay.values, ax=axes[1], palette=["#38a169", "#e53e3e"])
    axes[1].set_title("Taxa de Avaliações Negativas (1–2★) por Atraso")
    axes[1].set_xlabel("Status da entrega")
    axes[1].set_ylabel("% de avaliações negativas")
    axes[1].set_ylim(0, 100)

    plt.tight_layout()
    fig.savefig(figures_dir / "eda_overview.png", dpi=150)
    plt.close(fig)

    stats_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"EDA concluída. Resumo salvo em {stats_path}.")
    return summary
