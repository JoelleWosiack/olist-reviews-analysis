"""Baseline, Frente (a) NLP Clássico e Frente (b) ML Tabular + Texto."""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import FIGURES_DIR, PROCESSED_DIR, RANDOM_SEED

NUM_COLS = ["delivery_delay_days", "delivery_time_days", "total_price", "total_freight", "n_items", "text_len"]
CAT_COLS = ["product_category_name"]


def _evaluate(name: str, y_true: np.ndarray, y_pred: np.ndarray, elapsed_s: float) -> dict:
    return {
        "model": name,
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "negative_f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision_neg": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall_neg": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "elapsed_seconds": round(elapsed_s, 3),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }


def run_classic_models(
    df: pd.DataFrame,
    figures_dir: Path = FIGURES_DIR,
    metrics_path: Path = PROCESSED_DIR / "classic_metrics.json",
) -> list[dict]:
    """Treina e avalia Baseline, NLP Clássico (TF-IDF) e Modelo Híbrido (Tabular + Texto)."""
    figures_dir.mkdir(parents=True, exist_ok=True)

    X = df[["review_text", *NUM_COLS, *CAT_COLS]]
    y = df["is_negative"].to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
    )

    results = []

    # 1. Baseline simples (classe majoritária)
    t0 = time.perf_counter()
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(X_train, y_train)
    y_pred_dummy = dummy.predict(X_test)
    results.append(_evaluate("Baseline (Classe Majoritária)", y_test, y_pred_dummy, time.perf_counter() - t0))

    # 2. Frente (b) — Apenas dados tabulares (logística + preço)
    t0 = time.perf_counter()
    tab_pre = ColumnTransformer(
        [
            ("num", StandardScaler(), NUM_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20, sparse_output=False), CAT_COLS),
        ]
    )
    tab_pipe = Pipeline(
        [
            ("prep", tab_pre),
            ("clf", HistGradientBoostingClassifier(random_state=RANDOM_SEED, max_depth=6)),
        ]
    )
    tab_pipe.fit(X_train, y_train)
    y_pred_tab = tab_pipe.predict(X_test)
    results.append(_evaluate("ML Tabular (Logística + Pedido)", y_test, y_pred_tab, time.perf_counter() - t0))

    # 3. Frente (a) — NLP Clássico (TF-IDF + Regressão Logística)
    t0 = time.perf_counter()
    nlp_pipe = Pipeline(
        [
            ("tfidf", TfidfVectorizer(max_features=15000, ngram_range=(1, 2), min_df=3)),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_SEED)),
        ]
    )
    nlp_pipe.fit(X_train["review_text"], y_train)
    y_pred_nlp = nlp_pipe.predict(X_test["review_text"])
    results.append(_evaluate("NLP Clássico (TF-IDF + LogReg)", y_test, y_pred_nlp, time.perf_counter() - t0))

    # 4. Combinado (NLP Clássico + Features Tabulares)
    t0 = time.perf_counter()
    combo_pre = ColumnTransformer(
        [
            ("text", TfidfVectorizer(max_features=15000, ngram_range=(1, 2), min_df=3), "review_text"),
            ("num", StandardScaler(), NUM_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), CAT_COLS),
        ]
    )
    combo_pipe = Pipeline(
        [
            ("prep", combo_pre),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_SEED)),
        ]
    )
    combo_pipe.fit(X_train, y_train)
    y_pred_combo = combo_pipe.predict(X_test)
    results.append(_evaluate("Combinado (TF-IDF + Tabular)", y_test, y_pred_combo, time.perf_counter() - t0))

    # Figura 2: Comparação de Macro-F1 e Matriz de Confusão do melhor modelo
    res_df = pd.DataFrame(results)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    sns.barplot(data=res_df, y="model", x="macro_f1", ax=axes[0], palette="viridis")
    axes[0].set_title("Comparação de Desempenho (Macro-F1 no Teste)")
    axes[0].set_xlabel("Macro-F1")
    axes[0].set_ylabel("")
    axes[0].set_xlim(0, 1.0)
    for idx, row in res_df.iterrows():
        axes[0].text(row["macro_f1"] + 0.015, idx, f"{row['macro_f1']:.3f}", va="center")

    best = max(results, key=lambda r: r["macro_f1"])
    cm = np.array(best["confusion_matrix"])
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Positiva/Neutra (0)", "Negativa (1)"],
        yticklabels=["Positiva/Neutra (0)", "Negativa (1)"],
        ax=axes[1],
    )
    axes[1].set_title(f"Matriz de Confusão — {best['model']}")
    axes[1].set_xlabel("Previsto")
    axes[1].set_ylabel("Real")

    plt.tight_layout()
    fig.savefig(figures_dir / "model_comparison.png", dpi=150)
    plt.close(fig)

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Modelagem clássica concluída. Métricas salvas em {metrics_path}.")
    return results
