"""Frente (c) — Extração estruturada de causa raiz com LLM (Ollama + Pydantic)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Literal

import pandas as pd
import requests
from pydantic import BaseModel, Field

from src.config import (
    LLM_SAMPLE_SIZE,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    PROCESSED_DIR,
    RANDOM_SEED,
    RUN_LLM_LIVE,
)


class ComplaintExtraction(BaseModel):
    """Schema estruturado para extração de causa raiz em avaliações negativas."""

    categoria_principal: Literal[
        "atraso_entrega",
        "produto_defeituoso",
        "produto_errado_ou_incompleto",
        "atendimento_ou_cancelamento",
        "qualidade_abaixo_esperado",
        "outro",
    ] = Field(description="Categoria principal da reclamação do cliente.")
    menciona_atraso: bool = Field(description="True se o cliente menciona atraso ou não recebimento.")
    resumo_curto: str = Field(max_length=160, description="Resumo objetivo da reclamação em 1 frase.")


SYSTEM_PROMPT = (
    "Você é um analista de dados de e-commerce. Leia a avaliação de um cliente brasileiro "
    "e responda APENAS com um JSON válido contendo as chaves: "
    "categoria_principal, menciona_atraso (true/false) e resumo_curto."
)


def _call_ollama(review_text: str) -> tuple[ComplaintExtraction, dict]:
    payload = {
        "model": OLLAMA_MODEL,
        "stream": False,
        "format": ComplaintExtraction.model_json_schema(),
        "options": {"temperature": 0, "seed": RANDOM_SEED},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Avaliação do cliente:\n{review_text}"},
        ],
    }
    t0 = time.perf_counter()
    resp = requests.post(f"{OLLAMA_BASE_URL}/api/chat", json=payload, timeout=60)
    resp.raise_for_status()
    elapsed = time.perf_counter() - t0
    data = resp.json()
    parsed = ComplaintExtraction.model_validate_json(data["message"]["content"])
    meta = {
        "elapsed_seconds": round(elapsed, 3),
        "prompt_tokens": int(data.get("prompt_eval_count", 0)),
        "completion_tokens": int(data.get("eval_count", 0)),
    }
    return parsed, meta


def run_llm_extraction(
    df: pd.DataFrame,
    cache_path: Path = PROCESSED_DIR / "llm_extractions.jsonl",
    summary_path: Path = PROCESSED_DIR / "llm_summary.json",
) -> dict:
    """Executa extração estruturada via Ollama ou reutiliza cache versionado para o CI."""
    neg_df = df[df["is_negative"] == 1].copy()
    sample = neg_df.sample(n=min(LLM_SAMPLE_SIZE, len(neg_df)), random_state=RANDOM_SEED)

    records: list[dict] = []
    if not RUN_LLM_LIVE and cache_path.is_file():
        with cache_path.open("r", encoding="utf-8") as fh:
            records = [json.loads(line) for line in fh if line.strip()]
        mode = "cache"
    elif RUN_LLM_LIVE:
        mode = "live_ollama"
        failures = 0
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with cache_path.open("w", encoding="utf-8") as fh:
            for row in sample.itertuples(index=False):
                try:
                    extracted, meta = _call_ollama(row.review_text)
                    rec = {
                        "review_id": row.review_id,
                        "delivery_delay_days": float(row.delivery_delay_days),
                        **extracted.model_dump(),
                        **meta,
                        "parse_ok": True,
                    }
                except Exception as exc:
                    failures += 1
                    rec = {
                        "review_id": row.review_id,
                        "delivery_delay_days": float(row.delivery_delay_days),
                        "categoria_principal": "outro",
                        "menciona_atraso": False,
                        "resumo_curto": f"erro: {type(exc).__name__}",
                        "elapsed_seconds": 0.0,
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "parse_ok": False,
                    }
                records.append(rec)
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    else:
        mode = "skipped_no_cache"

    if records:
        rec_df = pd.DataFrame(records)
        cat_counts = rec_df["categoria_principal"].value_counts().to_dict()
        summary = {
            "mode": mode,
            "model": OLLAMA_MODEL,
            "n_processed": int(len(rec_df)),
            "parse_success_rate": float(rec_df["parse_ok"].mean()),
            "avg_latency_seconds": float(rec_df["elapsed_seconds"].mean()),
            "total_prompt_tokens": int(rec_df["prompt_tokens"].sum()),
            "total_completion_tokens": int(rec_df["completion_tokens"].sum()),
            "estimated_cost_usd": 0.0,
            "category_distribution": {k: int(v) for k, v in cat_counts.items()},
        }
    else:
        summary = {
            "mode": mode,
            "model": OLLAMA_MODEL,
            "n_processed": 0,
            "parse_success_rate": 0.0,
            "avg_latency_seconds": 0.0,
            "total_prompt_tokens": 0,
            "total_completion_tokens": 0,
            "estimated_cost_usd": 0.0,
            "category_distribution": {},
        }

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Extração LLM ({mode}) concluída. Resumo salvo em {summary_path}.")
    return summary
