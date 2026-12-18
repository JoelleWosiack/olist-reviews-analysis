"""Gera o relatório estático em HTML (docs/index.html) para publicação no GitHub Pages."""

from __future__ import annotations

import json
from pathlib import Path

from src.config import DOCS_DIR, PROCESSED_DIR


def build_html_report(
    processed_dir: Path = PROCESSED_DIR,
    output_path: Path = DOCS_DIR / "index.html",
) -> Path:
    eda = json.loads((processed_dir / "eda_summary.json").read_text(encoding="utf-8"))
    metrics = json.loads((processed_dir / "classic_metrics.json").read_text(encoding="utf-8"))
    llm = json.loads((processed_dir / "llm_summary.json").read_text(encoding="utf-8"))

    rows_html = "\n".join(
        f"<tr><td>{m['model']}</td><td>{m['macro_f1']:.3f}</td>"
        f"<td>{m['balanced_accuracy']:.3f}</td><td>{m['precision_neg']:.3f}</td>"
        f"<td>{m['recall_neg']:.3f}</td><td>{m['elapsed_seconds']:.2f}s</td></tr>"
        for m in metrics
    )

    llm_cats = "".join(
        f"<li><strong>{k}</strong>: {v} avaliações</li>"
        for k, v in llm.get("category_distribution", {}).items()
    ) or "<li>Execute com <code>RUN_LLM_LIVE=true</code> e Ollama ativo para popular as categorias.</li>"

    html = f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Análise de Avaliações Olist — NLP Clássico, ML Tabular e LLM</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; max-width: 960px; margin: 2rem auto; padding: 0 1.25rem; color: #1a202c; line-height: 1.6; }}
    h1, h2 {{ color: #2b6cb0; }}
    .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 1rem; margin: 1.5rem 0; }}
    .kpi {{ background: #f7fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 1rem; }}
    .kpi strong {{ display: block; font-size: 1.5rem; color: #2d3748; }}
    table {{ width: 100%; border-collapse: collapse; margin: 1.25rem 0; }}
    th, td {{ border: 1px solid #e2e8f0; padding: 0.6rem 0.75rem; text-align: left; }}
    th {{ background: #edf2f7; }}
    img {{ max-width: 100%; border: 1px solid #e2e8f0; border-radius: 8px; margin: 1rem 0; }}
    footer {{ margin-top: 3rem; font-size: 0.9rem; color: #718096; border-top: 1px solid #e2e8f0; padding-top: 1rem; }}
  </style>
</head>
<body>
  <h1>Análise de Avaliações de E-commerce (Olist)</h1>
  <p><strong>Pergunta de pesquisa:</strong> Em que medida o texto da avaliação do cliente e os dados logísticos (como atraso na entrega) permitem prever avaliações negativas, e quanto um LLM agrega na extração estruturada do motivo da reclamação em comparação a métodos clássicos?</p>

  <div class="kpi-grid">
    <div class="kpi"><span>Avaliações analisadas</span><strong>{eda['n_rows']:,}</strong></div>
    <div class="kpi"><span>Taxa de negativas (1–2★)</span><strong>{eda['negative_rate']*100:.1f}%</strong></div>
    <div class="kpi"><span>Pedidos com atraso</span><strong>{eda['pct_delayed_orders']*100:.1f}%</strong></div>
    <div class="kpi"><span>Negativas quando há atraso</span><strong>{eda['negative_rate_if_delayed']*100:.1f}%</strong></div>
  </div>

  <h2>1. Análise Exploratória</h2>
  <img src="figures/eda_overview.png" alt="Distribuição das notas e impacto do atraso na entrega" />

  <h2>2. Comparação de Modelos (Baseline vs. Tabular vs. NLP Clássico)</h2>
  <table>
    <thead>
      <tr><th>Modelo</th><th>Macro-F1</th><th>Balanced Acc.</th><th>Precision (Neg)</th><th>Recall (Neg)</th><th>Tempo</th></tr>
    </thead>
    <tbody>
      {rows_html}
    </tbody>
  </table>
  <img src="figures/model_comparison.png" alt="Comparação de Macro-F1 e Matriz de Confusão" />

  <h2>3. Extração Estruturada de Causa Raiz com LLM ({llm['model']})</h2>
  <p>Modo: <code>{llm['mode']}</code> | Amostra processada: <strong>{llm['n_processed']}</strong> | Taxa de JSON válido: <strong>{llm['parse_success_rate']*100:.1f}%</strong> | Latência média: <strong>{llm['avg_latency_seconds']:.2f}s</strong> | Custo estimado: <strong>US$ {llm['estimated_cost_usd']:.2f}</strong> (execução local).</p>
  <ul>{llm_cats}</ul>

  <h2>4. Limitações, Vieses e Custos</h2>
  <ul>
    <li><strong>Viés de autosseleção:</strong> apenas pedidos com comentário escrito entram na análise textual; clientes muito insatisfeitos tendem a comentar mais.</li>
    <li><strong>Limitação lexical:</strong> TF-IDF não captura ironia nem relações semânticas complexas.</li>
    <li><strong>Custo e latência do LLM:</strong> mesmo local (custo financeiro zero), a latência por avaliação é ordens de grandeza maior que a do modelo TF-IDF, justificando o uso híbrido (classificação rápida clássica + LLM apenas nos casos negativos para diagnóstico).</li>
  </ul>

  <footer>
    Projeto Integrador — Especialização em Inteligência Artificial Generativa (UFPR) | Dados: Olist (CC BY-NC-SA 4.0)
  </footer>
</body>
</html>
"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")
    print(f"Relatório estático gerado em {output_path}.")
    return output_path
