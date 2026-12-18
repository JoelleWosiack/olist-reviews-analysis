# Análise de Avaliações de E-commerce (Olist): NLP Clássico, ML Tabular e LLM

Este projeto investiga como o texto das avaliações de clientes e os dados logísticos de entrega permitem prever avaliações negativas no e-commerce brasileiro (Olist) e avalia o ganho prático — em interpretabilidade, latência e custo — de utilizar um LLM local (`qwen2.5:3b` via Ollama) com saída estruturada (`Pydantic`) para diagnosticar a causa raiz das reclamações.

---

## Pergunta de Pesquisa e Principais Resultados

**Pergunta de pesquisa:**
> *Em que medida o texto da avaliação do cliente e os dados logísticos (como atraso na entrega) permitem prever avaliações negativas, e quanto um LLM agrega na extração estruturada do motivo da reclamação em comparação a métodos clássicos de NLP?*

**Principais achados (39.669 avaliações reais com comentário):**
- Pedidos entregues com atraso (10,9% do total) apresentam **66,8%** de avaliações negativas (1–2 estrelas), contra apenas **18,1%** nos pedidos entregues no prazo (quase **3,7x maior**).
- Na predição de avaliações negativas (conjunto de teste com 7.934 pedidos):
  - **Baseline (Classe Majoritária):** Macro-F1 = `0.434` | Balanced Accuracy = `0.500` (`0.001s`)
  - **ML Tabular (Logística + Pedido):** Macro-F1 = `0.717` | Balanced Accuracy = `0.692` (`0.93s`)
  - **NLP Clássico (TF-IDF + LogReg):** Macro-F1 = `0.873` | Balanced Accuracy = `0.912` | Recall (Neg) = `0.934` (`0.73s`)
  - **Combinado (TF-IDF + Tabular):** Macro-F1 = `0.878` | Balanced Accuracy = `0.915` | Recall (Neg) = `0.934` (`1.09s`)
- O pipeline também inclui a frente de **LLM local (`qwen2.5:3b` via Ollama + `Pydantic`)** para extração estruturada da causa raiz das reclamações, permitindo uma arquitetura híbrida: triagem em massa em ~1 segundo com TF-IDF + Tabular e diagnóstico qualitativo via LLM apenas nos casos negativos.

![Análise Exploratória Olist](docs/figures/eda_overview.png)
![Comparação de Modelos](docs/figures/model_comparison.png)

---

## Página Publicada e Workflow

- **Relatório publicado (GitHub Pages):** `https://<SEU-USUARIO>.github.io/olist-reviews-analysis/` *(atualize após subir no GitHub)*
- **Status do Workflow:** `[![Pipeline](https://github.com/<SEU-USUARIO>/olist-reviews-analysis/actions/workflows/pipeline.yml/badge.svg)](https://github.com/<SEU-USUARIO>/olist-reviews-analysis/actions/workflows/pipeline.yml)` *(atualize após subir no GitHub)*

---

## Dados

- **Fonte:** [Brazilian E-Commerce Public Dataset by Olist — Kaggle](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)
- **Data de obtenção:** Dezembro de 2026
- **Licença:** [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)
- **Dicionário de variáveis completo:** disponível em [`data/README.md`](data/README.md). Principais variáveis: `review_score`, `is_negative` (alvo), `review_text`, `delivery_delay_days`, `delivery_time_days`, `total_price`, `total_freight`, `n_items` e `product_category_name`.

---

## Metodologia

1. **Preparação e validação (`src/data_prep.py`):** validação de schema, junção de pedidos entregues, avaliações com comentário e itens/produtos, cálculo de atraso de entrega e criação do alvo binário `is_negative` (`review_score <= 2`).
2. **Baseline:** `DummyClassifier(strategy="most_frequent")`.
3. **Frente (a) — NLP Clássico (`src/modeling_classic.py`):** vetorização `TF-IDF` (unigramas e bigramas) + `LogisticRegression` balanceada.
4. **Frente (b) — ML Tabular e Híbrido (`src/modeling_classic.py`):** `HistGradientBoostingClassifier` com variáveis logísticas/preço e modelo combinado `TF-IDF + Tabular`.
5. **Frente (c) — LLM Estruturado (`src/llm_extraction.py`):** extração de causa raiz em avaliações negativas usando Ollama (`qwen2.5:3b`) com schema `Pydantic` (`ComplaintExtraction`), temperatura `0`, `seed=42`, registro de latência/tokens e cache versionado para reprodutibilidade no GitHub Actions.
6. **Publicação (`src/build_report.py`):** geração automática de `docs/index.html` e publicação via GitHub Pages.

---

## Instruções de Reprodução

Testado em ambiente Python limpo:

```bash
# 1. Clonar o repositório e criar ambiente virtual
python3 -m venv .venv
source .venv/bin/activate

# 2. Instalar dependências com versões fixadas
pip install -r requirements.txt

# 3. Configurar variáveis de ambiente
cp .env.example .env

# 4. Baixar os CSVs da Olist no Kaggle e colocá-los em data/raw/
python data/download_data.py

# 5. Executar testes e o pipeline completo
pytest -v
python -m src.run_pipeline
```

Para rodar a extração do LLM ao vivo com Ollama local:
```bash
ollama pull qwen2.5:3b
RUN_LLM_LIVE=true python -m src.run_pipeline
```

---

## Limitações e Próximos Passos

- **Viés de autosseleção:** apenas clientes que escreveram comentário entram na modelagem textual.
- **Limitações lexicais e de domínio:** modelos baseados em TF-IDF têm dificuldade com ironia e negações longas; o modelo local `qwen2.5:3b` pode cometer erros em gírias regionais.
- **Próximos passos:** comparar `qwen2.5:3b` com modelos maiores em nuvem em uma amostra anotada manualmente (ground truth humano) e incorporar embeddings densos em português.

---

## Uso de Ferramentas de IA e Referências

- **Declaração de uso de IA:** Assistente de IA (Cursor) foi utilizado como apoio na estruturação do repositório, escrita modular de código Python, configuração do workflow de GitHub Actions e revisão de documentação. Todos os resultados, métricas, interpretações e decisões metodológicas foram verificados e validados pela autora.
- **Principais referências e bibliotecas:** `pandas`, `scikit-learn`, `matplotlib`, `seaborn`, `pydantic`, `pytest`, `Ollama`, e materiais da disciplina *Data Science com LLMs* (Profa. Deisy Morselli Gysi, UFPR).
