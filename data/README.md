# Dados — Brazilian E-Commerce Public Dataset by Olist

## Fonte e Licença
- **Fonte:** [Brazilian E-Commerce Public Dataset by Olist (Kaggle)](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)
- **Autor original:** Olist
- **Licença:** [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)
- **Data de obtenção:** Dezembro de 2026 *(atualize para a data exata em que baixar os CSVs)*

## Arquivos necessários em `data/raw/`
Baixe o dataset no Kaggle e coloque os arquivos abaixo na pasta `data/raw/` (ou execute `python data/download_data.py` com credenciais do Kaggle configuradas):

1. `olist_order_reviews_dataset.csv`
2. `olist_orders_dataset.csv`
3. `olist_order_items_dataset.csv`
4. `olist_products_dataset.csv`

## Dicionário de Variáveis (Dataset Consolidado)

| Variável | Tipo | Descrição |
| :--- | :--- | :--- |
| `review_id` | `str` | Identificador único da avaliação |
| `order_id` | `str` | Identificador único do pedido |
| `review_score` | `int` | Nota atribuída pelo cliente (1 a 5) |
| `is_negative` | `int` | Variável alvo binária (`1` se `review_score <= 2`, `0` caso contrário) |
| `review_text` | `str` | Concatenação limpa de `review_comment_title` e `review_comment_message` |
| `text_len` | `int` | Quantidade de caracteres do texto da avaliação |
| `delivery_delay_days` | `float` | Diferença em dias entre entrega real e data estimada (`> 0` indica atraso) |
| `delivery_time_days` | `float` | Tempo total em dias entre compra e entrega ao cliente |
| `total_price` | `float` | Valor total dos itens do pedido (BRL) |
| `total_freight` | `float` | Valor total do frete do pedido (BRL) |
| `n_items` | `int` | Quantidade de itens no pedido |
| `product_category_name` | `str` | Categoria principal do produto comprado |
