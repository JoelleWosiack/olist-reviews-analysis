"""Testes automatizados para validação de contrato de dados e componentes do pipeline."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data_prep import _validate_columns, clean_text
from src.llm_extraction import ComplaintExtraction


def test_clean_text_normalizes_whitespace() -> None:
    assert clean_text("  Produto   chegou \n atrasado!  ") == "Produto chegou atrasado!"
    assert clean_text(None) == ""


def test_validate_columns_raises_on_missing() -> None:
    df = pd.DataFrame({"review_id": ["1"]})
    with pytest.raises(ValueError, match="Colunas ausentes"):
        _validate_columns(df, {"review_id", "order_id"}, "reviews")


def test_complaint_extraction_schema_validates() -> None:
    item = ComplaintExtraction(
        categoria_principal="atraso_entrega",
        menciona_atraso=True,
        resumo_curto="Pedido entregue 10 dias após o prazo estimado.",
    )
    assert item.categoria_principal == "atraso_entrega"
    assert item.menciona_atraso is True
