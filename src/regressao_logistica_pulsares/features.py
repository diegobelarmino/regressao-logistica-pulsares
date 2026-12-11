"""Matriz de entrada e nomes legíveis das variáveis."""

from __future__ import annotations

import pandas as pd

from .dados import ALVO, FEATURES, NOMES_LEGIVEIS


def matriz(base: pd.DataFrame, colunas: list[str] | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """X e y, opcionalmente restritos a um subconjunto de features."""
    escolhidas = FEATURES if colunas is None else list(colunas)
    ausentes = [coluna for coluna in escolhidas if coluna not in base.columns]
    if ausentes:
        raise ValueError(f"Features ausentes: {', '.join(ausentes)}")
    return base[escolhidas], base[ALVO]


def nomes_legiveis(colunas: list[str] | None = None) -> list[str]:
    """Traduz os nomes internos para o texto usado no relatório."""
    escolhidas = FEATURES if colunas is None else list(colunas)
    return [NOMES_LEGIVEIS.get(coluna, coluna) for coluna in escolhidas]
