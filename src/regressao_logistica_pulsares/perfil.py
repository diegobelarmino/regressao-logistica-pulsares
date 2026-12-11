"""Perfil da base: balanceamento, distribuições e correlações."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .dados import ALVO, FEATURES


def balanceamento(base: pd.DataFrame) -> pd.DataFrame:
    """Contagem e proporção de cada classe."""
    contagem = base[ALVO].value_counts().sort_index()
    total = len(base)
    return pd.DataFrame(
        {
            "classe": contagem.index,
            "observacoes": contagem.to_numpy(),
            "proporcao": (contagem / total).to_numpy(),
        }
    ).reset_index(drop=True)


def descritivas_por_classe(base: pd.DataFrame) -> pd.DataFrame:
    """Média, desvio, mediana, mínimo, máximo e d de Cohen de cada feature."""
    linhas = []
    for feature in FEATURES:
        sem = base.loc[base[ALVO] == 0, feature]
        com = base.loc[base[ALVO] == 1, feature]
        variancia_conjunta = ((len(sem) - 1) * sem.var() + (len(com) - 1) * com.var()) / (
            len(sem) + len(com) - 2
        )
        linhas.append(
            {
                "variavel": feature,
                "media_sem": sem.mean(),
                "media_com": com.mean(),
                "desvio_sem": sem.std(),
                "desvio_com": com.std(),
                "mediana_sem": sem.median(),
                "mediana_com": com.median(),
                "minimo": base[feature].min(),
                "maximo": base[feature].max(),
                "diferenca_relativa": (com.mean() - sem.mean()) / abs(sem.mean()),
                "cohen_d": (com.mean() - sem.mean()) / np.sqrt(variancia_conjunta),
            }
        )
    return pd.DataFrame(linhas).set_index("variavel")


def correlacoes(base: pd.DataFrame) -> pd.Series:
    """Correlação de Pearson de cada variável com o alvo."""
    return (
        base[FEATURES + [ALVO]]
        .corr()[ALVO]
        .drop(ALVO)
        .sort_values(key=lambda serie: serie.abs(), ascending=False)
    )


def matriz_correlacao(base: pd.DataFrame) -> pd.DataFrame:
    """Matriz completa, incluindo o alvo, para o mapa de calor."""
    return base[FEATURES + [ALVO]].corr()


def contagem_por_classe(base: pd.DataFrame) -> dict[int, int]:
    """Contagem por classe, em formato simples para o relatório."""
    contagem = base[ALVO].value_counts().sort_index()
    return {int(classe): int(valor) for classe, valor in contagem.items()}
