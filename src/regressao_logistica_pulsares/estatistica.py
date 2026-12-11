"""Incerteza das métricas por bootstrap.

As linhas são independentes (não há medições repetidas), então o bootstrap
reamostra observações com reposição. O mesmo índice é usado nos dois modelos
quando a diferença é pareada.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from .avaliacao import metricas

METRICAS_PADRAO = (
    "roc_auc",
    "pr_auc",
    "acuracia",
    "sensibilidade",
    "especificidade",
    "precisao",
    "f1",
    "brier",
)


def bootstrap_intervalos(
    base: pd.DataFrame,
    probabilidade: Sequence[float],
    limiar: float = 0.5,
    n_boot: int = 1_000,
    confianca: float = 0.95,
    semente: int = 42,
) -> pd.DataFrame:
    """Intervalo percentil para as métricas no limiar dado."""
    if n_boot < 50:
        raise ValueError("Use pelo menos 50 reamostragens.")
    if not 0 < confianca < 1:
        raise ValueError("A confiança precisa estar entre 0 e 1.")

    y = base["target_class"].to_numpy()
    prob = np.asarray(probabilidade, dtype=float)
    gerador = np.random.default_rng(semente)
    alfa = (1 - confianca) / 2
    amostras: dict[str, list[float]] = {metrica: [] for metrica in METRICAS_PADRAO}

    for _ in range(n_boot):
        idx = gerador.integers(0, len(y), size=len(y))
        avaliacao = metricas(y[idx], prob[idx], limiar)
        for metrica in METRICAS_PADRAO:
            amostras[metrica].append(avaliacao[metrica])

    pontual = metricas(y, prob, limiar)
    linhas = []
    for metrica, valores in amostras.items():
        inferior, superior = np.percentile(valores, [alfa * 100, (1 - alfa) * 100])
        linhas.append(
            {
                "metrica": metrica,
                "valor": pontual[metrica],
                "inferior": float(inferior),
                "superior": float(superior),
            }
        )
    return pd.DataFrame(linhas).set_index("metrica")


def bootstrap_diferenca(
    base: pd.DataFrame,
    probabilidade_a: Sequence[float],
    probabilidade_b: Sequence[float],
    metrica: str = "pr_auc",
    limiar: float = 0.5,
    n_boot: int = 1_000,
    semente: int = 42,
) -> dict[str, float]:
    """Diferença entre dois modelos, com reamostragem pareada."""
    if metrica not in METRICAS_PADRAO:
        raise ValueError(f"Métrica desconhecida: {metrica}")
    if n_boot < 50:
        raise ValueError("Use pelo menos 50 reamostragens.")

    y = base["target_class"].to_numpy()
    prob_a = np.asarray(probabilidade_a, dtype=float)
    prob_b = np.asarray(probabilidade_b, dtype=float)
    gerador = np.random.default_rng(semente)
    diferencas = []

    for _ in range(n_boot):
        idx = gerador.integers(0, len(y), size=len(y))
        valor_a = metricas(y[idx], prob_a[idx], limiar)[metrica]
        valor_b = metricas(y[idx], prob_b[idx], limiar)[metrica]
        diferencas.append(valor_a - valor_b)

    diferencas_array = np.asarray(diferencas)
    inferior, superior = np.percentile(diferencas_array, [2.5, 97.5])
    p_menor = (np.count_nonzero(diferencas_array <= 0) + 1) / (n_boot + 1)
    p_maior = (np.count_nonzero(diferencas_array >= 0) + 1) / (n_boot + 1)
    p_valor = min(1.0, 2 * min(p_menor, p_maior))
    pontual = metricas(y, prob_a, limiar)[metrica] - metricas(y, prob_b, limiar)[metrica]

    return {
        "metrica": metrica,
        "diferenca": float(pontual),
        "inferior": float(inferior),
        "superior": float(superior),
        "p_valor": float(p_valor),
    }
