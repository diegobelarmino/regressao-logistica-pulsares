"""Métricas, limiares e custo relativo.

A base é desbalanceada (~9% de pulsares). Acurácia sozinha é perigosa: prever
sempre "não-pulsar" acerta ~91%. Por isso o projeto reporta sensibilidade,
especificidade, precisão, F1, PR-AUC e Brier, e escolhe o limiar explicitamente.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

CUSTO_FALSO_NEGATIVO = 10.0
CUSTO_FALSO_POSITIVO = 1.0


def matriz(
    y_real: Sequence[int], probabilidade: Sequence[float], limiar: float = 0.5
) -> np.ndarray:
    """Matriz de confusão [[TN, FP], [FN, TP]] no limiar dado."""
    real = np.asarray(y_real, dtype=int)
    prob = np.asarray(probabilidade, dtype=float)
    previsto = (prob >= limiar).astype(int)
    return confusion_matrix(real, previsto, labels=[0, 1])


def _confusao(y_real: Sequence[int], previsto: Sequence[int]) -> dict[str, float]:
    real = np.asarray(y_real, dtype=int)
    decidido = np.asarray(previsto, dtype=int)
    tn, fp, fn, tp = confusion_matrix(real, decidido, labels=[0, 1]).ravel()
    sensibilidade = tp / (tp + fn) if (tp + fn) else 0.0
    especificidade = tn / (tn + fp) if (tn + fp) else 0.0
    precisao = tp / (tp + fp) if (tp + fp) else 0.0
    return {
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "sensibilidade": float(sensibilidade),
        "especificidade": float(especificidade),
        "precisao": float(precisao),
        "f1": float(2 * precisao * sensibilidade / (precisao + sensibilidade))
        if (precisao + sensibilidade)
        else 0.0,
        "acuracia": float((tp + tn) / (tp + tn + fp + fn)),
        "acuracia_balanceada": float((sensibilidade + especificidade) / 2),
        "custo_relativo": float(fn * CUSTO_FALSO_NEGATIVO + fp * CUSTO_FALSO_POSITIVO),
    }


def metricas_de_predicao(
    y_real: Sequence[int],
    previsto: Sequence[int],
    probabilidade: Sequence[float],
) -> dict[str, float]:
    """Métricas a partir de decisões já tomadas (limiar pode variar por linha)."""
    real = np.asarray(y_real, dtype=int)
    prob = np.asarray(probabilidade, dtype=float)
    resultado = _confusao(real, previsto)
    prob_segura = np.clip(prob, 1e-12, 1 - 1e-12)
    resultado.update(
        {
            "roc_auc": float(roc_auc_score(real, prob)),
            "pr_auc": float(average_precision_score(real, prob)),
            "brier": float(brier_score_loss(real, prob)),
            "log_loss": float(log_loss(real, prob_segura)),
        }
    )
    return resultado


def metricas(
    y_real: Sequence[int], probabilidade: Sequence[float], limiar: float = 0.5
) -> dict[str, float]:
    """Todas as métricas para um limiar, incluindo as independentes dele."""
    real = np.asarray(y_real, dtype=int)
    prob = np.asarray(probabilidade, dtype=float)
    previsto = (prob >= limiar).astype(int)
    resultado = metricas_de_predicao(real, previsto, prob)
    resultado["limiar"] = float(limiar)
    return resultado


def tabela_limiares(y_real: Sequence[int], probabilidade: Sequence[float]) -> pd.DataFrame:
    """Métricas de confusão para cada limiar em que a decisão muda.

    Os limiares são agrupados por valor; contagens cumulativas evitam recalcular
    uma matriz de confusão para cada um dos milhares de cortes possíveis.
    """
    real = np.asarray(y_real, dtype=int)
    prob = np.asarray(probabilidade, dtype=float)
    total_positivos = int(real.sum())
    total_negativos = len(real) - total_positivos

    agrupado = (
        pd.DataFrame({"p": prob, "y": real})
        .groupby("p")["y"]
        .agg(["count", "sum"])
        .sort_index(ascending=False)
    )
    positivos = agrupado["sum"].cumsum()
    preditos = agrupado["count"].cumsum()
    verdadeiros_positivos = positivos
    falsos_positivos = preditos - positivos
    falsos_negativos = total_positivos - verdadeiros_positivos
    verdadeiros_negativos = total_negativos - falsos_positivos

    sensibilidade = verdadeiros_positivos / total_positivos
    especificidade = verdadeiros_negativos / total_negativos
    precisao = verdadeiros_positivos / preditos
    denominador = precisao + sensibilidade
    f1 = np.divide(
        2 * precisao * sensibilidade,
        denominador,
        out=np.zeros_like(denominador, dtype=float),
        where=denominador > 0,
    )

    tabela = pd.DataFrame(
        {
            "limiar": agrupado.index.to_numpy(dtype=float),
            "tn": verdadeiros_negativos.to_numpy(dtype=int),
            "fp": falsos_positivos.to_numpy(dtype=int),
            "fn": falsos_negativos.to_numpy(dtype=int),
            "tp": verdadeiros_positivos.to_numpy(dtype=int),
            "sensibilidade": sensibilidade.to_numpy(dtype=float),
            "especificidade": especificidade.to_numpy(dtype=float),
            "precisao": precisao.to_numpy(dtype=float),
            "f1": f1,
            "acuracia": (verdadeiros_positivos + verdadeiros_negativos) / len(real),
            "acuracia_balanceada": (sensibilidade + especificidade) / 2,
        }
    )
    tabela["custo_relativo"] = (
        CUSTO_FALSO_NEGATIVO * tabela["fn"] + CUSTO_FALSO_POSITIVO * tabela["fp"]
    )

    extras = pd.DataFrame(
        [
            {
                "limiar": 0.0,
                "tn": 0,
                "fp": total_negativos,
                "fn": 0,
                "tp": total_positivos,
                "sensibilidade": 1.0,
                "especificidade": 0.0,
                "precisao": total_positivos / len(real),
                "f1": 2 * (total_positivos / len(real)) / (1 + total_positivos / len(real)),
                "acuracia": total_positivos / len(real),
                "acuracia_balanceada": 0.5,
                "custo_relativo": float(total_negativos * CUSTO_FALSO_POSITIVO),
            },
            {
                "limiar": 1.0,
                "tn": total_negativos,
                "fp": 0,
                "fn": total_positivos,
                "tp": 0,
                "sensibilidade": 0.0,
                "especificidade": 1.0,
                "precisao": 0.0,
                "f1": 0.0,
                "acuracia": total_negativos / len(real),
                "acuracia_balanceada": 0.5,
                "custo_relativo": float(total_positivos * CUSTO_FALSO_NEGATIVO),
            },
        ]
    )
    tabela = pd.concat([tabela, extras], ignore_index=True)
    tabela = tabela.drop_duplicates(subset=["limiar"]).sort_values("limiar").reset_index(drop=True)

    ranking = metricas_de_predicao(real, (prob >= 0.5).astype(int), prob)
    for chave in ("roc_auc", "pr_auc", "brier", "log_loss"):
        tabela[chave] = ranking[chave]
    return tabela


def limiar_para_f1(y_real: Sequence[int], probabilidade: Sequence[float]) -> dict[str, float]:
    """Limiar que maximiza F1; no empate, prefere o corte mais alto."""
    real = np.asarray(y_real, dtype=int)
    prob = np.asarray(probabilidade, dtype=float)
    precisao, revocacao, limiares = precision_recall_curve(real, prob)
    total = len(limiares)
    precisao = precisao[:total]
    revocacao = revocacao[:total]
    denominador = precisao + revocacao
    f1 = np.divide(
        2 * precisao * revocacao,
        denominador,
        out=np.zeros_like(denominador),
        where=denominador > 0,
    )
    if len(limiares) == 0:
        return metricas(real, prob, 0.5)
    ordem = np.lexsort((limiares, f1))
    escolhido = float(limiares[ordem[-1]])
    return metricas(real, prob, escolhido)


def limiar_para_sensibilidade(
    y_real: Sequence[int],
    probabilidade: Sequence[float],
    alvo: float = 0.90,
) -> dict[str, float]:
    """Maior limiar que ainda garante a sensibilidade mínima."""
    if not 0 < alvo <= 1:
        raise ValueError("O alvo de sensibilidade precisa estar entre 0 e 1.")

    real = np.asarray(y_real, dtype=int)
    prob = np.asarray(probabilidade, dtype=float)
    fpr, tpr, limiares = roc_curve(real, prob)
    elegiveis = np.flatnonzero(tpr >= alvo)
    if len(elegiveis) == 0:
        return metricas(real, prob, 0.0)

    melhor = max(elegiveis, key=lambda indice: (1 - fpr[indice], limiares[indice]))
    return metricas(real, prob, float(limiares[melhor]))


def melhor_limiar_por_custo(
    y_real: Sequence[int],
    probabilidade: Sequence[float],
    custo_falso_negativo: float = CUSTO_FALSO_NEGATIVO,
    custo_falso_positivo: float = CUSTO_FALSO_POSITIVO,
) -> dict[str, float]:
    """Limiar que minimiza o custo relativo informado."""
    if custo_falso_negativo < 0 or custo_falso_positivo < 0:
        raise ValueError("Os custos não podem ser negativos.")

    tabela = tabela_limiares(y_real, probabilidade)
    tabela = tabela.assign(
        custo=custo_falso_negativo * tabela["fn"] + custo_falso_positivo * tabela["fp"]
    )
    melhor = tabela.sort_values(["custo", "limiar"], ascending=[True, False]).iloc[0]
    return metricas(y_real, probabilidade, float(melhor["limiar"]))
