"""Regressão logística, validação e comparações.

O modelo principal usa Yeo-Johnson antes da regressão: as variáveis têm caudas
longas e assimetria, e a transformação melhora a linearidade do logito sem
mudar o fato de o classificador continuar sendo uma regressão logística.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import PowerTransformer, StandardScaler

from .avaliacao import limiar_para_f1, metricas, metricas_de_predicao
from .dados import FEATURES
from .features import matriz

SEMENTE = 42
N_FOLDS = 5
C_PADRAO = 1.0


def criar_modelo(C: float = C_PADRAO) -> Pipeline:
    """PowerTransformer + regressão logística."""
    return make_pipeline(
        PowerTransformer(method="yeo-johnson"),
        LogisticRegression(C=C, max_iter=2_000),
    )


def criar_modelo_padronizado(C: float = C_PADRAO) -> Pipeline:
    """Versão de referência: StandardScaler + regressão logística."""
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2_000))


def probabilidades_oof(
    base: pd.DataFrame,
    colunas: list[str] | None = None,
    n_folds: int = N_FOLDS,
    semente: int = SEMENTE,
    modelo: Pipeline | None = None,
) -> np.ndarray:
    """Probabilidade out-of-fold com validação estratificada."""
    X, y = matriz(base, colunas)
    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=semente)
    estimador = criar_modelo() if modelo is None else modelo
    return cross_val_predict(estimador, X, y, cv=cv, method="predict_proba", n_jobs=1)[:, 1]


def comparar_modelos(base: pd.DataFrame) -> pd.DataFrame:
    """Modelo principal contra alternativas e políticas triviais."""
    linhas = []
    modelos = {
        "Regressão logística (Yeo-Johnson)": criar_modelo(),
        "Regressão logística (padronizada)": criar_modelo_padronizado(),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.08, random_state=SEMENTE
        ),
    }
    for nome, modelo in modelos.items():
        probabilidade = probabilidades_oof(base, modelo=modelo)
        avaliacao = metricas(base["target_class"], probabilidade, 0.5)
        linhas.append(
            {
                "modelo": nome,
                "acuracia": avaliacao["acuracia"],
                "sensibilidade": avaliacao["sensibilidade"],
                "especificidade": avaliacao["especificidade"],
                "precisao": avaliacao["precisao"],
                "f1": avaliacao["f1"],
                "roc_auc": avaliacao["roc_auc"],
                "pr_auc": avaliacao["pr_auc"],
                "brier": avaliacao["brier"],
            }
        )

    y = base["target_class"].to_numpy()
    for nome, valor in (("Sempre negativo", 0.0), ("Sempre positivo", 1.0)):
        avaliacao = metricas(y, np.full(len(y), valor), 0.5)
        linhas.append(
            {
                "modelo": nome,
                "acuracia": avaliacao["acuracia"],
                "sensibilidade": avaliacao["sensibilidade"],
                "especificidade": avaliacao["especificidade"],
                "precisao": avaliacao["precisao"],
                "f1": avaliacao["f1"],
                "roc_auc": avaliacao["roc_auc"],
                "pr_auc": avaliacao["pr_auc"],
                "brier": avaliacao["brier"],
            }
        )
    return pd.DataFrame(linhas).set_index("modelo")


def comparar_C(base: pd.DataFrame) -> pd.DataFrame:
    """Sensibilidade do resultado ao parâmetro de regularização."""
    linhas = []
    for C in (0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0):
        probabilidade = probabilidades_oof(base, modelo=criar_modelo(C))
        avaliacao = metricas(base["target_class"], probabilidade, 0.5)
        linhas.append(
            {
                "C": C,
                "roc_auc": avaliacao["roc_auc"],
                "pr_auc": avaliacao["pr_auc"],
                "brier": avaliacao["brier"],
            }
        )
    return pd.DataFrame(linhas).set_index("C")


def ablacao(base: pd.DataFrame) -> pd.DataFrame:
    """Remove uma variável por vez e mede o efeito em ROC-AUC e PR-AUC."""
    completa = probabilidades_oof(base)
    base_auc = metricas(base["target_class"], completa, 0.5)["roc_auc"]
    base_ap = metricas(base["target_class"], completa, 0.5)["pr_auc"]

    linhas = []
    for coluna in FEATURES:
        restantes = [feature for feature in FEATURES if feature != coluna]
        probabilidade = probabilidades_oof(base, restantes)
        avaliacao = metricas(base["target_class"], probabilidade, 0.5)
        linhas.append(
            {
                "removida": coluna,
                "roc_auc": avaliacao["roc_auc"],
                "delta_auc": avaliacao["roc_auc"] - base_auc,
                "pr_auc": avaliacao["pr_auc"],
                "delta_ap": avaliacao["pr_auc"] - base_ap,
            }
        )
    return pd.DataFrame(linhas).set_index("removida")


def comparar_conjuntos(base: pd.DataFrame) -> pd.DataFrame:
    """Compara o modelo completo com versões parcimoniosas."""
    conjuntos = {
        "1: curtose do perfil": ["kurtosis_profile"],
        "2: + desvio da curva DM-SNR": ["kurtosis_profile", "std_dm"],
        "3: + média do perfil": ["kurtosis_profile", "std_dm", "mean_profile"],
        "4: + curtose da curva DM-SNR": [
            "kurtosis_profile",
            "std_dm",
            "mean_profile",
            "kurtosis_dm",
        ],
        "8: todas as variáveis": FEATURES,
    }
    linhas = []
    for rotulo, colunas in conjuntos.items():
        probabilidade = probabilidades_oof(base, colunas)
        avaliacao = metricas(base["target_class"], probabilidade, 0.5)
        linhas.append(
            {
                "conjunto": rotulo,
                "n_features": len(colunas),
                "roc_auc": avaliacao["roc_auc"],
                "pr_auc": avaliacao["pr_auc"],
                "brier": avaliacao["brier"],
            }
        )
    tabela = pd.DataFrame(linhas).set_index("conjunto")
    tabela["delta_auc"] = tabela["roc_auc"] - tabela.loc["8: todas as variáveis", "roc_auc"]
    tabela["delta_ap"] = tabela["pr_auc"] - tabela.loc["8: todas as variáveis", "pr_auc"]
    return tabela


def treinar_final(base: pd.DataFrame, C: float = C_PADRAO) -> Pipeline:
    """Treina o modelo principal em 100% da base."""
    X, y = matriz(base)
    return criar_modelo(C).fit(X, y)


def coeficientes(base: pd.DataFrame, C: float = C_PADRAO) -> pd.DataFrame:
    """Coeficientes, odds ratios e correlação marginal de cada variável.

    O coeficiente é a variação no logito por uma unidade da variável
    transformada. O sinal pode diferir da correlação marginal por causa da
    multicolinearidade entre os atributos.
    """
    modelo = treinar_final(base, C)
    coeficientes = modelo.named_steps["logisticregression"].coef_[0]
    marginais = base[FEATURES + ["target_class"]].corr()["target_class"].drop("target_class")
    linhas = []
    for nome, coeficiente in zip(FEATURES, coeficientes, strict=True):
        linhas.append(
            {
                "variavel": nome,
                "coeficiente": float(coeficiente),
                "odds_ratio": float(np.exp(coeficiente)),
                "correlacao_marginal": float(marginais[nome]),
                "importancia_absoluta": float(abs(coeficiente)),
            }
        )
    return (
        pd.DataFrame(linhas)
        .set_index("variavel")
        .sort_values("importancia_absoluta", ascending=False)
    )


def validacao_repetida(
    base: pd.DataFrame,
    limiar: float,
    repeticoes: int = 5,
    n_folds: int = N_FOLDS,
) -> pd.DataFrame:
    """Repete a validação com partições diferentes, mantendo o limiar fixo."""
    if repeticoes < 2:
        raise ValueError("Use pelo menos duas repetições.")

    y = base["target_class"].to_numpy()
    linhas = []
    for semente in range(repeticoes):
        probabilidade = probabilidades_oof(base, n_folds=n_folds, semente=semente)
        avaliacao = metricas(y, probabilidade, limiar)
        linhas.append(
            {
                "semente": semente,
                "acuracia": avaliacao["acuracia"],
                "sensibilidade": avaliacao["sensibilidade"],
                "especificidade": avaliacao["especificidade"],
                "precisao": avaliacao["precisao"],
                "f1": avaliacao["f1"],
                "roc_auc": avaliacao["roc_auc"],
            }
        )
    return pd.DataFrame(linhas).set_index("semente")


def validacao_aninhada(
    base: pd.DataFrame,
    n_folds: int = N_FOLDS,
    n_folds_internos: int = N_FOLDS,
    semente: int = SEMENTE,
) -> dict[str, object]:
    """Avalia o procedimento completo: escolher o limiar e decidir fora da amostra.

    Cada fold externo escolhe o limiar de máximo F1 com validação interna no
    treino e só então decide o fold de teste. É a estimativa honesta da política,
    não do número escolhido a posteriori.
    """
    X, y = matriz(base)
    externo = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=semente)
    probabilidade = np.full(len(y), np.nan)
    limiar_por_linha = np.full(len(y), np.nan)
    limiares = []

    for treino, teste in externo.split(X, y):
        interno = StratifiedKFold(n_splits=n_folds_internos, shuffle=True, random_state=semente)
        prob_interna = cross_val_predict(
            criar_modelo(),
            X.iloc[treino],
            y[treino],
            cv=interno,
            method="predict_proba",
            n_jobs=1,
        )[:, 1]
        limiar = limiar_para_f1(y[treino], prob_interna)["limiar"]
        modelo = criar_modelo().fit(X.iloc[treino], y[treino])
        probabilidade[teste] = modelo.predict_proba(X.iloc[teste])[:, 1]
        limiar_por_linha[teste] = limiar
        limiares.append(float(limiar))

    previsto = (probabilidade >= limiar_por_linha).astype(int)
    avaliacao = metricas_de_predicao(y, previsto, probabilidade)
    avaliacao["limiar_mediano"] = float(np.median(limiares))
    return {
        "metricas": avaliacao,
        "limiares": limiares,
        "probabilidade": probabilidade,
    }


def erros_por_resultado(
    base: pd.DataFrame,
    probabilidade: Sequence[float],
    limiar: float,
) -> pd.DataFrame:
    """Contagem e probabilidade média de TP, FN, FP e TN."""
    y = base["target_class"].to_numpy()
    prob = np.asarray(probabilidade, dtype=float)
    previsto = (prob >= limiar).astype(int)
    resultado = np.select(
        [
            (y == 1) & (previsto == 1),
            (y == 1) & (previsto == 0),
            (y == 0) & (previsto == 1),
            (y == 0) & (previsto == 0),
        ],
        ["TP", "FN", "FP", "TN"],
        default="?",
    )
    recorte = base.assign(resultado=resultado, probabilidade=prob)
    tabela = recorte.groupby("resultado").agg(
        n=("target_class", "size"),
        probabilidade_media=("probabilidade", "mean"),
        probabilidade_minima=("probabilidade", "min"),
        probabilidade_maxima=("probabilidade", "max"),
    )
    return tabela.reindex(["TP", "FN", "FP", "TN"]).dropna(how="all")
