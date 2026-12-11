"""Figuras do relatório, geradas com Matplotlib em modo Agg."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from .dados import ALVO, FEATURES, NOMES_LEGIVEIS

AZUL = "#2563eb"
VERMELHO = "#dc2626"
VERDE = "#16a34a"
CINZA = "#64748b"
AMARELO = "#d97706"


def _estilo() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 150,
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
        }
    )


def _salvar(fig: plt.Figure, destino: Path) -> Path:
    destino.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(destino, bbox_inches="tight")
    plt.close(fig)
    return destino


def _legivel(coluna: str) -> str:
    return NOMES_LEGIVEIS.get(coluna, coluna)


def balanceamento(base: pd.DataFrame, destino: Path) -> Path:
    _estilo()
    contagem = base[ALVO].value_counts().sort_index()
    fig, eixo = plt.subplots(figsize=(6.4, 3.8))
    barras = eixo.bar(
        ["Não-pulsar", "Pulsar"],
        contagem.to_numpy(),
        color=[AZUL, VERMELHO],
        width=0.55,
    )
    for barra, valor in zip(barras, contagem.to_numpy(), strict=True):
        eixo.text(
            barra.get_x() + barra.get_width() / 2,
            valor + 150,
            f"{valor:,} ({valor / len(base):.1%})".replace(",", "."),
            ha="center",
            va="bottom",
            fontsize=9,
        )
    eixo.set_ylim(0, contagem.max() * 1.15)
    eixo.set_ylabel("observações")
    eixo.set_title("Distribuição das classes")
    eixo.grid(axis="y", linestyle=":", alpha=0.5)
    return _salvar(fig, destino)


def distribuicoes(base: pd.DataFrame, destino: Path) -> Path:
    _estilo()
    fig, eixos = plt.subplots(4, 2, figsize=(11, 10))
    for eixo, feature in zip(eixos.ravel(), FEATURES, strict=True):
        sem = base.loc[base[ALVO] == 0, feature]
        com = base.loc[base[ALVO] == 1, feature]
        bins = np.linspace(base[feature].min(), base[feature].max(), 40)
        eixo.hist(sem, bins=bins, alpha=0.6, color=AZUL, label="Não-pulsar", density=True)
        eixo.hist(com, bins=bins, alpha=0.6, color=VERMELHO, label="Pulsar", density=True)
        eixo.axvline(sem.mean(), color=AZUL, linestyle="--", linewidth=1)
        eixo.axvline(com.mean(), color=VERMELHO, linestyle="--", linewidth=1)
        eixo.set_title(_legivel(feature))
        eixo.set_ylabel("densidade")
        eixo.grid(axis="y", linestyle=":", alpha=0.4)
    eixos[0, 0].legend(frameon=False, fontsize=8)
    return _salvar(fig, destino)


def correlacoes(base: pd.DataFrame, destino: Path) -> Path:
    _estilo()
    tabela = base[FEATURES + [ALVO]].corr()
    rotulos = [_legivel(coluna) for coluna in tabela.columns]
    fig, eixo = plt.subplots(figsize=(9.2, 7.4))
    imagem = eixo.imshow(tabela, cmap="RdBu_r", vmin=-1, vmax=1)
    fig.colorbar(imagem, ax=eixo, fraction=0.046, pad=0.04)
    eixo.set_xticks(range(len(rotulos)), rotulos, rotation=45, ha="right", fontsize=7)
    eixo.set_yticks(range(len(rotulos)), rotulos, fontsize=7)
    eixo.set_title("Correlação de Pearson")
    for linha in range(len(rotulos)):
        for coluna in range(len(rotulos)):
            eixo.text(
                coluna,
                linha,
                f"{tabela.iloc[linha, coluna]:.2f}".replace(".", ","),
                ha="center",
                va="center",
                fontsize=6,
                color="white" if abs(tabela.iloc[linha, coluna]) > 0.55 else "#0f172a",
            )
    return _salvar(fig, destino)


def curvas(y_real, probabilidade, destino: Path) -> Path:
    _estilo()
    fpr, tpr, _ = roc_curve(y_real, probabilidade)
    precisao, revocacao, _ = precision_recall_curve(y_real, probabilidade)
    auc = roc_auc_score(y_real, probabilidade)
    ap = average_precision_score(y_real, probabilidade)

    fig, eixos = plt.subplots(1, 2, figsize=(11, 4.0))
    eixos[0].plot(fpr, tpr, color=AZUL, linewidth=2, label=f"AUC = {auc:.3f}")
    eixos[0].plot([0, 1], [0, 1], color=CINZA, linestyle="--", linewidth=1)
    eixos[0].set_xlabel("1 - especificidade")
    eixos[0].set_ylabel("sensibilidade")
    eixos[0].set_title("Curva ROC (out-of-fold)")
    eixos[0].legend(frameon=False, loc="lower right")
    eixos[0].grid(linestyle=":", alpha=0.5)

    eixos[1].plot(revocacao, precisao, color=VERMELHO, linewidth=2, label=f"AP = {ap:.3f}")
    eixos[1].axhline(
        float(np.mean(y_real)), color=CINZA, linestyle="--", linewidth=1, label="prevalência"
    )
    eixos[1].set_xlabel("sensibilidade")
    eixos[1].set_ylabel("precisão")
    eixos[1].set_title("Curva precisão-revocação (out-of-fold)")
    eixos[1].legend(frameon=False, loc="lower left")
    eixos[1].grid(linestyle=":", alpha=0.5)
    return _salvar(fig, destino)


def limiar(tabela: pd.DataFrame, escolhido: float, destino: Path) -> Path:
    _estilo()
    fig, eixo = plt.subplots(figsize=(8.0, 4.4))
    eixo.plot(tabela["limiar"], tabela["sensibilidade"], color=VERMELHO, label="sensibilidade")
    eixo.plot(tabela["limiar"], tabela["especificidade"], color=AZUL, label="especificidade")
    eixo.plot(tabela["limiar"], tabela["precisao"], color=VERDE, label="precisão")
    eixo.plot(tabela["limiar"], tabela["f1"], color=AMARELO, label="F1")
    eixo.axvline(0.5, color=CINZA, linestyle=":", linewidth=1.2, label="limiar 0,50")
    eixo.axvline(
        escolhido,
        color="#0f172a",
        linestyle="--",
        linewidth=1.4,
        label=f"escolhido {escolhido:.2f}",
    )
    eixo.set_xlim(0, 1)
    eixo.set_ylim(0, 1.02)
    eixo.set_xlabel("limiar de decisão")
    eixo.set_ylabel("valor da métrica")
    eixo.set_title("Métricas por limiar")
    eixo.legend(frameon=False, fontsize=8, loc="lower left")
    eixo.grid(linestyle=":", alpha=0.5)
    return _salvar(fig, destino)


def matriz_confusao(y_real, probabilidade, limiar_escolhido: float, destino: Path) -> Path:
    _estilo()
    cm = confusion_matrix(y_real, (np.asarray(probabilidade) >= limiar_escolhido).astype(int))
    fig, eixo = plt.subplots(figsize=(5.6, 4.6))
    imagem = eixo.imshow(cm, cmap="Blues")
    fig.colorbar(imagem, ax=eixo, fraction=0.046, pad=0.04)
    nomes = ["não-pulsar", "pulsar"]
    eixo.set_xticks([0, 1], nomes)
    eixo.set_yticks([0, 1], nomes)
    eixo.set_xlabel("previsto")
    eixo.set_ylabel("real")
    eixo.set_title(f"Matriz de confusão no limiar {limiar_escolhido:.2f}")
    limite = cm.max() * 0.55
    for i in range(2):
        for j in range(2):
            eixo.text(
                j,
                i,
                f"{cm[i, j]:,}".replace(",", "."),
                ha="center",
                va="center",
                fontsize=13,
                fontweight="bold",
                color="white" if cm[i, j] > limite else "#0f172a",
            )
    return _salvar(fig, destino)


def calibracao(y_real, probabilidade, destino: Path) -> Path:
    _estilo()
    fracao, media = calibration_curve(y_real, probabilidade, n_bins=8, strategy="quantile")
    fig, eixos = plt.subplots(1, 2, figsize=(11, 4.0))

    eixos[0].plot([0, 1], [0, 1], color=CINZA, linestyle="--", linewidth=1, label="ideal")
    eixos[0].plot(media, fracao, marker="o", color=AZUL, linewidth=2, label="logística")
    eixos[0].set_xlabel("probabilidade prevista")
    eixos[0].set_ylabel("frequência observada")
    eixos[0].set_title("Calibração (out-of-fold)")
    eixos[0].legend(frameon=False, loc="upper left")
    eixos[0].grid(linestyle=":", alpha=0.5)

    eixos[1].hist(
        np.asarray(probabilidade)[np.asarray(y_real) == 0],
        bins=40,
        alpha=0.6,
        color=AZUL,
        label="não-pulsar",
    )
    eixos[1].hist(
        np.asarray(probabilidade)[np.asarray(y_real) == 1],
        bins=40,
        alpha=0.6,
        color=VERMELHO,
        label="pulsar",
    )
    eixos[1].set_yscale("log")
    eixos[1].set_xlabel("probabilidade prevista")
    eixos[1].set_ylabel("observações (escala log)")
    eixos[1].set_title("Distribuição das probabilidades")
    eixos[1].legend(frameon=False, fontsize=8)
    return _salvar(fig, destino)


def coeficientes(tabela: pd.DataFrame, destino: Path) -> Path:
    _estilo()
    dados = tabela.sort_values("coeficiente")
    rotulos = [_legivel(indice) for indice in dados.index]
    cores = [VERDE if valor >= 0 else VERMELHO for valor in dados["coeficiente"]]
    fig, eixo = plt.subplots(figsize=(8.2, 4.6))
    eixo.barh(rotulos, dados["coeficiente"], color=cores, alpha=0.8)
    eixo.axvline(0, color="#0f172a", linewidth=1)
    eixo.set_xlabel("coeficiente no logito (variável transformada)")
    eixo.set_title("Coeficientes da regressão logística")
    eixo.grid(axis="x", linestyle=":", alpha=0.5)
    return _salvar(fig, destino)


def ablacao(tabela: pd.DataFrame, destino: Path) -> Path:
    _estilo()
    dados = tabela.sort_values("delta_ap")
    rotulos = [_legivel(indice) for indice in dados.index]
    cores = [VERMELHO if valor < 0 else VERDE for valor in dados["delta_ap"]]
    fig, eixo = plt.subplots(figsize=(8.2, 4.6))
    eixo.barh(rotulos, dados["delta_ap"], color=cores, alpha=0.8)
    eixo.axvline(0, color="#0f172a", linewidth=1)
    eixo.set_xlabel("Δ PR-AUC ao remover a variável")
    eixo.set_title("Ablação: quanto cada variável sustenta o modelo")
    eixo.grid(axis="x", linestyle=":", alpha=0.5)
    return _salvar(fig, destino)


def probabilidades(y_real, probabilidade, limiar_escolhido: float, destino: Path) -> Path:
    _estilo()
    y = np.asarray(y_real)
    prob = np.asarray(probabilidade)
    fig, eixo = plt.subplots(figsize=(7.8, 4.2))
    bins = np.linspace(0, 1, 50)
    eixo.hist(prob[y == 0], bins=bins, alpha=0.6, color=AZUL, label="não-pulsar")
    eixo.hist(prob[y == 1], bins=bins, alpha=0.6, color=VERMELHO, label="pulsar")
    eixo.axvline(
        limiar_escolhido,
        color="#0f172a",
        linestyle="--",
        linewidth=1.4,
        label=f"limiar {limiar_escolhido:.2f}",
    )
    eixo.set_yscale("log")
    eixo.set_xlabel("probabilidade prevista")
    eixo.set_ylabel("observações (escala log)")
    eixo.set_title("Separação das classes e ponto de corte")
    eixo.legend(frameon=False, fontsize=8)
    return _salvar(fig, destino)


def gerar_todas(
    base: pd.DataFrame,
    y_real,
    probabilidade,
    tabela: pd.DataFrame,
    limiar_escolhido: float,
    coeficientes_tabela: pd.DataFrame,
    ablacao_tabela: pd.DataFrame,
    pasta: Path,
) -> dict[str, Path]:
    """Gera as dez figuras e devolve os caminhos por chave."""
    import matplotlib

    matplotlib.use("Agg", force=True)
    return {
        "balanceamento": balanceamento(base, pasta / "balanceamento.png"),
        "distribuicoes": distribuicoes(base, pasta / "distribuicoes.png"),
        "correlacoes": correlacoes(base, pasta / "correlacoes.png"),
        "curvas": curvas(y_real, probabilidade, pasta / "curvas.png"),
        "limiar": limiar(tabela, limiar_escolhido, pasta / "limiar.png"),
        "matriz": matriz_confusao(
            y_real, probabilidade, limiar_escolhido, pasta / "matriz_confusao.png"
        ),
        "calibracao": calibracao(y_real, probabilidade, pasta / "calibracao.png"),
        "coeficientes": coeficientes(coeficientes_tabela, pasta / "coeficientes.png"),
        "ablacao": ablacao(ablacao_tabela, pasta / "ablacao.png"),
        "probabilidades": probabilidades(
            y_real, probabilidade, limiar_escolhido, pasta / "probabilidades.png"
        ),
    }
