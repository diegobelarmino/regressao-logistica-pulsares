"""Leitura, normalização e validação do dataset oficial de pulsares.

O CSV do desafio tem 17.898 linhas e nove colunas. Os nomes originais são longos
e com espaços; aqui eles viram um esquema curto e estável, usado pelo modelo,
pelos gráficos e pelo relatório.
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import pandas as pd

COLUNAS = [
    "mean_profile",
    "std_profile",
    "kurtosis_profile",
    "skewness_profile",
    "mean_dm",
    "std_dm",
    "kurtosis_dm",
    "skewness_dm",
    "target_class",
]
FEATURES = COLUNAS[:-1]
ALVO = "target_class"

MAPA_DE_NOMES = {
    "mean of the integrated profile": "mean_profile",
    "standard deviation of the integrated profile": "std_profile",
    "excess kurtosis of the integrated profile": "kurtosis_profile",
    "skewness of the integrated profile": "skewness_profile",
    "mean of the dm snr curve": "mean_dm",
    "standard deviation of the dm snr curve": "std_dm",
    "excess kurtosis of the dm snr curve": "kurtosis_dm",
    "skewness of the dm snr curve": "skewness_dm",
    "target class": "target_class",
    "target_class": "target_class",
}

LIMITES = {
    "mean_profile": (0.0, 1_000.0),
    "std_profile": (0.0, 1_000.0),
    "kurtosis_profile": (-100.0, 100.0),
    "skewness_profile": (-100.0, 1_000.0),
    "mean_dm": (0.0, 10_000.0),
    "std_dm": (0.0, 10_000.0),
    "kurtosis_dm": (-100.0, 1_000.0),
    "skewness_dm": (-100.0, 10_000.0),
}

NOMES_LEGIVEIS = {
    "mean_profile": "média do perfil integrado",
    "std_profile": "desvio do perfil integrado",
    "kurtosis_profile": "curtose do perfil integrado",
    "skewness_profile": "assimetria do perfil integrado",
    "mean_dm": "média da curva DM-SNR",
    "std_dm": "desvio da curva DM-SNR",
    "kurtosis_dm": "curtose da curva DM-SNR",
    "skewness_dm": "assimetria da curva DM-SNR",
    "target_class": "classe alvo",
}


class ErroDeDados(ValueError):
    """A base não tem o formato esperado."""


def _sem_acento(texto: str) -> str:
    decomposto = unicodedata.normalize("NFKD", str(texto))
    return "".join(caractere for caractere in decomposto if not unicodedata.combining(caractere))


def _chave(texto: str) -> str:
    limpo = _sem_acento(texto).strip().lower()
    return re.sub(r"[^a-z0-9]+", " ", limpo).strip()


def _normalizar_colunas(base: pd.DataFrame) -> pd.DataFrame:
    renomear = {}
    for coluna in base.columns:
        chave = _chave(coluna)
        if chave in MAPA_DE_NOMES:
            renomear[coluna] = MAPA_DE_NOMES[chave]
    base = base.rename(columns=renomear)

    faltando = [coluna for coluna in COLUNAS if coluna not in base.columns]
    if faltando:
        raise ErroDeDados(f"Colunas ausentes: {', '.join(faltando)}")
    return base[COLUNAS]


def carregar(caminho: str | Path) -> pd.DataFrame:
    """Lê, normaliza e valida o CSV de pulsares."""
    origem = Path(caminho)
    if not origem.exists():
        raise ErroDeDados(f"Arquivo não encontrado: {origem}")

    base = _normalizar_colunas(pd.read_csv(origem))

    for coluna in COLUNAS:
        convertida = pd.to_numeric(base[coluna], errors="coerce")
        if convertida.isna().any() and not base[coluna].isna().any():
            raise ErroDeDados(f"A coluna {coluna} tem valores não numéricos.")
        base[coluna] = convertida

    validar(base)
    return base.reset_index(drop=True)


def validar(base: pd.DataFrame) -> None:
    """Falha cedo se houver nulo, alvo inválido, valor fora de faixa ou base pequena."""
    faltando = [coluna for coluna in COLUNAS if coluna not in base.columns]
    if faltando:
        raise ErroDeDados(f"Colunas ausentes: {', '.join(faltando)}")
    if base[COLUNAS].isna().any().any():
        raise ErroDeDados("A base tem valores nulos ou não numéricos.")
    if not set(base[ALVO].unique()) <= {0, 1}:
        raise ErroDeDados("A coluna target_class só pode ter 0 ou 1.")

    for coluna, (minimo, maximo) in LIMITES.items():
        if base[coluna].min() < minimo or base[coluna].max() > maximo:
            raise ErroDeDados(f"{coluna} fora da faixa plausível ({minimo} a {maximo}).")

    if len(base) < 1_000:
        raise ErroDeDados("Base pequena demais para treinar e avaliar.")


def taxa_de_pulsares(base: pd.DataFrame) -> float:
    """Proporção de pulsares reais."""
    return float(base[ALVO].mean())


def resumo_duplicatas(base: pd.DataFrame) -> dict[str, int]:
    """Registra se há linhas repetidas; a base oficial não tem nenhuma."""
    return {
        "linhas": int(len(base)),
        "duplicadas_completas": int(base.duplicated().sum()),
        "duplicadas_features": int(base.duplicated(subset=FEATURES).sum()),
        "linhas_unicas": int(base.drop_duplicates(subset=FEATURES).shape[0]),
    }
