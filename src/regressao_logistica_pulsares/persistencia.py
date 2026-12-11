"""Persistência do modelo treinado e do model card."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
from sklearn.pipeline import Pipeline

from .dados import FEATURES, resumo_duplicatas


def salvar_modelo(
    modelo: Pipeline,
    limiar: float,
    avaliacao: dict[str, float],
    base,
    pasta: str | Path,
    coeficientes_tabela,
) -> tuple[Path, Path]:
    """Salva o pipeline joblib e um model card legível em JSON."""
    destino = Path(pasta)
    destino.mkdir(parents=True, exist_ok=True)

    caminho_modelo = destino / "modelo.joblib"
    caminho_card = destino / "model_card.json"
    joblib.dump(modelo, caminho_modelo)

    card = {
        "algoritmo": "Regressão logística",
        "preprocessamento": "PowerTransformer (Yeo-Johnson)",
        "C": float(modelo.named_steps["logisticregression"].C),
        "features": list(FEATURES),
        "classes": [int(classe) for classe in modelo.named_steps["logisticregression"].classes_],
        "limiar": float(limiar),
        "metricas_out_of_fold": {
            chave: (int(valor) if chave in {"tn", "fp", "fn", "tp"} else float(valor))
            for chave, valor in avaliacao.items()
            if isinstance(valor, (int, float))
        },
        "coeficientes": {
            variavel: {
                "coeficiente": float(linha["coeficiente"]),
                "odds_ratio": float(linha["odds_ratio"]),
                "correlacao_marginal": float(linha["correlacao_marginal"]),
            }
            for variavel, linha in coeficientes_tabela.iterrows()
        },
        "dataset": resumo_duplicatas(base),
        "validacao": {
            "esquema": "StratifiedKFold",
            "folds": 5,
            "observacao": (
                "Métricas out-of-fold; o limiar foi escolhido por F1 e deve ser "
                "recalibrado em outra amostra."
            ),
        },
        "limitacoes": [
            "Dados simulados da HTRU; não substituem validação observacional.",
            "Classe positiva representa 9,16% da base.",
            "Há multicolinearidade entre os atributos.",
            "O limiar precisa ser recalibrado antes de uso em outro survey.",
        ],
        "aviso": (
            "Modelo educacional de classificação de pulsares. Não é um pipeline "
            "de descoberta astronômica pronto para produção."
        ),
    }
    caminho_card.write_text(json.dumps(card, ensure_ascii=False, indent=2), encoding="utf-8")
    return caminho_modelo, caminho_card


def carregar_modelo(pasta: str | Path) -> tuple[Pipeline, dict]:
    """Carrega modelo e model card, falhando cedo se algo estiver ausente."""
    origem = Path(pasta)
    caminho_modelo = origem / "modelo.joblib"
    caminho_card = origem / "model_card.json"
    if not caminho_modelo.exists() or not caminho_card.exists():
        raise FileNotFoundError(f"Modelo ou model card ausente em {origem}")

    modelo = joblib.load(caminho_modelo)
    if not isinstance(modelo, Pipeline):
        raise TypeError("O arquivo não contém um Pipeline.")
    card = json.loads(caminho_card.read_text(encoding="utf-8"))
    return modelo, card
