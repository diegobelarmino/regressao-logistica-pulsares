"""Linha de comando do classificador de pulsares."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from .avaliacao import limiar_para_f1, metricas
from .dados import LIMITES, carregar, resumo_duplicatas, taxa_de_pulsares
from .modelo import coeficientes, probabilidades_oof, treinar_final, validacao_aninhada
from .persistencia import salvar_modelo
from .relatorio import CAMINHO_PADRAO, gerar_relatorio

CAMPOS = (
    "mean_profile",
    "std_profile",
    "kurtosis_profile",
    "skewness_profile",
    "mean_dm",
    "std_dm",
    "kurtosis_dm",
    "skewness_dm",
)


def _carregar(caminho: str) -> pd.DataFrame:
    return carregar(Path(caminho))


def _avaliar(base: pd.DataFrame):
    probabilidade = probabilidades_oof(base)
    y = base["target_class"].to_numpy()
    padrao = metricas(y, probabilidade, 0.5)
    escolhido = limiar_para_f1(y, probabilidade)
    return probabilidade, padrao, escolhido


def _comando_resumo(args: argparse.Namespace) -> int:
    base = _carregar(args.dados)
    _, padrao, escolhido = _avaliar(base)
    aninhada = validacao_aninhada(base)
    metrica_aninhada = aninhada["metricas"]
    duplicatas = resumo_duplicatas(base)

    print(f"observações:         {len(base):,}".replace(",", "."))
    pulsares = int(base["target_class"].sum())
    print(f"pulsares:            {pulsares:,} ({taxa_de_pulsares(base):.2%})".replace(",", "."))
    print(f"linhas duplicadas:   {duplicatas['duplicadas_completas']}")
    print(f"ROC-AUC:             {padrao['roc_auc']:.3f}")
    print(f"PR-AUC:              {padrao['pr_auc']:.3f}")
    print(f"limiar de F1 máximo: {float(escolhido['limiar']):.3f}")
    print(f"sensibilidade:       {escolhido['sensibilidade']:.3f}")
    print(f"especificidade:      {escolhido['especificidade']:.3f}")
    print(f"precisão:            {escolhido['precisao']:.3f}")
    print(f"F1:                  {escolhido['f1']:.3f}")
    print(f"aninhada (F1):       {float(metrica_aninhada['f1']):.3f}")
    return 0


def _comando_relatorio(args: argparse.Namespace) -> int:
    destino = gerar_relatorio(
        args.saida,
        None if args.sem_figuras else args.figuras,
        dados=args.dados,
    )
    print(f"relatório: {destino}")
    if not args.sem_figuras:
        print(f"figuras:   {args.figuras}")
    return 0


def _comando_prever(args: argparse.Namespace) -> int:
    for campo in CAMPOS:
        valor = float(getattr(args, campo))
        minimo, maximo = LIMITES[campo]
        if not minimo <= valor <= maximo:
            raise ValueError(f"{campo} fora da faixa plausível ({minimo} a {maximo}).")

    base = _carregar(args.dados)
    _, _, escolhido = _avaliar(base)
    modelo = treinar_final(base)
    linha = pd.DataFrame([{campo: float(getattr(args, campo)) for campo in CAMPOS}])
    probabilidade = float(modelo.predict_proba(linha)[0, 1])
    decidido = "PULSAR (triagem)" if probabilidade >= float(escolhido["limiar"]) else "não-pulsar"

    print("medição:")
    for campo in CAMPOS:
        print(f"  {campo:18s} {float(getattr(args, campo)):g}")
    print(f"\nprobabilidade de pulsar: {probabilidade:.4f}")
    print(f"limiar de F1 máximo:     {float(escolhido['limiar']):.3f}")
    print(f"decisão:                 {decidido}")
    print("\nModelo educacional: não substitui inspeção astronômica.")
    return 0


def _comando_treinar(args: argparse.Namespace) -> int:
    base = _carregar(args.dados)
    _, padrao, escolhido = _avaliar(base)
    modelo = treinar_final(base)
    tabela_coeficientes = coeficientes(base)
    caminho_modelo, caminho_card = salvar_modelo(
        modelo,
        float(escolhido["limiar"]),
        escolhido,
        base,
        args.saida,
        tabela_coeficientes,
    )
    print(f"modelo salvo em: {caminho_modelo}")
    print(f"model card:      {caminho_card}")
    print(f"ROC-AUC:         {padrao['roc_auc']:.3f}")
    print(f"limiar salvo:    {float(escolhido['limiar']):.3f}")
    return 0


def _construir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pulsar",
        description="Classificação de pulsares com regressão logística.",
    )
    sub = parser.add_subparsers(dest="comando", required=True)

    resumo = sub.add_parser("resumo", help="Números principais no terminal.")
    resumo.add_argument("--dados", default=CAMINHO_PADRAO)
    resumo.set_defaults(func=_comando_resumo)

    relatorio = sub.add_parser("relatorio", help="Gera reports/relatorio.md e as figuras.")
    relatorio.add_argument("--dados", default=CAMINHO_PADRAO)
    relatorio.add_argument("--saida", default="reports/relatorio.md")
    relatorio.add_argument("--figuras", default="reports/figuras")
    relatorio.add_argument("--sem-figuras", action="store_true")
    relatorio.set_defaults(func=_comando_relatorio)

    prever = sub.add_parser("prever", help="Classifica uma medição.")
    for campo in CAMPOS:
        prever.add_argument(f"--{campo.replace('_', '-')}", dest=campo, type=float, required=True)
    prever.add_argument("--dados", default=CAMINHO_PADRAO)
    prever.set_defaults(func=_comando_prever)

    treinar = sub.add_parser("treinar", help="Treina e salva o modelo + model card.")
    treinar.add_argument("--dados", default=CAMINHO_PADRAO)
    treinar.add_argument("--saida", default="models")
    treinar.set_defaults(func=_comando_treinar)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _construir_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as saida:
        return int(saida.code or 0)

    try:
        return int(args.func(args))
    except (ValueError, OSError) as erro:
        print(f"erro: {erro}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
