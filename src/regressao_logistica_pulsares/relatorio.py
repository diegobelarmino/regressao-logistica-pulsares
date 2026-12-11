"""Relatório em Markdown do classificador de pulsares."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.calibration import calibration_curve

from .avaliacao import (
    limiar_para_f1,
    limiar_para_sensibilidade,
    melhor_limiar_por_custo,
    metricas,
    tabela_limiares,
)
from .dados import ALVO, FEATURES, carregar, resumo_duplicatas, taxa_de_pulsares
from .estatistica import bootstrap_diferenca, bootstrap_intervalos
from .features import nomes_legiveis
from .graficos import gerar_todas
from .modelo import (
    ablacao,
    coeficientes,
    comparar_C,
    comparar_conjuntos,
    comparar_modelos,
    criar_modelo_padronizado,
    erros_por_resultado,
    probabilidades_oof,
    validacao_aninhada,
    validacao_repetida,
)
from .perfil import balanceamento, correlacoes, descritivas_por_classe

CAMINHO_PADRAO = "data/raw/pulsar.csv"


def _num(valor: float) -> str:
    return f"{valor:,.0f}".replace(",", ".")


def _fixo(valor: float, casas: int = 3) -> str:
    return f"{valor:.{casas}f}".replace(".", ",")


def _pct(valor: float) -> str:
    return f"{valor * 100:.2f}%".replace(".", ",")


def _ic(intervalos: pd.DataFrame, metrica: str) -> str:
    linha = intervalos.loc[metrica]
    return f"{_fixo(float(linha['inferior']))}; {_fixo(float(linha['superior']))}"


def _tabela(cabecalho: list[str], linhas: list[list[str]]) -> str:
    saida = [
        "| " + " | ".join(cabecalho) + " |",
        "| " + " | ".join(["---"] * len(cabecalho)) + " |",
    ]
    saida += ["| " + " | ".join(str(celula) for celula in linha) + " |" for linha in linhas]
    return "\n".join(saida)


def gerar_relatorio(
    destino: str | Path,
    pasta_figuras: str | Path | None = None,
    dados: str | Path = CAMINHO_PADRAO,
    n_boot: int = 1_000,
) -> Path:
    """Gera o relatório completo e, opcionalmente, as dez figuras."""
    destino = Path(destino)
    base = carregar(dados)
    y = base[ALVO].to_numpy()
    probabilidade = probabilidades_oof(base)
    probabilidade_padronizada = probabilidades_oof(base, modelo=criar_modelo_padronizado())

    padrao = metricas(y, probabilidade, 0.5)
    escolhido = limiar_para_f1(y, probabilidade)
    limiar = float(escolhido["limiar"])
    sensibilidade_90 = limiar_para_sensibilidade(y, probabilidade, 0.90)
    sensibilidade_95 = limiar_para_sensibilidade(y, probabilidade, 0.95)
    custo_minimo = melhor_limiar_por_custo(y, probabilidade)
    completa = tabela_limiares(y, probabilidade)

    intervalos = bootstrap_intervalos(base, probabilidade, limiar, n_boot=n_boot)
    delta_auc = bootstrap_diferenca(
        base, probabilidade, probabilidade_padronizada, metrica="roc_auc", n_boot=n_boot
    )
    delta_ap = bootstrap_diferenca(
        base, probabilidade, probabilidade_padronizada, metrica="pr_auc", n_boot=n_boot
    )
    estabilidade = validacao_repetida(base, limiar=limiar, repeticoes=5)
    aninhada = validacao_aninhada(base)
    metricas_aninhadas = aninhada["metricas"]
    limiares_aninhados = aninhada["limiares"]

    modelos = comparar_modelos(base)
    ajuste_C = comparar_C(base)
    ablacao_base = ablacao(base)
    conjuntos = comparar_conjuntos(base)
    tabela_coeficientes = coeficientes(base)
    erros = erros_por_resultado(base, probabilidade, limiar)

    duplicatas = resumo_duplicatas(base)
    equilibrio = balanceamento(base)
    descritivas = descritivas_por_classe(base)
    correlacoes_base = correlacoes(base)
    fracao_calibrada, media_calibrada = calibration_curve(
        y, probabilidade, n_bins=8, strategy="quantile"
    )

    figuras: dict[str, Path] = {}
    if pasta_figuras is not None:
        figuras = gerar_todas(
            base=base,
            y_real=y,
            probabilidade=probabilidade,
            tabela=completa,
            limiar_escolhido=limiar,
            coeficientes_tabela=tabela_coeficientes,
            ablacao_tabela=ablacao_base,
            pasta=Path(pasta_figuras),
        )

    partes: list[str] = []
    adicionar = partes.append

    adicionar("# Classificação de pulsares com regressão logística\n")
    adicionar(
        "Desafio da Rocketseat: identificar pulsares reais a partir de oito medidas "
        "estatísticas de sinais de radiotelescópio. O projeto vai além do ajuste: "
        "validação estratificada, intervalo de confiança, limiar explícito, calibração "
        "e comparação com a resolução de referência.\n"
    )

    adicionar("## Resumo\n")
    adicionar(
        _tabela(
            ["Item", "Resultado"],
            [
                ["Observações", f"{_num(len(base))} ({_num(int(base[ALVO].sum()))} pulsares)"],
                ["Prevalência", _pct(taxa_de_pulsares(base))],
                ["Features", f"{len(FEATURES)} atributos estatísticos"],
                ["Modelo", "Yeo-Johnson + regressão logística (C = 1)"],
                ["Validação", "5 folds estratificados, probabilidades out-of-fold"],
                ["ROC-AUC", f"{_fixo(padrao['roc_auc'])} [{_ic(intervalos, 'roc_auc')}]"],
                ["PR-AUC", _fixo(padrao["pr_auc"])],
                ["Brier", _fixo(padrao["brier"])],
                ["Limiar de máximo F1", _fixo(limiar, 3)],
                [
                    "Sensibilidade / especificidade",
                    f"{_fixo(escolhido['sensibilidade'])} / {_fixo(escolhido['especificidade'])}",
                ],
                ["Precisão / F1", f"{_fixo(escolhido['precisao'])} / {_fixo(escolhido['f1'])}"],
                ["Acurácia", _pct(escolhido["acuracia"])],
                ["Acurácia de nunca acusar", _pct(1 - taxa_de_pulsares(base))],
            ],
        )
    )
    adicionar("")
    adicionar(
        "> **Achado principal:** o sinal é forte. A regressão logística atinge ROC-AUC "
        f"{_fixo(padrao['roc_auc'])} e PR-AUC {_fixo(padrao['pr_auc'])} com apenas oito "
        "variáveis, e fica próxima do gradiente boosting. Mas a classe positiva é 9,16% "
        "da base: prever sempre 'não-pulsar' já acerta 90,84%. Acurácia não é a métrica "
        "que decide — sensibilidade, precisão e o limiar escolhido são.\n"
    )

    adicionar("## 1. Origem dos dados\n")
    adicionar(
        "O CSV é o dataset oficial do desafio, extraído do zip da plataforma e também "
        "presente no repositório `rocketseat-education/Desenvolvimento-de-IA` em "
        "`ia-para-produtos-desafio-regressao-logistica/datasets/pulsar.csv` (hash "
        "idêntico). São 17.898 observações, oito atributos e o alvo `target_class`, sem "
        "valores nulos.\n"
    )
    adicionar(
        _tabela(
            ["Coluna original", "Nome interno"],
            [
                ["Mean of the integrated profile", "`mean_profile`"],
                ["Standard deviation of the integrated profile", "`std_profile`"],
                ["Excess kurtosis of the integrated profile", "`kurtosis_profile`"],
                ["Skewness of the integrated profile", "`skewness_profile`"],
                ["Mean of the DM-SNR curve", "`mean_dm`"],
                ["Standard deviation of the DM-SNR curve", "`std_dm`"],
                ["Excess kurtosis of the DM-SNR curve", "`kurtosis_dm`"],
                ["Skewness of the DM-SNR curve", "`skewness_dm`"],
                ["target_class", "`target_class` (1 = pulsar, 0 = não-pulsar)"],
            ],
        )
    )
    adicionar(
        f"\nA auditoria de duplicatas encontrou {_num(duplicatas['duplicadas_completas'])} "
        f"linhas idênticas e {_num(duplicatas['duplicadas_features'])} pares de features "
        "repetidos. As linhas são independentes, então a validação estratificada simples "
        "é adequada — não há grupos a preservar.\n"
    )

    adicionar("## 2. Análise exploratória\n")
    adicionar(
        _tabela(
            ["Classe", "Observações", "Proporção"],
            [
                [
                    "Pulsar" if int(linha["classe"]) == 1 else "Não-pulsar",
                    _num(float(linha["observacoes"])),
                    _pct(float(linha["proporcao"])),
                ]
                for _, linha in equilibrio.iterrows()
            ],
        )
    )
    adicionar(
        "\nO desbalanceamento é o primeiro fato do projeto. A acurácia de uma regra que "
        "nunca acusa é 90,84%; qualquer modelo precisa ser julgado por sensibilidade e "
        "precisão, e por PR-AUC, que é mais informativa que ROC-AUC quando a classe "
        "positiva é rara.\n"
    )
    adicionar(
        _tabela(
            [
                "Variável",
                "Média sem",
                "Média com",
                "Desvio sem",
                "Desvio com",
                "Diferença",
                "d de Cohen",
            ],
            [
                [
                    _legivel(indice),
                    _fixo(float(linha["media_sem"]), 3),
                    _fixo(float(linha["media_com"]), 3),
                    _fixo(float(linha["desvio_sem"]), 3),
                    _fixo(float(linha["desvio_com"]), 3),
                    f"{linha['diferenca_relativa']:+.1%}".replace(".", ","),
                    _fixo(float(linha["cohen_d"]), 2),
                ]
                for indice, linha in descritivas.iterrows()
            ],
        )
    )
    adicionar(
        "\nAs distribuições têm caudas longas: a assimetria do perfil chega a valores "
        "altos e a média da curva DM-SNR é muito assimétrica. Isso motiva a transformação "
        "Yeo-Johnson antes da regressão, em vez de usar as variáveis cruas. Com 17.898 "
        "linhas, qualquer teste de hipótese rejeita a igualdade; por isso a tabela traz o "
        "**d de Cohen**, que mede a magnitude da diferença, não só a significância.\n"
    )
    adicionar(
        _tabela(
            ["Variável", "Correlação com o alvo"],
            [[_legivel(indice), _fixo(float(valor))] for indice, valor in correlacoes_base.items()],
        )
    )

    adicionar("\n## 3. Metodologia\n")
    adicionar(
        "- **Modelo:** regressão logística binária, com `PowerTransformer` "
        "(Yeo-Johnson) nas oito variáveis e `C = 1`.\n"
        "- **Validação:** 5 folds estratificados; todas as métricas são out-of-fold. O "
        "modelo final é treinado em 100% da base.\n"
        "- **Métrica de ranking:** PR-AUC, porque a classe positiva é rara; ROC-AUC é "
        "reportada para comparabilidade.\n"
        "- **Limiar:** máximo F1, escolhido explicitamente. Também são reportados os "
        "limiares de sensibilidade 90%/95% e o de custo relativo 10:1.\n"
        "- **Incerteza:** bootstrap de 1.000 reamostragens e validação repetida em cinco "
        "partições; o limiar também é validado de forma aninhada.\n"
    )

    adicionar("## 4. Comparação de modelos e transformações\n")
    adicionar(
        "A tabela compara a regressão logística principal com a versão padronizada "
        "(mais próxima da referência), um gradiente boosting e duas políticas triviais, "
        "todas no limiar 0,50.\n"
    )
    adicionar(
        _tabela(
            [
                "Modelo",
                "Acurácia",
                "Sensibilidade",
                "Especificidade",
                "Precisão",
                "F1",
                "ROC-AUC",
                "PR-AUC",
            ],
            [
                [
                    str(indice),
                    _fixo(float(linha["acuracia"])),
                    _fixo(float(linha["sensibilidade"])),
                    _fixo(float(linha["especificidade"])),
                    _fixo(float(linha["precisao"])),
                    _fixo(float(linha["f1"])),
                    _fixo(float(linha["roc_auc"])),
                    _fixo(float(linha["pr_auc"])),
                ]
                for indice, linha in modelos.iterrows()
            ],
        )
    )
    adicionar(
        "\nA transformação Yeo-Johnson melhora ROC-AUC e PR-AUC em relação à "
        "padronização simples. O gradiente boosting fica no mesmo patamar: com oito "
        "variáveis e 17.898 linhas, a regressão logística captura quase tudo o que há "
        "para capturar. As políticas triviais mostram o custo de olhar uma métrica só: "
        "'sempre negativo' tem especificidade 100% e sensibilidade zero; 'sempre "
        "positivo' tem o contrário.\n"
    )
    adicionar(
        f"\nO bootstrap pareado contra a versão padronizada reforça a escolha: "
        f"Δ ROC-AUC de {_fixo(delta_auc['diferenca'])} "
        f"[{_fixo(delta_auc['inferior'])}; {_fixo(delta_auc['superior'])}] e "
        f"Δ PR-AUC de {_fixo(delta_ap['diferenca'])} "
        f"[{_fixo(delta_ap['inferior'])}; {_fixo(delta_ap['superior'])}]. O ganho é "
        "pequeno, mas aponta na mesma direção em duas métricas independentes do limiar.\n"
    )
    adicionar(
        "A tabela de regularização mostra que o resultado não depende de um `C` "
        "ajustado no detalhe. `C = 1` é uma escolha defensável e reproduzível.\n"
    )
    adicionar(
        _tabela(
            ["C", "ROC-AUC", "PR-AUC", "Brier"],
            [
                [
                    _fixo(float(indice), 3),
                    _fixo(float(linha["roc_auc"])),
                    _fixo(float(linha["pr_auc"])),
                    _fixo(float(linha["brier"])),
                ]
                for indice, linha in ajuste_C.iterrows()
            ],
        )
    )

    adicionar("\n### Ablação\n")
    adicionar(
        "Remover uma variável por vez mostra quanto cada atributo sustenta o modelo. "
        "A curtose do perfil integrado é a variável que mais pesa; várias outras são "
        "redundantes entre si.\n"
    )
    adicionar(
        _tabela(
            ["Variável removida", "ROC-AUC", "Δ ROC-AUC", "PR-AUC", "Δ PR-AUC"],
            [
                [
                    _legivel(indice),
                    _fixo(float(linha["roc_auc"])),
                    f"{linha['delta_auc']:+.3f}".replace(".", ","),
                    _fixo(float(linha["pr_auc"])),
                    f"{linha['delta_ap']:+.3f}".replace(".", ","),
                ]
                for indice, linha in ablacao_base.iterrows()
            ],
        )
    )

    adicionar("\n### Modelo parcimonioso\n")
    adicionar(
        "A pergunta prática é quantas variáveis valem o custo de medir. A tabela mostra "
        "que quatro features reproduzem o modelo completo; uma única variável já chega "
        "perto. O modelo entregue mantém as oito para respeitar o enunciado e evitar "
        "seleção post-hoc, mas a alternativa parcimoniosa é registrada.\n"
    )
    adicionar(
        _tabela(
            ["Conjunto", "Features", "ROC-AUC", "Δ ROC-AUC", "PR-AUC", "Δ PR-AUC", "Brier"],
            [
                [
                    str(indice),
                    _num(float(linha["n_features"])),
                    _fixo(float(linha["roc_auc"])),
                    f"{linha['delta_auc']:+.4f}".replace(".", ","),
                    _fixo(float(linha["pr_auc"])),
                    f"{linha['delta_ap']:+.4f}".replace(".", ","),
                    _fixo(float(linha["brier"])),
                ]
                for indice, linha in conjuntos.iterrows()
            ],
        )
    )

    adicionar("\n## 5. Avaliação\n")
    adicionar(
        _tabela(
            ["Limiar", "Sensibilidade", "Especificidade", "Precisão", "F1", "Acurácia", "ROC-AUC"],
            [
                [
                    "0,50",
                    _fixo(padrao["sensibilidade"]),
                    _fixo(padrao["especificidade"]),
                    _fixo(padrao["precisao"]),
                    _fixo(padrao["f1"]),
                    _fixo(padrao["acuracia"]),
                    _fixo(padrao["roc_auc"]),
                ],
                [
                    f"{_fixo(limiar, 3)} (máximo F1)",
                    _fixo(escolhido["sensibilidade"]),
                    _fixo(escolhido["especificidade"]),
                    _fixo(escolhido["precisao"]),
                    _fixo(escolhido["f1"]),
                    _fixo(escolhido["acuracia"]),
                    _fixo(escolhido["roc_auc"]),
                ],
            ],
        )
    )
    adicionar("\n### Incerteza e estabilidade\n")
    adicionar(
        f"Intervalos de 95% por bootstrap de {_num(n_boot)} reamostragens no limiar "
        f"{_fixo(limiar, 3)}:\n"
    )
    adicionar(
        _tabela(
            ["Métrica", "Valor", "IC 95%"],
            [
                [
                    str(indice),
                    _fixo(float(linha["valor"])),
                    f"[{_fixo(float(linha['inferior']))}; {_fixo(float(linha['superior']))}]",
                ]
                for indice, linha in intervalos.iterrows()
            ],
        )
    )
    metrica_aninhada = metricas_aninhadas
    adicionar(
        f"\nA validação aninhada — limiar escolhido dentro de cada fold de treino, "
        f"medido no fold de teste — dá F1 de "
        f"{_fixo(float(metrica_aninhada['f1']))}, sensibilidade de "
        f"{_pct(float(metrica_aninhada['sensibilidade']))} e especificidade de "
        f"{_pct(float(metrica_aninhada['especificidade']))}. Os limiares por fold variam "
        f"de {_fixo(min(limiares_aninhados), 3)} a {_fixo(max(limiares_aninhados), 3)}: "
        "fixar o valor do OOF sem recalibrar é uma decisão, não uma garantia.\n"
    )
    adicionar(
        _tabela(
            [
                "Partição",
                "Acurácia",
                "Sensibilidade",
                "Especificidade",
                "Precisão",
                "F1",
                "ROC-AUC",
            ],
            [
                [
                    f"seed {int(indice)}",
                    _fixo(float(linha["acuracia"])),
                    _fixo(float(linha["sensibilidade"])),
                    _fixo(float(linha["especificidade"])),
                    _fixo(float(linha["precisao"])),
                    _fixo(float(linha["f1"])),
                    _fixo(float(linha["roc_auc"])),
                ]
                for indice, linha in estabilidade.iterrows()
            ]
            + [
                [
                    "média",
                    _fixo(float(estabilidade["acuracia"].mean())),
                    _fixo(float(estabilidade["sensibilidade"].mean())),
                    _fixo(float(estabilidade["especificidade"].mean())),
                    _fixo(float(estabilidade["precisao"].mean())),
                    _fixo(float(estabilidade["f1"].mean())),
                    _fixo(float(estabilidade["roc_auc"].mean())),
                ]
            ],
        )
    )
    adicionar("\n### Matriz de confusão no limiar escolhido\n")
    adicionar(
        _tabela(
            ["Matriz de confusão", "Previsto não-pulsar", "Previsto pulsar"],
            [
                ["Real não-pulsar", _num(escolhido["tn"]), _num(escolhido["fp"])],
                ["Real pulsar", _num(escolhido["fn"]), _num(escolhido["tp"])],
            ],
        )
    )
    adicionar(
        f"\nDos {_num(escolhido['tp'] + escolhido['fn'])} pulsares, "
        f"{_num(escolhido['tp'])} foram encontrados ({_pct(escolhido['sensibilidade'])}) "
        f"e {_num(escolhido['fn'])} passaram. Dos não-pulsares, "
        f"{_num(escolhido['fp'])} foram sinalizados. O F1 de "
        f"{_fixo(escolhido['f1'])} é o equilíbrio entre esses dois erros.\n"
    )

    adicionar("## 6. Limiar e custo\n")
    adicionar(
        "Os custos abaixo são **relativos**, não valores astronômicos reais: 10 unidades "
        "por pulsar perdido e 1 por alarme falso. A tabela mostra como o ponto de "
        "operação muda quando o objetivo deixa de ser F1 e passa a ser recall ou custo.\n"
    )
    adicionar(
        _tabela(
            [
                "Política",
                "Limiar",
                "Sensibilidade",
                "Especificidade",
                "Precisão",
                "F1",
                "Alertas",
                "Custo",
            ],
            [
                [
                    "Máximo F1",
                    _fixo(limiar, 3),
                    _fixo(escolhido["sensibilidade"]),
                    _fixo(escolhido["especificidade"]),
                    _fixo(escolhido["precisao"]),
                    _fixo(escolhido["f1"]),
                    _pct((escolhido["tp"] + escolhido["fp"]) / len(base)),
                    _num(escolhido["custo_relativo"]),
                ],
                [
                    "Sensibilidade ≥ 90%",
                    _fixo(float(sensibilidade_90["limiar"]), 3),
                    _fixo(sensibilidade_90["sensibilidade"]),
                    _fixo(sensibilidade_90["especificidade"]),
                    _fixo(sensibilidade_90["precisao"]),
                    _fixo(sensibilidade_90["f1"]),
                    _pct((sensibilidade_90["tp"] + sensibilidade_90["fp"]) / len(base)),
                    _num(sensibilidade_90["custo_relativo"]),
                ],
                [
                    "Sensibilidade ≥ 95%",
                    _fixo(float(sensibilidade_95["limiar"]), 3),
                    _fixo(sensibilidade_95["sensibilidade"]),
                    _fixo(sensibilidade_95["especificidade"]),
                    _fixo(sensibilidade_95["precisao"]),
                    _fixo(sensibilidade_95["f1"]),
                    _pct((sensibilidade_95["tp"] + sensibilidade_95["fp"]) / len(base)),
                    _num(sensibilidade_95["custo_relativo"]),
                ],
                [
                    "Custo mínimo 10:1",
                    _fixo(float(custo_minimo["limiar"]), 3),
                    _fixo(custo_minimo["sensibilidade"]),
                    _fixo(custo_minimo["especificidade"]),
                    _fixo(custo_minimo["precisao"]),
                    _fixo(custo_minimo["f1"]),
                    _pct((custo_minimo["tp"] + custo_minimo["fp"]) / len(base)),
                    _num(custo_minimo["custo_relativo"]),
                ],
            ],
        )
    )
    adicionar(
        "\nO máximo F1 corta em ~0,36 e sinaliza uma fração pequena da base. Baixar o "
        "limiar para garantir 95% de sensibilidade multiplica os alarmes falsos; o custo "
        "relativo 10:1 puxa o corte para ainda mais baixo. Não existe limiar 'correto' "
        "sem declarar o objetivo — é isso que a tabela torna explícito.\n"
    )

    adicionar("## 7. Calibração, coeficientes e erros\n")
    adicionar(
        _tabela(
            ["Probabilidade prevista", "Frequência observada"],
            [
                [_fixo(float(media), 4), _fixo(float(fracao), 4)]
                for media, fracao in zip(media_calibrada, fracao_calibrada, strict=True)
            ],
        )
    )
    adicionar(
        f"\nO Brier de {_fixo(padrao['brier'])} e o log-loss de "
        f"{_fixo(padrao['log_loss'])} indicam probabilidades úteis, mas concentradas "
        "perto de zero: o modelo é uma ferramenta de triagem, não um medidor fino de "
        "risco. A curva de calibração mostra o ajuste nas faixas em que há casos.\n"
    )
    adicionar(
        _tabela(
            ["Variável", "Coeficiente", "Odds ratio", "Correlação marginal"],
            [
                [
                    _legivel(indice),
                    _fixo(float(linha["coeficiente"])),
                    _fixo(float(linha["odds_ratio"])),
                    _fixo(float(linha["correlacao_marginal"])),
                ]
                for indice, linha in tabela_coeficientes.iterrows()
            ],
        )
    )
    adicionar(
        "\nA curtose do perfil integrado é a variável de maior coeficiente absoluto, "
        "consistente com a ablação. O sinal de alguns coeficientes difere da correlação "
        "marginal por causa da multicolinearidade: quando duas medidas descrevem o mesmo "
        "sinal, o coeficiente passa a ser um efeito condicional, não a associação bruta. "
        "Por isso o projeto reporta as duas colunas.\n"
    )
    adicionar(
        _tabela(
            ["Resultado", "n", "Probabilidade média", "Faixa"],
            [
                [
                    str(indice),
                    _num(float(linha["n"])),
                    _fixo(float(linha["probabilidade_media"])),
                    f"{_fixo(float(linha['probabilidade_minima']))}–"
                    f"{_fixo(float(linha['probabilidade_maxima']))}",
                ]
                for indice, linha in erros.iterrows()
            ],
        )
    )
    adicionar(
        "\nOs falsos negativos ainda têm probabilidade média bem acima dos verdadeiros "
        "negativos; o erro está na fronteira, não em casos completamente invisíveis. "
        "Os falsos positivos ficam no lado oposto da mesma fronteira.\n"
    )

    adicionar("## 8. Análise final\n")
    adicionar(
        f"**O resultado é bom, e o enunciado não precisa de um resultado negativo para "
        "ser bem respondido.** A regressão logística atinge ROC-AUC "
        f"{_fixo(padrao['roc_auc'])} e PR-AUC {_fixo(padrao['pr_auc'])}; no limiar de "
        f"máximo F1, encontra {_pct(escolhido['sensibilidade'])} dos pulsares com "
        f"{_pct(escolhido['precisao'])} de precisão. Para uma base desbalanceada, é um "
        "resultado forte.\n"
    )
    adicionar(
        "\nA comparação com a resolução de referência é inevitável: ela relata precisão "
        "média de 0,941 em KFold, AUC de 0,964 e escolhe o limiar por máximo F1 — embora "
        "o texto chame o ponto de 'maior precisão'. Também não reporta sensibilidade, "
        "especificidade, intervalo de confiança nem calibração. Os números dela são "
        "plausíveis para o dataset, mas a avaliação é incompleta. Aqui a AUC é "
        f"{_fixo(padrao['roc_auc'])}, a PR-AUC é {_fixo(padrao['pr_auc'])} e o F1 no "
        f"limiar escolhido é {_fixo(escolhido['f1'])}.\n"
    )
    adicionar(
        "\nO gradiente boosting não abre uma vantagem relevante sobre a regressão "
        "logística. Isso não é uma prova de superioridade geral do modelo linear; é uma "
        "consequência do recorte: oito variáveis, 17.898 linhas e um sinal já bem "
        "separado. A regressão logística entrega coeficientes, odds ratios e um "
        "comportamento previsível — vantagens reais quando o objetivo é explicar, não "
        "só prever.\n"
    )
    adicionar(
        "\n**O que limita o resultado:** os dados são simulados da HTRU, a classe positiva "
        "é rara, há multicolinearidade entre os atributos e o limiar é escolhido na mesma "
        "amostra em que é medido (a validação aninhada mostra que o procedimento se "
        "sustenta, mas com variação). Para uso real, seria necessário validar em outro "
        "survey, calibrar o limiar em dados novos e estudar o custo operacional de cada "
        "alarme.\n"
    )

    adicionar("## 9. Limitações\n")
    adicionar(
        "- Dataset simulado da HTRU; não é uma amostra observacional independente.\n"
        "- Classe positiva com 9,16%: acurácia é uma métrica enganosa.\n"
        "- Multicolinearidade entre as oito medidas; coeficientes são efeitos condicionais.\n"
        "- Limiar escolhido no OOF principal; a validação aninhada mede a política, mas\n"
        "  não elimina a necessidade de recalibração em outra amostra.\n"
        "- Os custos 10:1 são relativos, não valores de um observatório real.\n"
        "- Não há validação temporal ou em outro instrumento.\n"
    )

    if figuras:
        adicionar("## 10. Figuras\n")
        legendas = {
            "balanceamento": "Distribuição das classes",
            "distribuicoes": "Distribuições das oito variáveis por classe",
            "correlacoes": "Matriz de correlação",
            "curvas": "Curvas ROC e precisão-revocação",
            "limiar": "Métricas por limiar",
            "matriz": "Matriz de confusão no limiar escolhido",
            "calibracao": "Calibração e distribuição das probabilidades",
            "coeficientes": "Coeficientes da regressão logística",
            "ablacao": "Ablação por variável",
            "probabilidades": "Separação das classes e ponto de corte",
        }
        for chave, caminho in figuras.items():
            adicionar(f"### {legendas.get(chave, chave)}\n")
            adicionar(f"![{legendas.get(chave, chave)}]({Path(caminho).name})\n")

    adicionar("## 11. Como rodar\n")
    adicionar(
        "```bash\n"
        'pip install -e ".[dev,notebook]"\n'
        "pulsar resumo\n"
        "pulsar relatorio\n"
        "pulsar prever --mean-profile 140 --std-profile 55 --kurtosis-profile -0.2 "
        "--skewness-profile -0.7 --mean-dm 3 --std-dm 19 --kurtosis-dm 8 "
        "--skewness-dm 74\n"
        "pulsar treinar\n"
        "pytest\n"
        "```\n"
    )

    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text("\n".join(partes) + "\n", encoding="utf-8")
    return destino


def _legivel(coluna: str) -> str:
    return nomes_legiveis([coluna])[0]
