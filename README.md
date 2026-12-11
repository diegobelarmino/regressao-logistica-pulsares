# Classificação de pulsares com regressão logística

[![CI](https://github.com/diegobelarmino/regressao-logistica-pulsares/actions/workflows/ci.yml/badge.svg)](https://github.com/diegobelarmino/regressao-logistica-pulsares/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9.1-orange.svg)](https://scikit-learn.org/)

Desafio da jornada de Machine Learning da
[Rocketseat](https://app.rocketseat.com.br/projetos/desafio-regressao-logistica):
identificar **pulsares reais** a partir de oito medidas estatísticas de sinais
de radiotelescópio.

O projeto não para no `predict`: validação estratificada, sensibilidade,
especificidade, PR-AUC, calibração, intervalo de confiança, limiar escolhido e
validado de forma aninhada, coeficientes interpretáveis e comparação honesta
com a resolução de referência.

## Resultado

| Métrica | Valor |
| --- | --- |
| Observações | 17.898 (1.639 pulsares) |
| Prevalência | 9,16% |
| Modelo | Yeo-Johnson + regressão logística (C = 1) |
| Validação | 5 folds estratificados, out-of-fold |
| ROC-AUC | **0,979** [0,975; 0,983] |
| PR-AUC | 0,930 |
| Brier | 0,017 |
| Limiar de máximo F1 | 0,363 |
| Sensibilidade / especificidade | **86,4% / 99,2%** |
| Precisão / F1 | 91,2% / 0,887 |
| Acurácia | 97,99% |
| Acurácia de “nunca acusar” | 90,84% |
| F1 na validação aninhada | 0,884 |

## O achado que muda a leitura

A classe positiva é **9,16%** da base. Prever sempre “não-pulsar” já acerta
**90,84%** — a acurácia de 98% do modelo parece melhor do que é. O que importa:

- **86,4% dos pulsares** são encontrados no limiar de máximo F1;
- **99,2% dos não-pulsares** são descartados corretamente;
- **91,2% dos alertas** são pulsares reais;
- o F1 de **0,887** equilibra os dois erros.

O limiar não é 0,5 por natureza. Baixar para garantir 95% de sensibilidade eleva
o alerta para ~20% da base; o máximo F1 alerta ~8,7%.

## Comparação de modelos

| Modelo | Acurácia | Sensibilidade | Especificidade | Precisão | F1 | ROC-AUC | PR-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Logística + Yeo-Johnson** | 0,979 | 0,835 | 0,994 | 0,931 | 0,880 | **0,979** | **0,930** |
| Logística + padronização | 0,979 | 0,820 | 0,995 | 0,939 | 0,876 | 0,976 | 0,921 |
| HistGradientBoosting | 0,980 | 0,853 | 0,993 | 0,927 | 0,888 | 0,978 | 0,930 |
| Sempre negativo | 0,908 | 0,000 | 1,000 | 0,000 | 0,000 | 0,500 | 0,092 |
| Sempre positivo | 0,092 | 1,000 | 0,000 | 0,092 | 0,168 | 0,500 | 0,092 |

A transformação Yeo-Johnson melhora AUC e PR-AUC em relação à padronização
simples, e o gradiente boosting não abre vantagem relevante. A regressão
logística entrega coeficientes e odds ratios em troca de nada mensurável neste
recorte.

## O que a [resolução de referência](https://github.com/rocketseat-education/Desenvolvimento-de-IA/tree/HEAD/ia-para-produtos-desafio-regressao-logistica) faz e este projeto acrescenta

| Item | Referência | Este projeto |
| --- | --- | --- |
| Modelo | logística + `StandardScaler` | logística + Yeo-Johnson, comparada com padronização e boosting |
| Validação | `KFold` + um split 70/30 | 5 folds estratificados + validação repetida |
| Métricas | precisão, recall, F1, AUC | + especificidade, PR-AUC, Brier, log-loss, intervalo de confiança |
| Limiar | máximo F1, chamado de “maior precisão” | máximo F1, sensibilidade 90/95 e custo relativo |
| Incerteza | nenhuma | bootstrap e validação aninhada do limiar |
| Calibração | não avalia | curva de calibração + Brier |
| Coeficientes | importância absoluta | coeficientes, odds ratios e correlação marginal |
| Ablação | não faz | remove uma variável por vez e mede ΔAUC/ΔPR-AUC |

A referência tem um erro factual: o código escolhe o limiar por **máximo F1**,
mas o texto e o gráfico chamam o ponto de “maior precisão”. Também não reporta
sensibilidade, especificidade, incerteza ou calibração. A auditoria completa está
em [`docs/auditoria-referencia.md`](docs/auditoria-referencia.md).

### Modelo parcimonioso

A ablação mostra redundância: **quatro variáveis** (curtose do perfil, desvio da
curva DM-SNR, média do perfil e curtose da curva DM-SNR) reproduzem o AUC e o
PR-AUC das oito. O modelo entregue mantém as oito para respeitar o enunciado e
evirar seleção post-hoc; a alternativa de quatro variáveis fica registrada no
relatório.

## Como rodar

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev,notebook]"

pulsar resumo
pulsar relatorio
pulsar prever --mean-profile 140 --std-profile 55 --kurtosis-profile -0.2 \
  --skewness-profile -0.7 --mean-dm 3 --std-dm 19 --kurtosis-dm 8 --skewness-dm 74
pulsar treinar
pytest
```

O comando `pulsar prever` usa o limiar de máximo F1 e imprime o aviso de que o
modelo é educacional.

## Notebook

`notebooks/desafio.ipynb` — 20 células, executado de ponta a ponta. A CI executa
o notebook inteiro a cada push.

## Estrutura

```text
src/regressao_logistica_pulsares/
  dados.py        leitura, normalização e validação
  perfil.py       balanceamento, distribuições e correlações
  features.py     matriz X/y e nomes legíveis
  avaliacao.py    métricas, limiares e custo relativo
  estatistica.py  bootstrap e comparação pareada
  modelo.py       logística, validação, ablação e coeficientes
  graficos.py     10 figuras
  relatorio.py    reports/relatorio.md
  persistencia.py modelo.joblib + model_card.json
  cli.py          pulsar resumo | relatorio | prever | treinar
tests/            90 testes
notebooks/        desafio.ipynb executado
reports/          relatório e figuras
data/             dataset oficial versionado
```

## Decisões de método

- **PR-AUC como métrica de ranking** — a classe positiva é rara; ROC-AUC é
  reportada para comparabilidade.
- **Nunca usar acurácia como métrica principal** — 90,84% é o piso de “nunca
  acusar”.
- **Yeo-Johnson** — as oito variáveis têm caudas longas; a transformação melhora
  a linearidade do logito e o Brier.
- **Limiar explícito** — máximo F1, com cenários de sensibilidade 90/95 e custo
  relativo 10:1.
- **Incerteza** — bootstrap, validação repetida e validação aninhada.
- **Versões fixadas** — `scikit-learn==1.9.1`; CI em Python 3.12 e 3.13.

## Limitações

- Dataset simulado da HTRU; não é uma amostra observacional independente.
- Classe positiva com 9,16%: acurácia é enganosa.
- Multicolinearidade entre as medidas; coeficientes são efeitos condicionais.
- O limiar precisa ser recalibrado em outro survey.
- Os custos 10:1 são relativos, não valores de um observatório real.
- Não há validação temporal ou em outro instrumento.

## Licença

MIT
