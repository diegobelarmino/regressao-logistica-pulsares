# Auditoria da resolução de referência

Referência analisada: notebook `regressao_logistica_pulsar.ipynb`, do commit
[`17b879b`](https://github.com/rocketseat-education/Desenvolvimento-de-IA/commit/17b879b27c94e9641edd60cce74e467ef1a6fb81),
pasta `ia-para-produtos-desafio-regressao-logistica`.

## O que o enunciado pede

| Requisito | Como o projeto entrega |
| --- | --- |
| Ler `pulsar.csv` (17.898 linhas, 8 atributos) | `dados.carregar`, com validação e hash do arquivo |
| Treinar regressão logística | `PowerTransformer` + `LogisticRegression(C=1)` |
| Classificar pulsares e não-pulsares | probabilidades out-of-fold + limiar explícito |
| Avaliar o desempenho | sensibilidade, especificidade, precisão, F1, ROC-AUC, PR-AUC, Brier, log-loss |
| Entregar no GitHub | repositório público com CI, notebook, relatório, CLI e model card |

## O que a referência fez

- EDA com `plotly`, `seaborn` e `pingouin`: pairplots, boxplots por classe,
  teste t para todas as variáveis, heatmap de correlação.
- `StandardScaler` + `LogisticRegression(solver="liblinear")`.
- Split 70/30 estratificado e `KFold(5)` apenas para precisão.
- Curva ROC no teste e AUC.
- Importância por coeficiente absoluto.
- Varredura de limiar de 0,10 a 0,90, escolhendo o maior F1.
- Matriz de confusão no limiar escolhido e conclusão textual.

## Lacunas e erros encontrados

1. **O limiar é escolhido por máximo F1, mas o texto chama o ponto de “maior
   precisão”.** O código usa `idxmax()` em `f1_score`; o gráfico e a conclusão
   dizem “maior precisão”. É um erro factual.
2. **Precisão é a única métrica de validação cruzada.** Não há sensibilidade,
   especificidade, F1, PR-AUC ou intervalo de confiança nos folds.
3. **Um único split 70/30 para a avaliação final.** A variância do resultado não
   é estimada; o threshold é escolhido nas mesmas previsões em que é medido.
4. **Sem calibração.** O modelo é usado para limiar, mas Brier, log-loss e curva
   de calibração não aparecem.
5. **Sem ablação ou análise de redundância.** Pairplots mostram distribuições,
   mas não medem quanto cada variável sustenta o AUC/PR-AUC.
6. **Sem modelo persistido, CLI, testes ou CI.** O artefato é um notebook; não há
   como reproduzir um pipeline ou usar o modelo fora do notebook.
7. **Dependências pesadas e não fixadas.** `plotly`, `seaborn` e `pingouin` para
   uma EDA que pode ser feita com Matplotlib/Pandas; sem lock de versões.
8. **Conclusão superestima o que foi provado.** “Altamente eficaz” é afirmado sem
   sensibilidade, especificidade ou validação externa.

## O que este projeto acrescenta

- Validação estratificada out-of-fold com 5 folds e repetição em 5 partições.
- Bootstrap agrupado por observação para IC 95% das métricas.
- Validação aninhada do limiar: escolhe o corte no treino e mede no teste.
- Limiar de máximo F1, sensibilidade 90/95% e custo relativo 10:1.
- Comparação com padronização, HistGradientBoosting e políticas triviais.
- Ablação, coeficientes, odds ratios e correlação marginal.
- Teste de tamanho de efeito (d de Cohen) na EDA.
- Modelo parcimonioso: quatro variáveis reproduzem as oito.
- Curva de calibração, Brier e log-loss.
- Relatório com 10 figuras, notebook executado, CLI, model card, 90 testes e CI.
- Correção explícita do erro “máximo F1 vs. maior precisão” no README e no
  relatório.

## Reprodução

```bash
pip install -e ".[dev,notebook]"
pulsar resumo
pulsar relatorio
pytest
```

Os números do relatório são gerados por `src/regressao_logistica_pulsares/`;
nenhum valor é digitado à mão.
