# Classificação de pulsares com regressão logística

Desafio da Rocketseat: identificar pulsares reais a partir de oito medidas estatísticas de sinais de radiotelescópio. O projeto vai além do ajuste: validação estratificada, intervalo de confiança, limiar explícito, calibração e comparação com a resolução de referência.

## Resumo

| Item | Resultado |
| --- | --- |
| Observações | 17.898 (1.639 pulsares) |
| Prevalência | 9,16% |
| Features | 8 atributos estatísticos |
| Modelo | Yeo-Johnson + regressão logística (C = 1) |
| Validação | 5 folds estratificados, probabilidades out-of-fold |
| ROC-AUC | 0,979 [0,975; 0,983] |
| PR-AUC | 0,930 |
| Brier | 0,017 |
| Limiar de máximo F1 | 0,363 |
| Sensibilidade / especificidade | 0,864 / 0,992 |
| Precisão / F1 | 0,912 / 0,887 |
| Acurácia | 97,99% |
| Acurácia de nunca acusar | 90,84% |

> **Achado principal:** o sinal é forte. A regressão logística atinge ROC-AUC 0,979 e PR-AUC 0,930 com apenas oito variáveis, e fica próxima do gradiente boosting. Mas a classe positiva é 9,16% da base: prever sempre 'não-pulsar' já acerta 90,84%. Acurácia não é a métrica que decide — sensibilidade, precisão e o limiar escolhido são.

## 1. Origem dos dados

O CSV é o dataset oficial do desafio, extraído do zip da plataforma e também presente no repositório `rocketseat-education/Desenvolvimento-de-IA` em `ia-para-produtos-desafio-regressao-logistica/datasets/pulsar.csv` (hash idêntico). São 17.898 observações, oito atributos e o alvo `target_class`, sem valores nulos.

| Coluna original | Nome interno |
| --- | --- |
| Mean of the integrated profile | `mean_profile` |
| Standard deviation of the integrated profile | `std_profile` |
| Excess kurtosis of the integrated profile | `kurtosis_profile` |
| Skewness of the integrated profile | `skewness_profile` |
| Mean of the DM-SNR curve | `mean_dm` |
| Standard deviation of the DM-SNR curve | `std_dm` |
| Excess kurtosis of the DM-SNR curve | `kurtosis_dm` |
| Skewness of the DM-SNR curve | `skewness_dm` |
| target_class | `target_class` (1 = pulsar, 0 = não-pulsar) |

A auditoria de duplicatas encontrou 0 linhas idênticas e 0 pares de features repetidos. As linhas são independentes, então a validação estratificada simples é adequada — não há grupos a preservar.

## 2. Análise exploratória

| Classe | Observações | Proporção |
| --- | --- | --- |
| Não-pulsar | 16.259 | 90,84% |
| Pulsar | 1.639 | 9,16% |

O desbalanceamento é o primeiro fato do projeto. A acurácia de uma regra que nunca acusa é 90,84%; qualquer modelo precisa ser julgado por sensibilidade e precisão, e por PR-AUC, que é mais informativa que ROC-AUC quando a classe positiva é rara.

| Variável | Média sem | Média com | Desvio sem | Desvio com | Diferença | d de Cohen |
| --- | --- | --- | --- | --- | --- | --- |
| média do perfil integrado | 116,563 | 56,691 | 17,476 | 30,008 | -51,4% | -3,16 |
| desvio do perfil integrado | 47,340 | 38,711 | 6,183 | 8,034 | -18,2% | -1,35 |
| curtose do perfil integrado | 0,210 | 3,131 | 0,335 | 1,873 | +1387,7% | 4,49 |
| assimetria do perfil integrado | 0,381 | 15,554 | 1,028 | 13,997 | +3984,0% | 3,49 |
| média da curva DM-SNR | 8,863 | 49,826 | 24,411 | 45,288 | +462,2% | 1,52 |
| desvio da curva DM-SNR | 23,288 | 56,469 | 16,651 | 19,731 | +142,5% | 1,96 |
| curtose da curva DM-SNR | 8,863 | 2,757 | 4,239 | 3,106 | -68,9% | -1,47 |
| assimetria da curva DM-SNR | 113,620 | 17,932 | 106,722 | 50,896 | -84,2% | -0,93 |

As distribuições têm caudas longas: a assimetria do perfil chega a valores altos e a média da curva DM-SNR é muito assimétrica. Isso motiva a transformação Yeo-Johnson antes da regressão, em vez de usar as variáveis cruas. Com 17.898 linhas, qualquer teste de hipótese rejeita a igualdade; por isso a tabela traz o **d de Cohen**, que mede a magnitude da diferença, não só a significância.

| Variável | Correlação com o alvo |
| --- | --- |
| curtose do perfil integrado | 0,792 |
| assimetria do perfil integrado | 0,710 |
| média do perfil integrado | -0,673 |
| desvio da curva DM-SNR | 0,492 |
| média da curva DM-SNR | 0,401 |
| curtose da curva DM-SNR | -0,391 |
| desvio do perfil integrado | -0,364 |
| assimetria da curva DM-SNR | -0,259 |

## 3. Metodologia

- **Modelo:** regressão logística binária, com `PowerTransformer` (Yeo-Johnson) nas oito variáveis e `C = 1`.
- **Validação:** 5 folds estratificados; todas as métricas são out-of-fold. O modelo final é treinado em 100% da base.
- **Métrica de ranking:** PR-AUC, porque a classe positiva é rara; ROC-AUC é reportada para comparabilidade.
- **Limiar:** máximo F1, escolhido explicitamente. Também são reportados os limiares de sensibilidade 90%/95% e o de custo relativo 10:1.
- **Incerteza:** bootstrap de 1.000 reamostragens e validação repetida em cinco partições; o limiar também é validado de forma aninhada.

## 4. Comparação de modelos e transformações

A tabela compara a regressão logística principal com a versão padronizada (mais próxima da referência), um gradiente boosting e duas políticas triviais, todas no limiar 0,50.

| Modelo | Acurácia | Sensibilidade | Especificidade | Precisão | F1 | ROC-AUC | PR-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Regressão logística (Yeo-Johnson) | 0,979 | 0,835 | 0,994 | 0,931 | 0,880 | 0,979 | 0,930 |
| Regressão logística (padronizada) | 0,979 | 0,820 | 0,995 | 0,939 | 0,876 | 0,976 | 0,921 |
| HistGradientBoosting | 0,980 | 0,853 | 0,993 | 0,927 | 0,888 | 0,978 | 0,930 |
| Sempre negativo | 0,908 | 0,000 | 1,000 | 0,000 | 0,000 | 0,500 | 0,092 |
| Sempre positivo | 0,092 | 1,000 | 0,000 | 0,092 | 0,168 | 0,500 | 0,092 |

A transformação Yeo-Johnson melhora ROC-AUC e PR-AUC em relação à padronização simples. O gradiente boosting fica no mesmo patamar: com oito variáveis e 17.898 linhas, a regressão logística captura quase tudo o que há para capturar. As políticas triviais mostram o custo de olhar uma métrica só: 'sempre negativo' tem especificidade 100% e sensibilidade zero; 'sempre positivo' tem o contrário.


O bootstrap pareado contra a versão padronizada reforça a escolha: Δ ROC-AUC de 0,003 [0,002; 0,005] e Δ PR-AUC de 0,009 [0,004; 0,015]. O ganho é pequeno, mas aponta na mesma direção em duas métricas independentes do limiar.

A tabela de regularização mostra que o resultado não depende de um `C` ajustado no detalhe. `C = 1` é uma escolha defensável e reproduzível.

| C | ROC-AUC | PR-AUC | Brier |
| --- | --- | --- | --- |
| 0,003 | 0,971 | 0,908 | 0,022 |
| 0,010 | 0,974 | 0,914 | 0,020 |
| 0,030 | 0,977 | 0,921 | 0,018 |
| 0,100 | 0,978 | 0,927 | 0,017 |
| 0,300 | 0,979 | 0,930 | 0,017 |
| 1,000 | 0,979 | 0,930 | 0,017 |
| 3,000 | 0,979 | 0,931 | 0,017 |
| 10,000 | 0,979 | 0,931 | 0,017 |
| 30,000 | 0,979 | 0,931 | 0,017 |

### Ablação

Remover uma variável por vez mostra quanto cada atributo sustenta o modelo. A curtose do perfil integrado é a variável que mais pesa; várias outras são redundantes entre si.

| Variável removida | ROC-AUC | Δ ROC-AUC | PR-AUC | Δ PR-AUC |
| --- | --- | --- | --- | --- |
| média do perfil integrado | 0,979 | -0,000 | 0,928 | -0,002 |
| desvio do perfil integrado | 0,979 | -0,000 | 0,931 | +0,001 |
| curtose do perfil integrado | 0,973 | -0,006 | 0,894 | -0,037 |
| assimetria do perfil integrado | 0,979 | -0,000 | 0,931 | +0,001 |
| média da curva DM-SNR | 0,979 | +0,000 | 0,930 | -0,000 |
| desvio da curva DM-SNR | 0,977 | -0,002 | 0,927 | -0,004 |
| curtose da curva DM-SNR | 0,979 | +0,000 | 0,930 | -0,000 |
| assimetria da curva DM-SNR | 0,979 | +0,000 | 0,930 | -0,000 |

### Modelo parcimonioso

A pergunta prática é quantas variáveis valem o custo de medir. A tabela mostra que quatro features reproduzem o modelo completo; uma única variável já chega perto. O modelo entregue mantém as oito para respeitar o enunciado e evitar seleção post-hoc, mas a alternativa parcimoniosa é registrada.

| Conjunto | Features | ROC-AUC | Δ ROC-AUC | PR-AUC | Δ PR-AUC | Brier |
| --- | --- | --- | --- | --- | --- | --- |
| 1: curtose do perfil | 1 | 0,972 | -0,0070 | 0,908 | -0,0224 | 0,020 |
| 2: + desvio da curva DM-SNR | 2 | 0,977 | -0,0020 | 0,923 | -0,0070 | 0,018 |
| 3: + média do perfil | 3 | 0,977 | -0,0018 | 0,926 | -0,0042 | 0,017 |
| 4: + curtose da curva DM-SNR | 4 | 0,979 | +0,0001 | 0,930 | -0,0001 | 0,017 |
| 8: todas as variáveis | 8 | 0,979 | +0,0000 | 0,930 | +0,0000 | 0,017 |

## 5. Avaliação

| Limiar | Sensibilidade | Especificidade | Precisão | F1 | Acurácia | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 0,50 | 0,835 | 0,994 | 0,931 | 0,880 | 0,979 | 0,979 |
| 0,363 (máximo F1) | 0,864 | 0,992 | 0,912 | 0,887 | 0,980 | 0,979 |

### Incerteza e estabilidade

Intervalos de 95% por bootstrap de 1.000 reamostragens no limiar 0,363:

| Métrica | Valor | IC 95% |
| --- | --- | --- |
| roc_auc | 0,979 | [0,975; 0,983] |
| pr_auc | 0,930 | [0,920; 0,940] |
| acuracia | 0,980 | [0,978; 0,982] |
| sensibilidade | 0,864 | [0,847; 0,880] |
| especificidade | 0,992 | [0,990; 0,993] |
| precisao | 0,912 | [0,898; 0,926] |
| f1 | 0,887 | [0,876; 0,898] |
| brier | 0,017 | [0,015; 0,018] |

A validação aninhada — limiar escolhido dentro de cada fold de treino, medido no fold de teste — dá F1 de 0,884, sensibilidade de 85,97% e especificidade de 99,14%. Os limiares por fold variam de 0,334 a 0,417: fixar o valor do OOF sem recalibrar é uma decisão, não uma garantia.

| Partição | Acurácia | Sensibilidade | Especificidade | Precisão | F1 | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| seed 0 | 0,979 | 0,860 | 0,991 | 0,909 | 0,884 | 0,979 |
| seed 1 | 0,979 | 0,862 | 0,991 | 0,910 | 0,885 | 0,979 |
| seed 2 | 0,980 | 0,863 | 0,992 | 0,911 | 0,887 | 0,979 |
| seed 3 | 0,979 | 0,860 | 0,992 | 0,911 | 0,885 | 0,979 |
| seed 4 | 0,979 | 0,860 | 0,991 | 0,908 | 0,883 | 0,979 |
| média | 0,979 | 0,861 | 0,991 | 0,910 | 0,885 | 0,979 |

### Matriz de confusão no limiar escolhido

| Matriz de confusão | Previsto não-pulsar | Previsto pulsar |
| --- | --- | --- |
| Real não-pulsar | 16.122 | 137 |
| Real pulsar | 223 | 1.416 |

Dos 1.639 pulsares, 1.416 foram encontrados (86,39%) e 223 passaram. Dos não-pulsares, 137 foram sinalizados. O F1 de 0,887 é o equilíbrio entre esses dois erros.

## 6. Limiar e custo

Os custos abaixo são **relativos**, não valores astronômicos reais: 10 unidades por pulsar perdido e 1 por alarme falso. A tabela mostra como o ponto de operação muda quando o objetivo deixa de ser F1 e passa a ser recall ou custo.

| Política | Limiar | Sensibilidade | Especificidade | Precisão | F1 | Alertas | Custo |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Máximo F1 | 0,363 | 0,864 | 0,992 | 0,912 | 0,887 | 8,68% | 2.367 |
| Sensibilidade ≥ 90% | 0,186 | 0,901 | 0,984 | 0,850 | 0,875 | 9,70% | 1.890 |
| Sensibilidade ≥ 95% | 0,027 | 0,951 | 0,874 | 0,431 | 0,593 | 20,19% | 2.865 |
| Custo mínimo 10:1 | 0,120 | 0,918 | 0,972 | 0,767 | 0,836 | 10,96% | 1.807 |

O máximo F1 corta em ~0,36 e sinaliza uma fração pequena da base. Baixar o limiar para garantir 95% de sensibilidade multiplica os alarmes falsos; o custo relativo 10:1 puxa o corte para ainda mais baixo. Não existe limiar 'correto' sem declarar o objetivo — é isso que a tabela torna explícito.

## 7. Calibração, coeficientes e erros

| Probabilidade prevista | Frequência observada |
| --- | --- |
| 0,0001 | 0,0000 |
| 0,0006 | 0,0027 |
| 0,0015 | 0,0027 |
| 0,0030 | 0,0031 |
| 0,0058 | 0,0080 |
| 0,0124 | 0,0112 |
| 0,0361 | 0,0241 |
| 0,6732 | 0,6805 |

O Brier de 0,017 e o log-loss de 0,070 indicam probabilidades úteis, mas concentradas perto de zero: o modelo é uma ferramenta de triagem, não um medidor fino de risco. A curva de calibração mostra o ajuste nas faixas em que há casos.

| Variável | Coeficiente | Odds ratio | Correlação marginal |
| --- | --- | --- | --- |
| curtose do perfil integrado | 4,123 | 61,742 | 0,792 |
| desvio da curva DM-SNR | 2,676 | 14,531 | 0,492 |
| curtose da curva DM-SNR | 1,685 | 5,393 | -0,391 |
| média do perfil integrado | 0,961 | 2,614 | -0,673 |
| assimetria da curva DM-SNR | 0,929 | 2,533 | -0,259 |
| média da curva DM-SNR | 0,834 | 2,302 | 0,401 |
| assimetria do perfil integrado | 0,332 | 1,393 | 0,710 |
| desvio do perfil integrado | 0,294 | 1,342 | -0,364 |

A curtose do perfil integrado é a variável de maior coeficiente absoluto, consistente com a ablação. O sinal de alguns coeficientes difere da correlação marginal por causa da multicolinearidade: quando duas medidas descrevem o mesmo sinal, o coeficiente passa a ser um efeito condicional, não a associação bruta. Por isso o projeto reporta as duas colunas.

| Resultado | n | Probabilidade média | Faixa |
| --- | --- | --- | --- |
| TP | 1.416 | 0,922 | 0,363–0,999 |
| FN | 223 | 0,109 | 0,000–0,358 |
| FP | 137 | 0,672 | 0,366–0,998 |
| TN | 16.122 | 0,013 | 0,000–0,362 |

Os falsos negativos ainda têm probabilidade média bem acima dos verdadeiros negativos; o erro está na fronteira, não em casos completamente invisíveis. Os falsos positivos ficam no lado oposto da mesma fronteira.

## 8. Análise final

**O resultado é bom, e o enunciado não precisa de um resultado negativo para ser bem respondido.** A regressão logística atinge ROC-AUC 0,979 e PR-AUC 0,930; no limiar de máximo F1, encontra 86,39% dos pulsares com 91,18% de precisão. Para uma base desbalanceada, é um resultado forte.


A comparação com a resolução de referência é inevitável: ela relata precisão média de 0,941 em KFold, AUC de 0,964 e escolhe o limiar por máximo F1 — embora o texto chame o ponto de 'maior precisão'. Também não reporta sensibilidade, especificidade, intervalo de confiança nem calibração. Os números dela são plausíveis para o dataset, mas a avaliação é incompleta. Aqui a AUC é 0,979, a PR-AUC é 0,930 e o F1 no limiar escolhido é 0,887.


O gradiente boosting não abre uma vantagem relevante sobre a regressão logística. Isso não é uma prova de superioridade geral do modelo linear; é uma consequência do recorte: oito variáveis, 17.898 linhas e um sinal já bem separado. A regressão logística entrega coeficientes, odds ratios e um comportamento previsível — vantagens reais quando o objetivo é explicar, não só prever.


**O que limita o resultado:** os dados são simulados da HTRU, a classe positiva é rara, há multicolinearidade entre os atributos e o limiar é escolhido na mesma amostra em que é medido (a validação aninhada mostra que o procedimento se sustenta, mas com variação). Para uso real, seria necessário validar em outro survey, calibrar o limiar em dados novos e estudar o custo operacional de cada alarme.

## 9. Limitações

- Dataset simulado da HTRU; não é uma amostra observacional independente.
- Classe positiva com 9,16%: acurácia é uma métrica enganosa.
- Multicolinearidade entre as oito medidas; coeficientes são efeitos condicionais.
- Limiar escolhido no OOF principal; a validação aninhada mede a política, mas
  não elimina a necessidade de recalibração em outra amostra.
- Os custos 10:1 são relativos, não valores de um observatório real.
- Não há validação temporal ou em outro instrumento.

## 10. Figuras

### Distribuição das classes

![Distribuição das classes](balanceamento.png)

### Distribuições das oito variáveis por classe

![Distribuições das oito variáveis por classe](distribuicoes.png)

### Matriz de correlação

![Matriz de correlação](correlacoes.png)

### Curvas ROC e precisão-revocação

![Curvas ROC e precisão-revocação](curvas.png)

### Métricas por limiar

![Métricas por limiar](limiar.png)

### Matriz de confusão no limiar escolhido

![Matriz de confusão no limiar escolhido](matriz_confusao.png)

### Calibração e distribuição das probabilidades

![Calibração e distribuição das probabilidades](calibracao.png)

### Coeficientes da regressão logística

![Coeficientes da regressão logística](coeficientes.png)

### Ablação por variável

![Ablação por variável](ablacao.png)

### Separação das classes e ponto de corte

![Separação das classes e ponto de corte](probabilidades.png)

## 11. Como rodar

```bash
pip install -e ".[dev,notebook]"
pulsar resumo
pulsar relatorio
pulsar prever --mean-profile 140 --std-profile 55 --kurtosis-profile -0.2 --skewness-profile -0.7 --mean-dm 3 --std-dm 19 --kurtosis-dm 8 --skewness-dm 74
pulsar treinar
pytest
```

