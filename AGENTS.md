# AGENTS.md

Instruções para agentes que trabalharem neste repositório.

## Comandos

```bash
pip install -e ".[dev,notebook]"
pulsar resumo
pulsar relatorio
pulsar prever --mean-profile 140 --std-profile 55 --kurtosis-profile -0.2 \
  --skewness-profile -0.7 --mean-dm 3 --std-dm 19 --kurtosis-dm 8 --skewness-dm 74
pulsar treinar
pytest
ruff check .
ruff format --check .
```

## Regras

- **Nunca usar acurácia como métrica principal.** Com 9,16% de positivos, nunca
  acusar já acerta 90,84%.
- **PR-AUC é a métrica de ranking.** ROC-AUC entra para comparabilidade.
- **O limiar é uma decisão explícita.** O padrão é máximo F1; sensibilidade 90%,
  95% e custo 10:1 também devem ser reportados.
- **Validação estratificada e out-of-fold.** Nenhum número pode vir de
  probabilidade treinada na própria linha.
- **Reportar incerteza.** Bootstrap e validação aninhada do limiar.
- **Coeficientes são condicionais.** Multicolinearidade faz o sinal diferir da
  correlação marginal; mostre as duas colunas.
- **Use tamanho de efeito, não só p-valor.** Com 17.898 linhas, qualquer teste
  rejeita a igualdade; o d de Cohen mostra a magnitude.
- **Nenhum número à mão no relatório.** Tudo vem de `src/regressao_logistica_pulsares/`.
- **A base é a oficial do desafio** (`data/raw/pulsar.csv`); não gerar dados.
- **Aviso educacional explícito** no README, relatório, model card e CLI.
- **Mudança de comportamento exige teste.**
- **Não copiar a resolução de referência.** Ela usa precisão isolada e chama de
  “maior precisão” um limiar escolhido por máximo F1.

## Estrutura

```text
src/regressao_logistica_pulsares/dados.py       leitura e validação
src/regressao_logistica_pulsares/perfil.py      EDA
src/regressao_logistica_pulsares/features.py    X/y e nomes
src/regressao_logistica_pulsares/avaliacao.py   métricas e limiares
src/regressao_logistica_pulsares/estatistica.py bootstrap
src/regressao_logistica_pulsares/modelo.py      logística, validação e ablação
src/regressao_logistica_pulsares/graficos.py    figuras (Agg somente na geração)
src/regressao_logistica_pulsares/relatorio.py   Markdown
src/regressao_logistica_pulsares/cli.py         argparse
docs/auditoria-referencia.md                    comparação com a solução oficial
```

## Armadilhas conhecidas

- Acurácia alta é o piso, não o resultado. Sempre compare com a regra “nunca
  acusar”.
- A classe positiva tem 9,16%; precisão e recall precisam ser lidos junto com a
  prevalência.
- As oito variáveis são correlacionadas: remover uma pode não mudar quase nada, e
  o coeficiente pode ter sinal oposto à correlação marginal.
- Não chamar `matplotlib.use("Agg")` no import: o Agg é forçado apenas em
  `graficos.gerar_todas`.
- O notebook é executado pela CI; mantenha-o executável e com saídas atualizadas.
- As figuras são dez; a CI confere a contagem.
