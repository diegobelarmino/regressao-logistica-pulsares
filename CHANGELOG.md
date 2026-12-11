# Changelog

Todas as mudanças relevantes deste projeto são registradas aqui.
O formato segue [Keep a Changelog](https://keepachangelog.com/pt-BR/1.1.0/) e o
projeto adere ao [Versionamento Semântico](https://semver.org/lang/pt-BR/).

## [Não lançado]

## [0.1.0] - 2026-12-11

### Adicionado

- Leitura e validação do dataset oficial do desafio (17.898 observações, 8
  atributos, 1.639 pulsares).
- Análise exploratória com balanceamento, distribuições, correlações e o piso de
  acurácia da regra “nunca acusar”.
- Pipeline Yeo-Johnson + regressão logística com validação estratificada
  out-of-fold.
- Comparação com padronização simples, HistGradientBoosting e políticas triviais.
- Ablação por variável, coeficientes, odds ratios e correlação marginal.
- d de Cohen na análise descritiva e comparação de conjuntos parcimoniosos de
  features.
- Métricas de sensibilidade, especificidade, precisão, F1, ROC-AUC, PR-AUC,
  Brier e log-loss.
- Limiar de máximo F1, cenários de sensibilidade 90/95% e custo relativo 10:1.
- Bootstrap de 1.000 reamostragens e validação repetida/aninhada.
- Relatório em Markdown com dez figuras.
- Auditoria da resolução de referência em `docs/auditoria-referencia.md`.
- CLI `pulsar resumo | relatorio | prever | treinar` e model card.
- Notebook executável com 20 células validado pela CI.
- 90 testes e CI em Python 3.12–3.13.

[Não lançado]: https://github.com/diegobelarmino/regressao-logistica-pulsares/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/diegobelarmino/regressao-logistica-pulsares/releases/tag/v0.1.0
