# Dados

## `raw/pulsar.csv`

Dataset oficial do desafio **Identificação de Estrelas de Nêutrons Pulsares**,
da jornada de Machine Learning da Rocketseat.

- 17.898 observações e 9 colunas: 8 atributos estatísticos + `target_class`
- `target_class = 1`: pulsar real; `0`: não-pulsar (ruído ou outra fonte)
- 1.639 pulsares (9,16%) e 16.259 não-pulsares
- Nenhum valor nulo e nenhuma linha duplicada
- Cada linha é uma medição independente; não há grupos repetidos

O arquivo foi extraído do zip disponibilizado na seção de recursos do desafio e
fica versionado para que a CI e qualquer pessoa possam reproduzir o relatório
sem depender de download externo. O mesmo arquivo aparece no repositório
[`rocketseat-education/Desenvolvimento-de-IA`](https://github.com/rocketseat-education/Desenvolvimento-de-IA)
em `ia-para-produtos-desafio-regressao-logistica/datasets/pulsar.csv` (hash
SHA-256 idêntico). Uso educacional, vinculado ao desafio.

## Dicionário

| Coluna original | Nome interno | Papel |
| --- | --- | --- |
| Mean of the integrated profile | `mean_profile` | média do perfil integrado |
| Standard deviation of the integrated profile | `std_profile` | desvio padrão do perfil |
| Excess kurtosis of the integrated profile | `kurtosis_profile` | curtose excessiva do perfil |
| Skewness of the integrated profile | `skewness_profile` | assimetria do perfil |
| Mean of the DM-SNR curve | `mean_dm` | média da curva DM-SNR |
| Standard deviation of the DM-SNR curve | `std_dm` | desvio padrão da curva DM-SNR |
| Excess kurtosis of the DM-SNR curve | `kurtosis_dm` | curtose excessiva da curva DM-SNR |
| Skewness of the DM-SNR curve | `skewness_dm` | assimetria da curva DM-SNR |
| target_class | `target_class` | alvo binário |
