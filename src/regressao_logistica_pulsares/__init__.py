"""Classificação de pulsares com regressão logística."""

from .avaliacao import (
    CUSTO_FALSO_NEGATIVO,
    CUSTO_FALSO_POSITIVO,
    limiar_para_f1,
    limiar_para_sensibilidade,
    matriz,
    melhor_limiar_por_custo,
    metricas,
    tabela_limiares,
)
from .dados import (
    ALVO,
    COLUNAS,
    FEATURES,
    NOMES_LEGIVEIS,
    carregar,
    resumo_duplicatas,
    taxa_de_pulsares,
    validar,
)
from .estatistica import bootstrap_diferenca, bootstrap_intervalos
from .features import matriz as matriz_de_features
from .features import nomes_legiveis
from .modelo import (
    ablacao,
    coeficientes,
    comparar_C,
    comparar_conjuntos,
    comparar_modelos,
    criar_modelo,
    criar_modelo_padronizado,
    erros_por_resultado,
    probabilidades_oof,
    treinar_final,
    validacao_aninhada,
    validacao_repetida,
)
from .perfil import (
    balanceamento,
    correlacoes,
    descritivas_por_classe,
    matriz_correlacao,
)
from .persistencia import carregar_modelo, salvar_modelo
from .relatorio import gerar_relatorio

__version__ = "0.1.0"

__all__ = [
    "ALVO",
    "COLUNAS",
    "CUSTO_FALSO_NEGATIVO",
    "CUSTO_FALSO_POSITIVO",
    "FEATURES",
    "NOMES_LEGIVEIS",
    "ablacao",
    "balanceamento",
    "bootstrap_diferenca",
    "bootstrap_intervalos",
    "carregar",
    "carregar_modelo",
    "coeficientes",
    "comparar_C",
    "comparar_conjuntos",
    "comparar_modelos",
    "correlacoes",
    "criar_modelo",
    "criar_modelo_padronizado",
    "descritivas_por_classe",
    "erros_por_resultado",
    "gerar_relatorio",
    "limiar_para_f1",
    "limiar_para_sensibilidade",
    "matriz",
    "matriz_correlacao",
    "matriz_de_features",
    "melhor_limiar_por_custo",
    "metricas",
    "nomes_legiveis",
    "probabilidades_oof",
    "resumo_duplicatas",
    "salvar_modelo",
    "tabela_limiares",
    "taxa_de_pulsares",
    "treinar_final",
    "validacao_aninhada",
    "validacao_repetida",
    "validar",
]
