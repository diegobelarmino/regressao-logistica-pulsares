import numpy as np
import pytest

from regressao_logistica_pulsares.perfil import (
    balanceamento,
    contagem_por_classe,
    correlacoes,
    descritivas_por_classe,
    matriz_correlacao,
)


class TestBalanceamento:
    def test_soma_e_proporcao(self, base):
        tabela = balanceamento(base)

        assert tabela["observacoes"].sum() == len(base)
        assert tabela["proporcao"].sum() == pytest.approx(1.0)
        assert list(tabela["classe"]) == [0, 1]

    def test_contagens(self, base):
        assert contagem_por_classe(base) == {0: 16_259, 1: 1_639}


class TestDescritivas:
    def test_todas_as_variaveis(self, base):
        tabela = descritivas_por_classe(base)

        assert len(tabela) == 8
        assert {"media_sem", "media_com", "diferenca_relativa", "cohen_d"} <= set(tabela.columns)

    def test_curtose_e_a_mais_associada(self, base):
        tabela = descritivas_por_classe(base)

        assert (
            tabela.loc["kurtosis_profile", "media_com"]
            > tabela.loc["kurtosis_profile", "media_sem"]
        )
        assert tabela.loc["kurtosis_profile", "diferenca_relativa"] > 1
        assert tabela.loc["kurtosis_profile", "cohen_d"] > 1


class TestCorrelacoes:
    def test_ordenada_por_absoluto(self, base):
        serie = correlacoes(base)

        assert len(serie) == 8
        assert serie.abs().is_monotonic_decreasing

    def test_curtose_do_perfil_domina(self, base):
        serie = correlacoes(base)

        assert list(serie.index)[0] == "kurtosis_profile"
        assert serie["kurtosis_profile"] > 0.7
        assert serie["skewness_profile"] > 0.6

    def test_matriz_completa(self, base):
        matriz = matriz_correlacao(base)

        assert matriz.shape == (9, 9)
        assert np.allclose(matriz.values.diagonal(), 1.0)
        assert matriz.loc["kurtosis_profile", "target_class"] > 0.7
