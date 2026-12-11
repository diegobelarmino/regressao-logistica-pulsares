import numpy as np
import pytest

from regressao_logistica_pulsares.avaliacao import (
    CUSTO_FALSO_NEGATIVO,
    CUSTO_FALSO_POSITIVO,
    limiar_para_f1,
    limiar_para_sensibilidade,
    matriz,
    melhor_limiar_por_custo,
    metricas,
    metricas_de_predicao,
    tabela_limiares,
)


class TestMatriz:
    def test_soma(self, base, probabilidade):
        cm = matriz(base["target_class"], probabilidade, 0.5)

        assert cm.shape == (2, 2)
        assert cm.sum() == len(base)

    def test_limiar_extremo(self, base, probabilidade):
        cm = matriz(base["target_class"], probabilidade, 1.1)

        assert cm[0, 1] == 0
        assert cm[1, 1] == 0


class TestMetricas:
    def test_coerencia(self, base, probabilidade):
        avaliacao = metricas(base["target_class"], probabilidade, 0.5)

        assert avaliacao["tn"] + avaliacao["fp"] + avaliacao["fn"] + avaliacao["tp"] == len(base)
        assert avaliacao["sensibilidade"] == pytest.approx(
            avaliacao["tp"] / (avaliacao["tp"] + avaliacao["fn"])
        )
        assert avaliacao["especificidade"] == pytest.approx(
            avaliacao["tn"] / (avaliacao["tn"] + avaliacao["fp"])
        )
        assert avaliacao["custo_relativo"] == pytest.approx(
            avaliacao["fn"] * CUSTO_FALSO_NEGATIVO + avaliacao["fp"] * CUSTO_FALSO_POSITIVO
        )

    def test_classificador_perfeito(self):
        avaliacao = metricas([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9], 0.5)

        assert avaliacao["sensibilidade"] == 1.0
        assert avaliacao["especificidade"] == 1.0
        assert avaliacao["precisao"] == 1.0
        assert avaliacao["f1"] == 1.0
        assert avaliacao["roc_auc"] == 1.0

    def test_auc_independe_do_limiar(self, base, probabilidade):
        baixo = metricas(base["target_class"], probabilidade, 0.2)
        alto = metricas(base["target_class"], probabilidade, 0.8)

        assert baixo["roc_auc"] == pytest.approx(alto["roc_auc"])
        assert baixo["brier"] == pytest.approx(alto["brier"])

    def test_metricas_de_predicao_equivalentes(self, base, probabilidade):
        previsto = (probabilidade >= 0.4).astype(int)
        direta = metricas_de_predicao(base["target_class"], previsto, probabilidade)
        por_limiar = metricas(base["target_class"], probabilidade, 0.4)

        for chave in ("tn", "fp", "fn", "tp", "sensibilidade", "f1", "acuracia"):
            assert direta[chave] == pytest.approx(por_limiar[chave])


class TestTabela:
    def test_limites_e_tamanho(self, base, probabilidade):
        tabela = tabela_limiares(base["target_class"], probabilidade)

        assert tabela["limiar"].min() == 0.0
        assert tabela["limiar"].max() == 1.0
        assert len(tabela) > 1_000

    def test_monotonicidade(self, base, probabilidade):
        tabela = tabela_limiares(base["target_class"], probabilidade).sort_values("limiar")

        assert tabela["sensibilidade"].is_monotonic_decreasing
        assert tabela["especificidade"].is_monotonic_increasing

    def test_custo_calculado(self, base, probabilidade):
        tabela = tabela_limiares(base["target_class"], probabilidade)

        esperado = tabela["fn"] * CUSTO_FALSO_NEGATIVO + tabela["fp"] * CUSTO_FALSO_POSITIVO
        assert np.allclose(tabela["custo_relativo"], esperado)


class TestLimiarF1:
    def test_atinge_o_maximo_da_tabela(self, base, probabilidade):
        escolhido = limiar_para_f1(base["target_class"], probabilidade)
        tabela = tabela_limiares(base["target_class"], probabilidade)

        assert escolhido["f1"] >= tabela["f1"].max() - 1e-9
        assert 0.2 < escolhido["limiar"] < 0.6

    def test_metricas_coerentes(self, base, probabilidade):
        escolhido = limiar_para_f1(base["target_class"], probabilidade)

        assert 0.8 < escolhido["sensibilidade"] <= 1
        assert escolhido["especificidade"] > 0.95
        assert escolhido["precisao"] > 0.85


class TestLimiarSensibilidade:
    def test_atinge_o_alvo(self, base, probabilidade):
        escolhido = limiar_para_sensibilidade(base["target_class"], probabilidade, 0.90)

        assert escolhido["sensibilidade"] >= 0.90
        assert escolhido["especificidade"] > 0.95

    def test_alvo_invalido(self, base, probabilidade):
        with pytest.raises(ValueError):
            limiar_para_sensibilidade(base["target_class"], probabilidade, 1.5)


class TestCusto:
    def test_minimo_da_tabela(self, base, probabilidade):
        escolhido = melhor_limiar_por_custo(base["target_class"], probabilidade)
        tabela = tabela_limiares(base["target_class"], probabilidade)

        assert escolhido["custo_relativo"] == pytest.approx(tabela["custo_relativo"].min())

    def test_custos_negativos(self, base, probabilidade):
        with pytest.raises(ValueError):
            melhor_limiar_por_custo(base["target_class"], probabilidade, custo_falso_negativo=-1)
