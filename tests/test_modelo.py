import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PowerTransformer

from regressao_logistica_pulsares.dados import FEATURES
from regressao_logistica_pulsares.modelo import (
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


class TestCriarModelo:
    def test_pipeline_com_power(self):
        modelo = criar_modelo()

        assert isinstance(modelo, Pipeline)
        assert isinstance(modelo.named_steps["powertransformer"], PowerTransformer)
        assert modelo.named_steps["powertransformer"].method == "yeo-johnson"
        assert isinstance(modelo.named_steps["logisticregression"], LogisticRegression)

    def test_modelo_padronizado(self):
        modelo = criar_modelo_padronizado()

        assert "standardscaler" in modelo.named_steps


class TestOOF:
    def test_tamanho_e_faixa(self, base, probabilidade):
        assert len(probabilidade) == len(base)
        assert probabilidade.between(0, 1).all()

    def test_reprodutivel(self, base):
        a = probabilidades_oof(base)
        b = probabilidades_oof(base)

        assert np.array_equal(a, b)

    def test_padronizado_difere(self, base):
        a = probabilidades_oof(base)
        b = probabilidades_oof(base, modelo=criar_modelo_padronizado())

        assert not np.array_equal(a, b)


class TestCompararModelos:
    def test_cinco_modelos(self, base):
        tabela = comparar_modelos(base)

        assert list(tabela.index) == [
            "Regressão logística (Yeo-Johnson)",
            "Regressão logística (padronizada)",
            "HistGradientBoosting",
            "Sempre negativo",
            "Sempre positivo",
        ]

    def test_power_melhor_que_padronizado(self, base):
        tabela = comparar_modelos(base)

        assert (
            tabela.loc["Regressão logística (Yeo-Johnson)", "roc_auc"]
            > tabela.loc["Regressão logística (padronizada)", "roc_auc"]
        )
        assert tabela.loc["Regressão logística (Yeo-Johnson)", "pr_auc"] > 0.9

    def test_politicas_triviais(self, base):
        tabela = comparar_modelos(base)

        assert tabela.loc["Sempre negativo", "sensibilidade"] == 0.0
        assert tabela.loc["Sempre negativo", "especificidade"] == 1.0
        assert tabela.loc["Sempre positivo", "sensibilidade"] == 1.0
        assert tabela.loc["Sempre positivo", "especificidade"] == 0.0


class TestCompararC:
    def test_formato(self, base):
        tabela = comparar_C(base)

        assert len(tabela) == 9
        assert {"roc_auc", "pr_auc", "brier"} <= set(tabela.columns)
        assert tabela["roc_auc"].between(0.95, 1).all()


class TestAblacao:
    def test_formato(self, base):
        tabela = ablacao(base)

        assert len(tabela) == 8
        assert {"delta_auc", "delta_ap"} <= set(tabela.columns)

    def test_curtose_e_a_mais_importante(self, base):
        tabela = ablacao(base)

        assert tabela.loc["kurtosis_profile", "delta_ap"] < -0.02
        assert tabela["delta_ap"].idxmin() == "kurtosis_profile"


class TestCompararConjuntos:
    def test_formato(self, base):
        tabela = comparar_conjuntos(base)

        assert len(tabela) == 5
        assert {"n_features", "roc_auc", "pr_auc", "delta_ap"} <= set(tabela.columns)

    def test_quatro_features_reproduzem_oito(self, base):
        tabela = comparar_conjuntos(base)
        completo = tabela.loc["8: todas as variáveis"]
        quatro = tabela.loc["4: + curtose da curva DM-SNR"]

        assert abs(float(quatro["roc_auc"]) - float(completo["roc_auc"])) < 0.002
        assert abs(float(quatro["pr_auc"]) - float(completo["pr_auc"])) < 0.002


class TestTreinoFinal:
    def test_modelo_treinado(self, base):
        modelo = treinar_final(base)
        probabilidade = modelo.predict_proba(base[FEATURES].head(20))[:, 1]

        assert len(probabilidade) == 20
        assert ((probabilidade >= 0) & (probabilidade <= 1)).all()

    def test_classes(self, base):
        modelo = treinar_final(base)

        assert list(modelo.named_steps["logisticregression"].classes_) == [0, 1]


class TestCoeficientes:
    def test_formato(self, base):
        tabela = coeficientes(base)

        assert len(tabela) == 8
        assert {"coeficiente", "odds_ratio", "correlacao_marginal"} <= set(tabela.columns)
        assert np.allclose(tabela["odds_ratio"], np.exp(tabela["coeficiente"]))

    def test_curtose_no_topo(self, base):
        tabela = coeficientes(base)

        assert tabela.index[0] == "kurtosis_profile"

    def test_sinal_condicional_pode_diferir(self, base):
        tabela = coeficientes(base)

        assert tabela.loc["mean_profile", "coeficiente"] > 0
        assert tabela.loc["mean_profile", "correlacao_marginal"] < 0


class TestValidacaoRepetida:
    def test_formato(self, base):
        tabela = validacao_repetida(base, limiar=0.36, repeticoes=3)

        assert len(tabela) == 3
        assert tabela["roc_auc"].min() > 0.97

    def test_poucas_repeticoes(self, base):
        with pytest.raises(ValueError):
            validacao_repetida(base, limiar=0.36, repeticoes=1)


class TestValidacaoAninhada:
    def test_metricas_e_limiares(self, base):
        resultado = validacao_aninhada(base)
        avaliacao = resultado["metricas"]
        limiares = resultado["limiares"]

        assert len(limiares) == 5
        assert all(0 < limiar < 1 for limiar in limiares)
        assert avaliacao["f1"] > 0.85
        assert avaliacao["sensibilidade"] > 0.8
        assert avaliacao["tn"] + avaliacao["fp"] + avaliacao["fn"] + avaliacao["tp"] == len(base)


class TestErros:
    def test_todos_os_resultados(self, base, probabilidade):
        tabela = erros_por_resultado(base, probabilidade, 0.36)

        assert list(tabela.index) == ["TP", "FN", "FP", "TN"]
        assert tabela["n"].sum() == len(base)
        assert (tabela["probabilidade_minima"] <= tabela["probabilidade_media"]).all()
        assert (tabela["probabilidade_media"] <= tabela["probabilidade_maxima"]).all()

    def test_falsos_negativos_acima_dos_verdadeiros_negativos(self, base, probabilidade):
        tabela = erros_por_resultado(base, probabilidade, 0.36)

        assert tabela.loc["FN", "probabilidade_media"] > tabela.loc["TN", "probabilidade_media"]
