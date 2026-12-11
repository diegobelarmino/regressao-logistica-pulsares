import numpy as np
import pytest

from regressao_logistica_pulsares.estatistica import (
    bootstrap_diferenca,
    bootstrap_intervalos,
)
from regressao_logistica_pulsares.modelo import (
    criar_modelo_padronizado,
    probabilidades_oof,
)


class TestBootstrapIntervalos:
    def test_formato(self, base, probabilidade):
        intervalos = bootstrap_intervalos(base, probabilidade, 0.36, n_boot=120, semente=7)

        assert list(intervalos.index) == [
            "roc_auc",
            "pr_auc",
            "acuracia",
            "sensibilidade",
            "especificidade",
            "precisao",
            "f1",
            "brier",
        ]
        assert (intervalos["inferior"] <= intervalos["superior"]).all()
        assert intervalos[["inferior", "superior"]].stack().between(0, 1).all()

    def test_reprodutivel(self, base, probabilidade):
        primeira = bootstrap_intervalos(base, probabilidade, 0.5, n_boot=100, semente=3)
        segunda = bootstrap_intervalos(base, probabilidade, 0.5, n_boot=100, semente=3)

        assert primeira.equals(segunda)

    def test_poucas_reamostragens(self, base, probabilidade):
        with pytest.raises(ValueError):
            bootstrap_intervalos(base, probabilidade, n_boot=10)

    def test_confianca_invalida(self, base, probabilidade):
        with pytest.raises(ValueError):
            bootstrap_intervalos(base, probabilidade, n_boot=100, confianca=1.5)


class TestBootstrapDiferenca:
    def test_pr_auc_positiva(self, base, probabilidade):
        padronizada = probabilidades_oof(base, modelo=criar_modelo_padronizado())
        resultado = bootstrap_diferenca(
            base, probabilidade, padronizada, metrica="pr_auc", n_boot=120, semente=5
        )

        assert resultado["diferenca"] > 0
        assert resultado["inferior"] > 0
        assert 0 <= resultado["p_valor"] <= 1

    def test_troca_de_lado(self, base, probabilidade):
        padronizada = probabilidades_oof(base, modelo=criar_modelo_padronizado())
        ida = bootstrap_diferenca(
            base, probabilidade, padronizada, metrica="roc_auc", n_boot=100, semente=5
        )
        volta = bootstrap_diferenca(
            base, padronizada, probabilidade, metrica="roc_auc", n_boot=100, semente=5
        )

        assert ida["diferenca"] == pytest.approx(-volta["diferenca"])
        assert np.sign(ida["inferior"]) == -np.sign(volta["superior"])

    def test_metrica_invalida(self, base, probabilidade):
        with pytest.raises(ValueError):
            bootstrap_diferenca(base, probabilidade, probabilidade, metrica="rmse")

    def test_poucas_reamostragens(self, base, probabilidade):
        with pytest.raises(ValueError):
            bootstrap_diferenca(base, probabilidade, probabilidade, n_boot=10)
