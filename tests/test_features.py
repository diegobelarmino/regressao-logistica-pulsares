import pytest

from regressao_logistica_pulsares.dados import FEATURES
from regressao_logistica_pulsares.features import matriz, nomes_legiveis


class TestMatriz:
    def test_x_e_y(self, base):
        X, y = matriz(base)

        assert X.shape == (len(base), 8)
        assert len(y) == len(base)
        assert list(X.columns) == FEATURES
        assert y.name == "target_class"

    def test_subconjunto(self, base):
        X, y = matriz(base, ["mean_profile", "kurtosis_profile"])

        assert list(X.columns) == ["mean_profile", "kurtosis_profile"]
        assert len(y) == len(base)

    def test_coluna_invalida(self, base):
        with pytest.raises(ValueError, match="Features ausentes"):
            matriz(base, ["mean_profile", "nao_existe"])


class TestNomes:
    def test_todos_os_nomes(self):
        nomes = nomes_legiveis()

        assert len(nomes) == 8
        assert "média do perfil integrado" in nomes
        assert "curtose do perfil integrado" in nomes

    def test_subconjunto(self):
        assert nomes_legiveis(["kurtosis_profile"]) == ["curtose do perfil integrado"]
