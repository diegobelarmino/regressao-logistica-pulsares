import pandas as pd
import pytest

from regressao_logistica_pulsares.dados import (
    ALVO,
    COLUNAS,
    ErroDeDados,
    carregar,
    resumo_duplicatas,
    taxa_de_pulsares,
    validar,
)

ORIGINAIS = {
    "mean_profile": "Mean of the integrated profile",
    "std_profile": "Standard deviation of the integrated profile",
    "kurtosis_profile": "Excess kurtosis of the integrated profile",
    "skewness_profile": "Skewness of the integrated profile",
    "mean_dm": "Mean of the DM-SNR curve",
    "std_dm": "Standard deviation of the DM-SNR curve",
    "kurtosis_dm": "Excess kurtosis of the DM-SNR curve",
    "skewness_dm": "Skewness of the DM-SNR curve",
    "target_class": "target_class",
}


class TestCarregar:
    def test_formato(self, base):
        assert base.shape == (17_898, 9)
        assert list(base.columns) == COLUNAS

    def test_tipos_numericos(self, base):
        assert all(pd.api.types.is_numeric_dtype(base[coluna]) for coluna in COLUNAS)

    def test_sem_nulos(self, base):
        assert not base.isna().any().any()

    def test_balanceamento(self, base):
        assert base[ALVO].value_counts().to_dict() == {0: 16_259, 1: 1_639}

    def test_taxa(self, base):
        assert taxa_de_pulsares(base) == pytest.approx(0.0916, abs=0.0001)

    def test_normaliza_os_nomes_originais(self, tmp_path, base):
        caminho = tmp_path / "original.csv"
        base.head(1_000).rename(columns=ORIGINAIS).to_csv(caminho, index=False)

        lida = carregar(caminho)

        assert list(lida.columns) == COLUNAS
        assert len(lida) == 1_000

    def test_arquivo_inexistente(self, tmp_path):
        with pytest.raises(ErroDeDados, match="não encontrado"):
            carregar(tmp_path / "nada.csv")

    def test_coluna_ausente(self, tmp_path):
        caminho = tmp_path / "incompleto.csv"
        pd.DataFrame({"mean_profile": [100], "target_class": [0]}).to_csv(caminho, index=False)

        with pytest.raises(ErroDeDados, match="Colunas ausentes"):
            carregar(caminho)

    def test_valor_nao_numerico(self, tmp_path, base):
        caminho = tmp_path / "texto.csv"
        copia = base.head(1_000).copy()
        copia["mean_profile"] = copia["mean_profile"].astype(object)
        copia.loc[copia.index[0], "mean_profile"] = "alto"
        copia.to_csv(caminho, index=False)

        with pytest.raises(ErroDeDados, match="não numéricos"):
            carregar(caminho)

    def test_nulo(self, tmp_path, base):
        caminho = tmp_path / "nulo.csv"
        copia = base.head(1_000).copy()
        copia.loc[copia.index[0], "std_dm"] = None
        copia.to_csv(caminho, index=False)

        with pytest.raises(ErroDeDados, match="nulos"):
            carregar(caminho)


class TestValidar:
    def test_base_valida_passa(self, base):
        validar(base)

    def test_alvo_invalido(self, base):
        copia = base.copy()
        copia.loc[copia.index[0], ALVO] = 2

        with pytest.raises(ErroDeDados, match="0 ou 1"):
            validar(copia)

    def test_fora_da_faixa(self, base):
        copia = base.copy()
        copia.loc[copia.index[0], "kurtosis_profile"] = 1_000

        with pytest.raises(ErroDeDados, match="kurtosis_profile fora"):
            validar(copia)

    def test_base_pequena(self, base):
        with pytest.raises(ErroDeDados, match="pequena"):
            validar(base.head(100))


class TestRepeticoes:
    def test_sem_duplicatas(self, base):
        resumo = resumo_duplicatas(base)

        assert resumo == {
            "linhas": 17_898,
            "duplicadas_completas": 0,
            "duplicadas_features": 0,
            "linhas_unicas": 17_898,
        }
