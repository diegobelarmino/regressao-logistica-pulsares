import json

import pytest

from regressao_logistica_pulsares.cli import main
from regressao_logistica_pulsares.relatorio import gerar_relatorio


@pytest.fixture(scope="session")
def relatorio(tmp_path_factory):
    pasta = tmp_path_factory.mktemp("relatorio")
    destino = gerar_relatorio(pasta / "relatorio.md", pasta / "figuras", n_boot=100)
    return destino, destino.read_text(encoding="utf-8")


def test_relatorio_tem_as_secoes(relatorio):
    _, texto = relatorio
    for secao in (
        "Resumo",
        "1. Origem dos dados",
        "2. Análise exploratória",
        "3. Metodologia",
        "4. Comparação de modelos",
        "Ablação",
        "Modelo parcimonioso",
        "5. Avaliação",
        "Incerteza e estabilidade",
        "6. Limiar e custo",
        "7. Calibração, coeficientes e erros",
        "8. Análise final",
        "9. Limitações",
        "11. Como rodar",
    ):
        assert secao.lower() in texto.lower()


def test_relatorio_usa_o_dataset_oficial(relatorio):
    _, texto = relatorio

    assert "17.898" in texto
    assert "1.639" in texto
    assert "rocketseat-education" in texto


def test_relatorio_explicita_o_desbalanceamento(relatorio):
    _, texto = relatorio

    assert "9,16%" in texto
    assert "90,84%" in texto
    assert "acurácia" in texto.lower()
    assert "PR-AUC" in texto


def test_relatorio_compara_com_a_referencia(relatorio):
    _, texto = relatorio

    assert "0,941" in texto
    assert "máximo F1" in texto
    assert "referência" in texto
    assert "sensibilidade" in texto.lower()


def test_relatorio_quantifica_incerteza(relatorio):
    _, texto = relatorio

    assert "bootstrap" in texto
    assert "IC 95%" in texto
    assert "validação aninhada" in texto
    assert "limiares por fold" in texto


def test_relatorio_tem_efeito_e_parcimonia(relatorio):
    _, texto = relatorio

    assert "d de Cohen" in texto
    assert "quatro features" in texto
    assert "8: todas as variáveis" in texto


def test_relatorio_discute_coeficientes(relatorio):
    _, texto = relatorio

    assert "odds ratio" in texto.lower()
    assert "multicolinearidade" in texto.lower()
    assert "ablação" in texto.lower()


def test_relatorio_gera_dez_figuras(relatorio):
    destino, _ = relatorio
    pngs = {p.name for p in (destino.parent / "figuras").glob("*.png")}

    assert pngs == {
        "ablacao.png",
        "balanceamento.png",
        "calibracao.png",
        "coeficientes.png",
        "correlacoes.png",
        "curvas.png",
        "distribuicoes.png",
        "limiar.png",
        "matriz_confusao.png",
        "probabilidades.png",
    }
    assert (destino.parent / "figuras" / "curvas.png").stat().st_size > 0


def test_sem_figuras_nao_cria_pasta(tmp_path):
    gerar_relatorio(tmp_path / "relatorio.md", n_boot=100)

    assert not (tmp_path / "figuras").exists()


class TestCLI:
    def test_resumo(self, capsys):
        codigo = main(["resumo"])
        saida = capsys.readouterr().out

        assert codigo == 0
        assert "observações" in saida
        assert "ROC-AUC" in saida
        assert "limiar de F1 máximo" in saida
        assert "aninhada" in saida

    def test_prever_nao_pulsar(self, capsys):
        codigo = main(
            [
                "prever",
                "--mean-profile",
                "140.5625",
                "--std-profile",
                "55.68378214",
                "--kurtosis-profile",
                "-0.234571412",
                "--skewness-profile",
                "-0.699648398",
                "--mean-dm",
                "3.199832776",
                "--std-dm",
                "19.11042633",
                "--kurtosis-dm",
                "7.975531794",
                "--skewness-dm",
                "74.24222492",
            ]
        )
        saida = capsys.readouterr().out

        assert codigo == 0
        assert "probabilidade de pulsar" in saida
        assert "não-pulsar" in saida
        assert "não substitui" in saida

    def test_prever_pulsar(self, capsys):
        codigo = main(
            [
                "prever",
                "--mean-profile",
                "99.3671875",
                "--std-profile",
                "41.57220208",
                "--kurtosis-profile",
                "1.547196967",
                "--skewness-profile",
                "4.154106043",
                "--mean-dm",
                "27.55518395",
                "--std-dm",
                "61.71901588",
                "--kurtosis-dm",
                "2.20880796",
                "--skewness-dm",
                "3.662680136",
            ]
        )
        saida = capsys.readouterr().out

        assert codigo == 0
        assert "PULSAR" in saida

    def test_prever_fora_da_faixa(self, capsys):
        codigo = main(
            [
                "prever",
                "--mean-profile",
                "140",
                "--std-profile",
                "55",
                "--kurtosis-profile",
                "1000",
                "--skewness-profile",
                "-0.7",
                "--mean-dm",
                "3",
                "--std-dm",
                "19",
                "--kurtosis-dm",
                "8",
                "--skewness-dm",
                "74",
            ]
        )

        assert codigo == 2
        assert "fora da faixa" in capsys.readouterr().err

    def test_treinar_salva_modelo_e_card(self, tmp_path, capsys):
        codigo = main(["treinar", "--saida", str(tmp_path)])
        saida = capsys.readouterr().out

        assert codigo == 0
        assert (tmp_path / "modelo.joblib").exists()
        assert (tmp_path / "model_card.json").exists()
        assert "model card" in saida

        card = json.loads((tmp_path / "model_card.json").read_text(encoding="utf-8"))
        assert card["algoritmo"] == "Regressão logística"
        assert 0 < card["limiar"] < 1
        assert card["dataset"]["linhas"] == 17_898
