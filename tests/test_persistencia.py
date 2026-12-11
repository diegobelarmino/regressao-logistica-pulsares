import numpy as np
import pytest

from regressao_logistica_pulsares.avaliacao import limiar_para_f1
from regressao_logistica_pulsares.dados import FEATURES
from regressao_logistica_pulsares.modelo import (
    coeficientes,
    probabilidades_oof,
    treinar_final,
)
from regressao_logistica_pulsares.persistencia import carregar_modelo, salvar_modelo


class TestPersistencia:
    def test_roundtrip(self, tmp_path, base):
        modelo = treinar_final(base)
        escolhido = limiar_para_f1(base["target_class"], probabilidades_oof(base))
        tabela = coeficientes(base)

        caminho_modelo, caminho_card = salvar_modelo(
            modelo, float(escolhido["limiar"]), escolhido, base, tmp_path, tabela
        )
        carregado, card = carregar_modelo(tmp_path)

        assert caminho_modelo.exists()
        assert caminho_card.exists()
        assert card["algoritmo"] == "Regressão logística"
        assert card["preprocessamento"] == "PowerTransformer (Yeo-Johnson)"
        assert card["limiar"] == pytest.approx(float(escolhido["limiar"]))
        assert np.allclose(
            carregado.predict_proba(base[FEATURES].head(5)),
            modelo.predict_proba(base[FEATURES].head(5)),
        )

    def test_card_tem_metadados(self, tmp_path, base):
        modelo = treinar_final(base)
        escolhido = limiar_para_f1(base["target_class"], probabilidades_oof(base))
        salvar_modelo(
            modelo,
            float(escolhido["limiar"]),
            escolhido,
            base,
            tmp_path,
            coeficientes(base),
        )

        _, card = carregar_modelo(tmp_path)

        assert set(card["features"]) == set(FEATURES)
        assert card["dataset"]["linhas"] == 17_898
        assert card["validacao"]["esquema"] == "StratifiedKFold"
        assert card["limitacoes"]
        assert "educacional" in card["aviso"]

    def test_arquivo_ausente(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            carregar_modelo(tmp_path)
