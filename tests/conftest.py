from pathlib import Path

import pandas as pd
import pytest

from regressao_logistica_pulsares.dados import carregar
from regressao_logistica_pulsares.modelo import probabilidades_oof

RAIZ = Path(__file__).resolve().parents[1]
CSV = RAIZ / "data" / "raw" / "pulsar.csv"


@pytest.fixture(scope="session")
def base() -> pd.DataFrame:
    return carregar(CSV)


@pytest.fixture(scope="session")
def probabilidade(base) -> pd.Series:
    return pd.Series(probabilidades_oof(base), index=base.index)
