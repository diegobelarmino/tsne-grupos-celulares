from pathlib import Path

import pytest

from celulas_tsne.dados import carregar, matriz, rotulos
from celulas_tsne.embedding import rodar_tsne
from celulas_tsne.preparo import padronizar

RAIZ = Path(__file__).resolve().parents[1]
DADOS = RAIZ / "data" / "celulas.csv"


@pytest.fixture(scope="session")
def df():
    return carregar(DADOS)


@pytest.fixture(scope="session")
def padronizado(df):
    return padronizar(matriz(df))


@pytest.fixture(scope="session")
def labels(df):
    return rotulos(df)


@pytest.fixture(scope="session")
def embedding(padronizado):
    return rodar_tsne(padronizado, perplexity=30, semente=42)
