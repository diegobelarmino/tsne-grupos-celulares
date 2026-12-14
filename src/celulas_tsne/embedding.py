"""Embeddings t-SNE: execução, varredura de perplexity e estabilidade entre sementes."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Final

import numpy as np
from sklearn.manifold import TSNE

PERPLEXIDADES: Final = (5, 10, 15, 20, 30, 40, 50)
SEMENTES: Final = (0, 1, 2)
PERPLEXIDADE_PADRAO: Final = 30.0


def rodar_tsne(
    matriz: np.ndarray,
    perplexity: float = PERPLEXIDADE_PADRAO,
    semente: int = 42,
    n_componentes: int = 2,
    init: str = "pca",
    learning_rate: float | str = "auto",
    max_iter: int = 1000,
    metodo: str = "barnes_hut",
) -> np.ndarray:
    """Roda o t-SNE e devolve as coordenadas do embedding.

    ``init="pca"`` torna o resultado bem mais estável entre sementes do que
    ``init="random"`` — a inicialização aleatória muda a topologia global.
    ``metodo="barnes_hut"`` (padrão) é ~10x mais rápido que ``"exact"`` para
    1.200 células; use ``"exact"`` só para reprodutibilidade bit a bit.
    """
    if matriz.ndim != 2:
        raise ValueError("A matriz precisa ser 2-D.")
    if perplexity >= len(matriz):
        raise ValueError("perplexity precisa ser menor que o número de amostras.")
    if perplexity <= 0:
        raise ValueError("perplexity precisa ser positiva.")
    if metodo not in {"barnes_hut", "exact"}:
        raise ValueError("metodo precisa ser 'barnes_hut' ou 'exact'.")
    modelo = TSNE(
        n_components=n_componentes,
        perplexity=perplexity,
        init=init,
        learning_rate=learning_rate,
        max_iter=max_iter,
        random_state=semente,
        method=metodo,
    )
    return np.asarray(modelo.fit_transform(matriz), dtype=float)


def varrer_perplexidades(
    matriz: np.ndarray,
    valores: Sequence[float] = PERPLEXIDADES,
    semente: int = 42,
    n_componentes: int = 2,
) -> dict[float, np.ndarray]:
    """Um embedding por valor de perplexity, na ordem pedida."""
    return {
        float(valor): rodar_tsne(
            matriz, perplexity=float(valor), semente=semente, n_componentes=n_componentes
        )
        for valor in valores
    }


def estabilidade(
    matriz: np.ndarray,
    sementes: Iterable[int] = SEMENTES,
    perplexity: float = PERPLEXIDADE_PADRAO,
    init: str = "pca",
) -> dict[int, np.ndarray]:
    """Um embedding por semente, com os demais parâmetros fixos."""
    return {
        int(semente): rodar_tsne(matriz, perplexity=perplexity, semente=int(semente), init=init)
        for semente in sementes
    }
