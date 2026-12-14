"""Pré-processamento: padronização dos genes e redução por PCA."""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def padronizar(matriz: np.ndarray) -> np.ndarray:
    """Z-score por gene.

    t-SNE usa distância euclidiana; sem padronizar, genes com variância alta
    (``gene_5``, ``gene_38``) dominariam a vizinhança.
    """
    if matriz.ndim != 2:
        raise ValueError("A matriz precisa ser 2-D.")
    return StandardScaler().fit_transform(matriz)


def reduzir_pca(
    matriz_padronizada: np.ndarray, n_componentes: int = 2
) -> tuple[np.ndarray, np.ndarray]:
    """PCA com ``n_componentes``; devolve coordenadas e razão de variância explicada.

    Também serve de *baseline* linear para comparar com o t-SNE.
    """
    if n_componentes < 1:
        raise ValueError("n_componentes precisa ser >= 1.")
    if n_componentes > min(matriz_padronizada.shape):
        raise ValueError("n_componentes maior que o número de dimensões disponíveis.")
    modelo = PCA(n_components=n_componentes, random_state=42)
    coordenadas = modelo.fit_transform(matriz_padronizada)
    return coordenadas, modelo.explained_variance_ratio_
