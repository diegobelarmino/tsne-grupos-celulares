"""Métricas para avaliar o embedding: vizinhança, separação e estabilidade."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial import procrustes
from sklearn.cluster import KMeans
from sklearn.manifold import trustworthiness
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors


def confianca(original: np.ndarray, embedding: np.ndarray, k: int = 10) -> float:
    """Trustworthiness: o quanto vizinhos no embedding eram vizinhos no espaço original."""
    return float(trustworthiness(original, embedding, n_neighbors=k))


def preservacao_vizinhanca(original: np.ndarray, embedding: np.ndarray, k: int = 10) -> float:
    """Fração média dos k vizinhos mais próximos que permanecem vizinhos no embedding."""
    vizinhos_originais = _vizinhos(original, k)
    vizinhos_embedding = _vizinhos(embedding, k)
    sobreposicoes = [
        len(conjunto & vizinhos_embedding[indice]) / k
        for indice, conjunto in enumerate(vizinhos_originais)
    ]
    return float(np.mean(sobreposicoes))


def _vizinhos(matriz: np.ndarray, k: int) -> list[set[int]]:
    if k < 1:
        raise ValueError("k precisa ser >= 1.")
    modelo = NearestNeighbors(n_neighbors=k + 1).fit(matriz)
    _, indices = modelo.kneighbors(matriz)
    return [set(linha[1:].tolist()) for linha in indices]


def acuracia_knn(embedding: np.ndarray, rotulos: np.ndarray, k: int = 5) -> float:
    """Acurácia de um kNN (5 dobras estratificadas) sobre o embedding."""
    dobras = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    modelo = KNeighborsClassifier(n_neighbors=k)
    return float(cross_val_score(modelo, embedding, rotulos, cv=dobras).mean())


def silhueta(embedding: np.ndarray, rotulos: np.ndarray) -> float:
    """Silhueta do embedding usando os rótulos verdadeiros."""
    return float(silhouette_score(embedding, rotulos))


def ari_kmeans(embedding: np.ndarray, rotulos: np.ndarray) -> float:
    """KMeans com o número de tipos reais; ARI contra os rótulos verdadeiros.

    Mede se a estrutura é descoberta sem supervisão, e não apenas separável
    por um classificador que usa os rótulos.
    """
    n_grupos = len(set(np.asarray(rotulos).tolist()))
    modelo = KMeans(n_clusters=n_grupos, n_init=10, random_state=42)
    grupos = modelo.fit_predict(embedding)
    return float(adjusted_rand_score(rotulos, grupos))


def metricas(original: np.ndarray, embedding: np.ndarray, rotulos: np.ndarray) -> dict[str, float]:
    """Pacote de métricas para um embedding 2D (ou 3D)."""
    if len(embedding) != len(original):
        raise ValueError("Embedding e matriz original precisam ter o mesmo número de linhas.")
    return {
        "trustworthiness": confianca(original, embedding),
        "vizinhanca": preservacao_vizinhanca(original, embedding),
        "silhueta": silhueta(embedding, rotulos),
        "acuracia_knn": acuracia_knn(embedding, rotulos),
        "ari_kmeans": ari_kmeans(embedding, rotulos),
    }


def tabela_perplexidades(
    original: np.ndarray,
    embeddings: dict[float, np.ndarray],
    rotulos: np.ndarray,
) -> pd.DataFrame:
    """Uma linha por perplexity, com todas as métricas."""
    linhas = []
    for perplexity, embedding in embeddings.items():
        linha = {"perplexity": float(perplexity)}
        linha |= metricas(original, embedding, rotulos)
        linhas.append(linha)
    return pd.DataFrame(linhas).sort_values("perplexity").reset_index(drop=True)


def estabilidade_entre_sementes(
    embeddings: dict[int, np.ndarray], rotulos: np.ndarray
) -> pd.DataFrame:
    """Compara pares de sementes: ARI do KMeans e distância de Procrustes."""
    sementes = sorted(embeddings)
    linhas = []
    for indice, primeira in enumerate(sementes):
        for segunda in sementes[indice + 1 :]:
            grupo_a = _grupos(embeddings[primeira], rotulos)
            grupo_b = _grupos(embeddings[segunda], rotulos)
            # scipy devolve (mtx1, mtx2, disparity[, scale]) dependendo da versão.
            desvio = float(procrustes(embeddings[primeira], embeddings[segunda])[2])
            linhas.append(
                {
                    "semente_a": primeira,
                    "semente_b": segunda,
                    "ari_entre_sementes": float(adjusted_rand_score(grupo_a, grupo_b)),
                    "procrustes": float(desvio),
                }
            )
    return pd.DataFrame(linhas)


def _grupos(embedding: np.ndarray, rotulos: np.ndarray) -> np.ndarray:
    n_grupos = len(set(np.asarray(rotulos).tolist()))
    return KMeans(n_clusters=n_grupos, n_init=10, random_state=42).fit_predict(embedding)
