"""Figuras do relatório de t-SNE."""

from __future__ import annotations

from pathlib import Path
from typing import Final

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

from .dados import GENES, ROTULO  # noqa: E402

PALETA: Final = "tab10"


def _salvar(fig: plt.Figure, caminho: Path) -> Path:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(caminho, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return caminho


def _dispersao(ax: plt.Axes, coords: np.ndarray, rotulos: np.ndarray, titulo: str) -> None:
    tabela = pd.DataFrame({"x": coords[:, 0], "y": coords[:, 1], ROTULO: rotulos})
    sns.scatterplot(
        data=tabela,
        x="x",
        y="y",
        hue=ROTULO,
        palette=PALETA,
        s=14,
        alpha=0.85,
        linewidth=0,
        ax=ax,
        legend=False,
    )
    ax.set_title(titulo, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])


def correlacao_genes(df: pd.DataFrame, caminho: Path) -> Path:
    """Heatmap 50×50 da correlação de Pearson entre genes (sem anotação: são 50)."""
    tabela = df[list(GENES)].corr()
    fig, ax = plt.subplots(figsize=(8, 7))
    sns.heatmap(
        tabela,
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        xticklabels=False,
        yticklabels=False,
        cbar_kws={"label": "correlação de Pearson"},
        ax=ax,
    )
    ax.set_title("Correlação entre os 50 genes")
    ax.set_xlabel("genes")
    ax.set_ylabel("genes")
    fig.tight_layout()
    return _salvar(fig, caminho)


def embedding_por_tipo(coords: np.ndarray, rotulos: np.ndarray, caminho: Path, titulo: str) -> Path:
    """Scatter do embedding colorido pelos tipos celulares, com legenda."""
    tabela = pd.DataFrame({"x": coords[:, 0], "y": coords[:, 1], ROTULO: rotulos})
    fig, ax = plt.subplots(figsize=(8, 6.5))
    sns.scatterplot(
        data=tabela,
        x="x",
        y="y",
        hue=ROTULO,
        palette=PALETA,
        s=16,
        alpha=0.85,
        linewidth=0,
        ax=ax,
    )
    ax.set_title(titulo)
    ax.set_xlabel("dimensão 1")
    ax.set_ylabel("dimensão 2")
    ax.legend(title="tipo celular", bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False)
    fig.tight_layout()
    return _salvar(fig, caminho)


def grade_perplexidades(
    embeddings: dict[float, np.ndarray],
    rotulos: np.ndarray,
    caminho: Path,
    colunas: int = 4,
) -> Path:
    """Grade de embeddings, um por perplexity."""
    valores = sorted(embeddings)
    linhas = int(np.ceil(len(valores) / colunas))
    fig, eixos = plt.subplots(linhas, colunas, figsize=(4 * colunas, 3.6 * linhas))
    for ax, perplexity in zip(np.atleast_1d(eixos).ravel(), valores, strict=False):
        _dispersao(ax, embeddings[perplexity], rotulos, f"perplexity = {perplexity:g}")
    for ax in np.atleast_1d(eixos).ravel()[len(valores) :]:
        ax.axis("off")
    fig.suptitle("t-SNE em função da perplexity (mesma semente, init=pca)")
    fig.tight_layout()
    return _salvar(fig, caminho)


def curva_perplexidade(tabela: pd.DataFrame, caminho: Path) -> Path:
    """Métricas de qualidade ao longo da perplexity."""
    fig, eixos = plt.subplots(1, 2, figsize=(12, 4.2))
    sns.lineplot(
        data=tabela,
        x="perplexity",
        y="trustworthiness",
        marker="o",
        label="trustworthiness",
        ax=eixos[0],
    )
    sns.lineplot(
        data=tabela,
        x="perplexity",
        y="vizinhanca",
        marker="o",
        label="preservação de vizinhança",
        ax=eixos[0],
    )
    sns.lineplot(
        data=tabela, x="perplexity", y="silhueta", marker="o", label="silhueta", ax=eixos[0]
    )
    eixos[0].set_title("Qualidade do embedding por perplexity")
    eixos[0].set_xlabel("perplexity")
    eixos[0].set_ylabel("métrica")
    eixos[0].legend(fontsize=8, frameon=False)

    sns.lineplot(
        data=tabela, x="perplexity", y="acuracia_knn", marker="o", label="kNN", ax=eixos[1]
    )
    sns.lineplot(
        data=tabela, x="perplexity", y="ari_kmeans", marker="o", label="KMeans (ARI)", ax=eixos[1]
    )
    eixos[1].set_title("Separação dos tipos celulares por perplexity")
    eixos[1].set_xlabel("perplexity")
    eixos[1].set_ylabel("métrica")
    eixos[1].set_ylim(0, 1.02)
    eixos[1].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    return _salvar(fig, caminho)


def estabilidade(embeddings: dict[int, np.ndarray], rotulos: np.ndarray, caminho: Path) -> Path:
    """Um painel por semente, para mostrar o quanto o desenho muda."""
    sementes = sorted(embeddings)
    fig, eixos = plt.subplots(1, len(sementes), figsize=(4.2 * len(sementes), 4))
    for ax, semente in zip(np.atleast_1d(eixos), sementes, strict=False):
        _dispersao(ax, embeddings[semente], rotulos, f"semente = {semente}")
    fig.suptitle("Estabilidade do t-SNE entre sementes (mesma perplexity, init=pca)")
    fig.tight_layout()
    return _salvar(fig, caminho)


def pca_baseline(
    coords: np.ndarray, variancia: np.ndarray, rotulos: np.ndarray, caminho: Path
) -> Path:
    """Scatter das duas primeiras componentes principais, colorido pelos tipos."""
    tabela = pd.DataFrame({"x": coords[:, 0], "y": coords[:, 1], ROTULO: rotulos})
    fig, ax = plt.subplots(figsize=(8, 6.5))
    sns.scatterplot(
        data=tabela,
        x="x",
        y="y",
        hue=ROTULO,
        palette=PALETA,
        s=16,
        alpha=0.85,
        linewidth=0,
        ax=ax,
    )
    ax.set_title(
        f"PCA (baseline linear) — PC1 {variancia[0] * 100:.1f}% + PC2 {variancia[1] * 100:.1f}% "
        "da variância"
    )
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend(title="tipo celular", bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False)
    fig.tight_layout()
    return _salvar(fig, caminho)


def tsne_3d(coords: np.ndarray, rotulos: np.ndarray, caminho: Path) -> Path:
    """Projeção 3D do t-SNE (visão fixa, reproduzível)."""
    fig = plt.figure(figsize=(8, 6.5))
    ax = fig.add_subplot(111, projection="3d")
    paleta = plt.get_cmap(PALETA)
    for indice, tipo in enumerate(sorted(set(rotulos.tolist()))):
        mascara = rotulos == tipo
        ax.scatter(
            coords[mascara, 0],
            coords[mascara, 1],
            coords[mascara, 2],
            s=10,
            alpha=0.8,
            color=paleta(indice),
            label=tipo,
        )
    ax.set_title("t-SNE em 3 dimensões")
    ax.set_xlabel("dim 1")
    ax.set_ylabel("dim 2")
    ax.set_zlabel("dim 3")
    ax.legend(title="tipo celular", fontsize=8, loc="upper left", bbox_to_anchor=(1.05, 1))
    ax.view_init(elev=22, azim=45)
    fig.tight_layout()
    return _salvar(fig, caminho)
