"""t-SNE em grupos celulares por expressão gênica (desafio Rocketseat)."""

from .avaliacao import (
    acuracia_knn,
    ari_kmeans,
    confianca,
    estabilidade_entre_sementes,
    metricas,
    preservacao_vizinhanca,
    silhueta,
    tabela_perplexidades,
)
from .dados import GENES, ROTULO, carregar, distribuicao_tipos, matriz, rotulos, validar
from .embedding import PERPLEXIDADES, rodar_tsne, varrer_perplexidades
from .marcadores import genes_marcadores
from .preparo import padronizar, reduzir_pca

__version__ = "0.1.0"

__all__ = [
    "GENES",
    "PERPLEXIDADES",
    "ROTULO",
    "acuracia_knn",
    "ari_kmeans",
    "carregar",
    "confianca",
    "distribuicao_tipos",
    "estabilidade_entre_sementes",
    "genes_marcadores",
    "matriz",
    "metricas",
    "padronizar",
    "preservacao_vizinhanca",
    "reduzir_pca",
    "rodar_tsne",
    "rotulos",
    "silhueta",
    "tabela_perplexidades",
    "validar",
    "varrer_perplexidades",
    "__version__",
]
