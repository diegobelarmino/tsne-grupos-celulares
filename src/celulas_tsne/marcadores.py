"""Genes marcadores: os que mais distinguem cada tipo celular da média geral."""

from __future__ import annotations

import pandas as pd
from sklearn.preprocessing import StandardScaler

from .dados import GENES, ROTULO


def media_por_tipo(df: pd.DataFrame) -> pd.DataFrame:
    """Média padronizada (z-score por gene) de cada gene em cada tipo celular."""
    padronizado = StandardScaler().fit_transform(df[list(GENES)].to_numpy(dtype=float))
    tabela = pd.DataFrame(padronizado, columns=list(GENES))
    tabela[ROTULO] = df[ROTULO].to_numpy()
    return tabela.groupby(ROTULO)[list(GENES)].mean()


def genes_marcadores(df: pd.DataFrame, top: int = 5) -> pd.DataFrame:
    """Os ``top`` genes mais acima da média geral em cada tipo celular."""
    medias = media_por_tipo(df)
    linhas = []
    for tipo, linha in medias.iterrows():
        ordenados = linha.sort_values(ascending=False).head(top)
        for posicao, (gene, valor) in enumerate(ordenados.items(), start=1):
            linhas.append(
                {
                    ROTULO: tipo,
                    "posicao": posicao,
                    "gene": gene,
                    "media_padronizada": float(valor),
                }
            )
    return pd.DataFrame(linhas)
