"""Dataset de expressão gênica: schema, validação e resumo."""

from __future__ import annotations

from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd

ROTULO: Final = "cell_type"
GENES: Final = tuple(f"gene_{indice}" for indice in range(1, 51))
COLUNAS: Final = (*GENES, ROTULO)


class SchemaError(ValueError):
    """O arquivo não corresponde ao schema do desafio."""


def _validar_colunas(df: pd.DataFrame) -> None:
    faltando = [coluna for coluna in COLUNAS if coluna not in df.columns]
    if faltando:
        raise SchemaError(f"Colunas ausentes: {', '.join(faltando)}.")
    extras = [coluna for coluna in df.columns if coluna not in COLUNAS]
    if extras:
        raise SchemaError(f"Colunas inesperadas: {', '.join(extras)}.")


def validar(df: pd.DataFrame) -> pd.DataFrame:
    """Valida schema, tipos e integridade; devolve o ``DataFrame`` convertido."""
    _validar_colunas(df)
    convertido = df[list(COLUNAS)].copy()
    for gene in GENES:
        convertido[gene] = pd.to_numeric(convertido[gene], errors="raise").astype(float)
    convertido[ROTULO] = convertido[ROTULO].astype(str).str.strip()

    if convertido.isna().any().any():
        colunas = ", ".join(convertido.columns[convertido.isna().any()].tolist())
        raise SchemaError(f"Valores ausentes em: {colunas}.")
    if (convertido[ROTULO] == "").any():
        raise SchemaError("Há células sem rótulo em cell_type.")
    if convertido[ROTULO].nunique() < 2:
        raise SchemaError("cell_type precisa de pelo menos dois grupos.")
    if len(convertido) < 50:
        raise SchemaError("A base precisa de pelo menos 50 células.")
    return convertido


def carregar(caminho: str | Path) -> pd.DataFrame:
    """Lê o CSV de expressão gênica e valida o schema."""
    arquivo = Path(caminho)
    if not arquivo.exists():
        raise FileNotFoundError(f"Dataset não encontrado: {arquivo}")
    return validar(pd.read_csv(arquivo))


def salvar(df: pd.DataFrame, caminho: str | Path) -> Path:
    destino = Path(caminho)
    destino.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(destino, index=False)
    return destino


def resumo(df: pd.DataFrame) -> pd.DataFrame:
    """Estatísticas por gene: média, desvio, mínimo, máximo e variância."""
    tabela = df[list(GENES)].describe().T
    tabela["variancia"] = df[list(GENES)].var().to_numpy()
    return tabela[["mean", "std", "min", "max", "variancia"]].rename_axis("gene").reset_index()


def distribuicao_tipos(df: pd.DataFrame) -> pd.DataFrame:
    """Contagem e proporção de cada tipo celular."""
    contagem = df[ROTULO].value_counts().rename_axis(ROTULO).reset_index(name="n")
    contagem["proporcao"] = contagem["n"] / len(df)
    return contagem.sort_values(ROTULO).reset_index(drop=True)


def matriz(df: pd.DataFrame) -> np.ndarray:
    """Matriz células × genes, na ordem canônica das colunas."""
    return df[list(GENES)].to_numpy(dtype=float)


def rotulos(df: pd.DataFrame) -> np.ndarray:
    """Vetor de rótulos (``type_0``…) na ordem das linhas."""
    return df[ROTULO].to_numpy()
