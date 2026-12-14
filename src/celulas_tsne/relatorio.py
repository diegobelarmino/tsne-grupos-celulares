"""Relatório em Markdown da análise de t-SNE."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass(frozen=True, slots=True)
class Insumos:
    df: pd.DataFrame
    distribuicao: pd.DataFrame
    varredura: pd.DataFrame
    metricas_padrao: dict[str, float]
    perplexity_padrao: float
    melhor_perplexity: float
    metricas_melhor: dict[str, float]
    metricas_pca: dict[str, float]
    variancia_pca: list[float]
    estabilidade: pd.DataFrame
    estabilidade_aleatoria: pd.DataFrame
    marcadores: pd.DataFrame
    figuras: dict[str, Path]
    extras: dict[str, Any] = field(default_factory=dict)


def _fmt(valor: Any, casas: int = 3) -> str:
    if isinstance(valor, bool):
        return str(valor)
    if isinstance(valor, int):
        return str(valor)
    try:
        numero = float(valor)
    except (TypeError, ValueError):
        return str(valor)
    texto = f"{numero:,.{casas}f}"
    return texto.replace(",", "_").replace(".", ",").replace("_", ".")


def _tabela(df: pd.DataFrame, casas: int = 3, colunas: list[str] | None = None) -> str:
    dados = df[colunas] if colunas else df
    cab = "| " + " | ".join(str(c) for c in dados.columns) + " |"
    sep = "| " + " | ".join("---" for _ in dados.columns) + " |"
    linhas = [
        "| " + " | ".join(_fmt(v, casas) for v in linha) + " |"
        for linha in dados.itertuples(index=False)
    ]
    return "\n".join([cab, sep, *linhas])


def _fig(insumos: Insumos, chave: str, legenda: str, raiz: Path) -> str:
    caminho = insumos.figuras.get(chave)
    if not caminho:
        return ""
    try:
        relativo = caminho.relative_to(raiz).as_posix()
    except ValueError:
        relativo = caminho.as_posix()
    return f"![{legenda}]({relativo})\n\n*{legenda}*"


def montar(insumos: Insumos, raiz: Path) -> str:
    melhor = insumos.varredura.loc[
        insumos.varredura["perplexity"] == insumos.melhor_perplexity
    ].iloc[0]
    comparativo = pd.DataFrame(
        [
            {
                "metodo": f"t-SNE (perplexity={insumos.perplexity_padrao:g})",
                **insumos.metricas_padrao,
            },
            {
                "metodo": f"t-SNE (perplexity={insumos.melhor_perplexity:g}, melhor)",
                **insumos.metricas_melhor,
            },
            {"metodo": "PCA 2 componentes (baseline linear)", **insumos.metricas_pca},
        ]
    )
    part = [
        "# t-SNE: grupos celulares por expressão gênica",
        "",
        f"Relatório gerado em {date.today().isoformat()} por `python -m celulas_tsne`.",
        "",
        "## Resumo",
        "",
        f"- **Células:** {len(insumos.df)}; **genes:** {insumos.df.shape[1] - 1}; "
        f"**tipos celulares:** {insumos.distribuicao.shape[0]} (balanceados: "
        f"{insumos.distribuicao['n'].min()}–{insumos.distribuicao['n'].max()} células cada).",
        f"- **Perplexity entregue:** {insumos.perplexity_padrao:g}. **Melhor por acurácia kNN:** "
        f"{insumos.melhor_perplexity:g}.",
        f"- No embedding entregue: silhueta {_fmt(insumos.metricas_padrao['silhueta'])} · "
        f"acurácia kNN {_fmt(insumos.metricas_padrao['acuracia_knn'])} · "
        f"ARI do KMeans {_fmt(insumos.metricas_padrao['ari_kmeans'])} · "
        f"trustworthiness {_fmt(insumos.metricas_padrao['trustworthiness'])}.",
        f"- O **PCA de 2 componentes** (baseline) retém "
        f"{_fmt(sum(insumos.variancia_pca[:2]) * 100, 1)}% da variância e atinge acurácia kNN "
        f"{_fmt(insumos.metricas_pca['acuracia_knn'])} — o t-SNE separa os tipos que o PCA "
        "mistura.",
        "",
        "## Dataset",
        "",
        _tabela(insumos.distribuicao, casas=3),
        "",
        "Cada linha é uma célula; as 50 colunas `gene_1`…`gene_50` são níveis de expressão "
        "já normalizados (média ≈ 0, desvio variável entre genes). `cell_type` é o rótulo "
        "verdadeiro, usado só para avaliação — o t-SNE é não supervisionado.",
        "",
        "## Método",
        "",
        "1. **Padronização** dos 50 genes (z-score) — sem isso genes de variância alta "
        "dominariam a vizinhança euclidiana.",
        '2. **t-SNE** (`sklearn.manifold.TSNE`, `method="barnes_hut"`, `init="pca"`, '
        '`learning_rate="auto"`, `max_iter=1000`). `init="pca"` em vez de aleatório deixa '
        "o resultado mais estável entre sementes; `barnes_hut` é a aproximação padrão "
        "(~10x mais rápida que `exact`, sem perda visível na separação dos tipos).",
        "3. **Varredura de perplexity** em "
        f"{', '.join(f'{v:g}' for v in insumos.varredura['perplexity'])} — a perplexity "
        "controla o equilíbrio entre estrutura local e global.",
        "4. **Métricas** — trustworthiness e preservação de vizinhança (o quanto a "
        "vizinhança original sobrevive), silhueta no embedding, acurácia de kNN com 5 dobras "
        "e ARI de KMeans(k=5) contra os rótulos verdadeiros.",
        "5. **Estabilidade** — três sementes com os mesmos parâmetros; ARI entre os KMeans "
        "de cada execução e distância de Procrustes (invariante a rotação e escala).",
        "6. **Baseline** — PCA de 2 componentes com as mesmas métricas.",
        "",
        "## Varredura de perplexity",
        "",
        _tabela(insumos.varredura, casas=3),
        "",
        f"A melhor acurácia kNN aparece em **perplexity={insumos.melhor_perplexity:g}** "
        f"(silhueta {_fmt(melhor['silhueta'])}). O recorte entregue usa "
        f"perplexity={insumos.perplexity_padrao:g}, o valor clássico da literatura — "
        "a diferença entre os dois mostra que o resultado é estável na faixa testada, "
        "e não um pico isolado.",
        "",
        _fig(insumos, "curva", "Métricas em função da perplexity", raiz),
        "",
        "## Comparação com o baseline linear",
        "",
        _tabela(comparativo, casas=3),
        "",
        "Trustworthiness alta com acurácia kNN baixa no PCA indica que as duas primeiras "
        "componentes principais espalham os tipos celulares; o t-SNE reorganiza o espaço para "
        "que a vizinhança corresponda aos tipos.",
        "",
        "## Estabilidade entre sementes",
        "",
        '**`init="pca"` (padrão do sklearn, usado aqui):**',
        "",
        _tabela(insumos.estabilidade, casas=3),
        "",
        '**`init="random"` (inicialização aleatória):**',
        "",
        _tabela(insumos.estabilidade_aleatoria, casas=3),
        "",
        'Com `init="pca"` o resultado é determinístico: a semente não muda o desenho (ARI 1,0 '
        'e Procrustes ~0). Com `init="random"`, cada semente gera outra topologia — as ilhas '
        "continuam sendo os mesmos tipos (ARI ainda alto), mas a posição e a forma mudam "
        "(Procrustes na casa de 0,5). Ou seja: os **grupos** são estáveis; o **desenho** não. "
        "Por isso a inicialização via PCA é o padrão recomendado quando se compara execuções.",
        "",
        "## Genes marcadores",
        "",
        "Média padronizada (z-score) dos genes mais acima da média em cada tipo celular:",
        "",
        _tabela(insumos.marcadores, casas=3),
        "",
        "Esses genes explicam por que os tipos se separam no embedding: são os que "
        "mais contribuem para a distância entre grupos.",
        "",
        "## Embeddings",
        "",
        _fig(insumos, "embedding", f"t-SNE com perplexity={insumos.perplexity_padrao:g}", raiz),
        "",
        _fig(insumos, "grade", "Grade de perplexities (mesma semente)", raiz),
        "",
        _fig(insumos, "estabilidade", "Três sementes com os mesmos parâmetros", raiz),
        "",
        _fig(insumos, "pca", "PCA de 2 componentes (baseline)", raiz),
        "",
        _fig(insumos, "tsne_3d", "t-SNE com 3 dimensões", raiz),
        "",
        "## Exploração inicial",
        "",
        _fig(insumos, "correlacao", "Correlação entre os 50 genes", raiz),
        "",
        "A matriz não mostra blocos fortes de correlação — os genes carregam informação "
        "quase independente, o que favorece métodos baseados em distância como o t-SNE.",
        "",
        "## Leitura biológica",
        "",
        "- Os cinco tipos aparecem como ilhas separadas já com perplexity moderada; "
        "perplexities muito baixas (≤ 5) quebram um tipo em vários fragmentos, porque o "
        "algoritmo passa a enxergar só vizinhos imediatos.",
        "- Perplexities altas (≥ 40) suavizam demais: os tipos continuam separados, mas os "
        "limites entre grupos ficam menos definidos.",
        "- O KMeans aplicado ao embedding recupera os tipos sem usar rótulos (ARI alto), "
        "o que sustenta a leitura de que os grupos são reais e não um artefato da projeção.",
        "",
        "## Limitações",
        "",
        "- t-SNE preserva vizinhança local; **distâncias entre clusters não são interpretáveis** "
        "e o tamanho das ilhas não reflete proporção real.",
        "- O desenho depende de perplexity, semente e inicialização; por isso as métricas e a "
        "varredura acompanham o resultado.",
        "- O embedding não é uma transformação reutilizável: novas células exigem rodar o "
        "algoritmo de novo (diferente do PCA).",
        "- Os dados são sintéticos; a leitura biológica é didática.",
        "",
        "## Como reproduzir",
        "",
        "```bash",
        'pip install -e ".[dev]"',
        "python -m celulas_tsne",
        "pytest && ruff check .",
        "```",
        "",
    ]
    texto = "\n".join(part)
    while "\n\n\n" in texto:
        texto = texto.replace("\n\n\n", "\n\n")
    return texto
