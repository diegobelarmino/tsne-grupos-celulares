"""Pipeline completa: dados → padronização → t-SNE → métricas → figuras → relatório."""

from __future__ import annotations

import argparse
from pathlib import Path

from . import __version__
from .avaliacao import (
    estabilidade_entre_sementes,
    metricas,
    tabela_perplexidades,
)
from .dados import carregar, distribuicao_tipos, matriz, resumo, rotulos
from .embedding import (
    PERPLEXIDADE_PADRAO,
    PERPLEXIDADES,
    SEMENTES,
    estabilidade,
    rodar_tsne,
    varrer_perplexidades,
)
from .graficos import (
    correlacao_genes,
    curva_perplexidade,
    embedding_por_tipo,
    grade_perplexidades,
    pca_baseline,
    tsne_3d,
)
from .graficos import estabilidade as figura_estabilidade
from .marcadores import genes_marcadores
from .preparo import padronizar, reduzir_pca
from .relatorio import Insumos, montar


def executar(
    dados: str | Path | None = None,
    raiz: str | Path = ".",
    perplexity_padrao: float = PERPLEXIDADE_PADRAO,
    perplexidades: tuple[float, ...] = PERPLEXIDADES,
    sementes: tuple[int, ...] = SEMENTES,
    figuras: bool = True,
) -> dict[str, object]:
    """Roda a análise inteira e devolve um resumo com os caminhos gerados."""
    raiz = Path(raiz)
    reports = raiz / "reports"
    pasta_figuras = reports / "figuras"

    caminho = Path(dados) if dados else raiz / "data" / "celulas.csv"
    df = carregar(caminho)
    X = padronizar(matriz(df))
    y = rotulos(df)

    tabela_resumo = resumo(df)
    tabela_distribuicao = distribuicao_tipos(df)

    # Baseline linear.
    coords_pca, variancia_pca = reduzir_pca(X, 2)
    metricas_pca = metricas(X, coords_pca, y)

    # Varredura de perplexity.
    embeddings = varrer_perplexidades(X, perplexidades, semente=42)
    varredura = tabela_perplexidades(X, embeddings, y)
    melhor_perplexity = float(varredura.loc[varredura["acuracia_knn"].idxmax(), "perplexity"])
    metricas_melhor = metricas(X, embeddings[melhor_perplexity], y)

    # Embedding entregue (perplexity clássica) + 3D.
    if perplexity_padrao in embeddings:
        coords_padrao = embeddings[perplexity_padrao]
    else:
        coords_padrao = rodar_tsne(X, perplexity=perplexity_padrao, semente=42)
    metricas_padrao = metricas(X, coords_padrao, y)
    coords_3d = rodar_tsne(X, perplexity=perplexity_padrao, semente=42, n_componentes=3)

    # Estabilidade.
    embeddings_sementes = estabilidade(X, sementes, perplexity=perplexity_padrao)
    tabela_estabilidade = estabilidade_entre_sementes(embeddings_sementes, y)
    embeddings_aleatorio = estabilidade(X, sementes, perplexity=perplexity_padrao, init="random")
    tabela_aleatoria = estabilidade_entre_sementes(embeddings_aleatorio, y)

    marcadores = genes_marcadores(df, top=5)

    arquivos: dict[str, Path] = {}
    if figuras:
        arquivos = {
            "correlacao": correlacao_genes(df, pasta_figuras / "correlacao_genes.png"),
            "embedding": embedding_por_tipo(
                coords_padrao,
                y,
                pasta_figuras / "embedding_por_tipo.png",
                f"t-SNE (perplexity={perplexity_padrao:g})",
            ),
            "grade": grade_perplexidades(embeddings, y, pasta_figuras / "grade_perplexidades.png"),
            "curva": curva_perplexidade(varredura, pasta_figuras / "metricas_perplexity.png"),
            "estabilidade": figura_estabilidade(
                embeddings_sementes, y, pasta_figuras / "estabilidade_sementes.png"
            ),
            "pca": pca_baseline(coords_pca, variancia_pca, y, pasta_figuras / "pca_baseline.png"),
            "tsne_3d": tsne_3d(coords_3d, y, pasta_figuras / "tsne_3d.png"),
        }

    insumos = Insumos(
        df=df,
        distribuicao=tabela_distribuicao,
        varredura=varredura,
        metricas_padrao=metricas_padrao,
        perplexity_padrao=perplexity_padrao,
        melhor_perplexity=melhor_perplexity,
        metricas_melhor=metricas_melhor,
        metricas_pca=metricas_pca,
        variancia_pca=variancia_pca.tolist(),
        estabilidade=tabela_estabilidade,
        estabilidade_aleatoria=tabela_aleatoria,
        marcadores=marcadores,
        figuras=arquivos,
        extras={"resumo": tabela_resumo},
    )

    reports.mkdir(parents=True, exist_ok=True)
    caminho_relatorio = reports / "relatorio.md"
    caminho_relatorio.write_text(montar(insumos, raiz), encoding="utf-8")
    varredura.to_csv(reports / "metricas_perplexity.csv", index=False)
    tabela_estabilidade.to_csv(reports / "estabilidade.csv", index=False)
    tabela_aleatoria.to_csv(reports / "estabilidade_init_random.csv", index=False)
    marcadores.to_csv(reports / "genes_marcadores.csv", index=False)

    return {
        "relatorio": caminho_relatorio,
        "varredura": reports / "metricas_perplexity.csv",
        "estabilidade": reports / "estabilidade.csv",
        "marcadores": reports / "genes_marcadores.csv",
        "figuras": arquivos,
        "metricas_padrao": metricas_padrao,
        "metricas_pca": metricas_pca,
        "melhor_perplexity": melhor_perplexity,
        "n": len(df),
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="celulas-tsne",
        description="t-SNE em grupos celulares por expressão gênica (desafio Rocketseat).",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--dados", help="CSV de expressão gênica (padrão: data/celulas.csv).")
    parser.add_argument("--raiz", default=".", help="Diretório do projeto (padrão: atual).")
    parser.add_argument(
        "--perplexity", type=float, default=PERPLEXIDADE_PADRAO, help="Perplexity entregue."
    )
    parser.add_argument(
        "--perplexidades",
        help="Lista separada por vírgula para a varredura (ex.: 2,5,10,20,30,40,50).",
    )
    parser.add_argument("--sem-figuras", action="store_true", help="Não gera as figuras.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as saida:
        return int(saida.code or 0)
    try:
        perplexidades = PERPLEXIDADES
        if args.perplexidades:
            perplexidades = tuple(
                float(valor)
                for valor in args.perplexidades.replace(";", ",").split(",")
                if valor.strip()
            )
        resumo_final = executar(
            dados=args.dados,
            raiz=args.raiz,
            perplexity_padrao=args.perplexity,
            perplexidades=perplexidades,
            figuras=not args.sem_figuras,
        )
    except (ValueError, OSError) as erro:
        print(f"erro: {erro}")
        return 2

    m = resumo_final["metricas_padrao"]
    print(
        f"células: {resumo_final['n']} | perplexity: {args.perplexity:g} | "
        f"melhor: {resumo_final['melhor_perplexity']:g}"
    )
    print(
        f"silhueta={m['silhueta']:.4f} knn={m['acuracia_knn']:.4f} "
        f"ari={m['ari_kmeans']:.4f} trust={m['trustworthiness']:.4f}"
    )
    print(f"relatório: {resumo_final['relatorio']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
