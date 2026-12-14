from pathlib import Path

import numpy as np
import pytest

from celulas_tsne.cli import executar, main
from celulas_tsne.dados import GENES, ROTULO
from celulas_tsne.marcadores import genes_marcadores, media_por_tipo

RAIZ = Path(__file__).resolve().parents[1]
DADOS = RAIZ / "data" / "celulas.csv"


class TestMarcadores:
    def test_media_por_tipo(self, df):
        tabela = media_por_tipo(df)
        assert tabela.shape == (5, 50)
        assert list(tabela.columns) == list(GENES)
        assert np.isfinite(tabela.to_numpy()).all()
        # z-score por gene: a média global (ponderada pelo tamanho de cada tipo) é ~0
        pesos = df[ROTULO].value_counts(normalize=True).reindex(tabela.index).to_numpy()
        assert np.allclose((tabela.to_numpy() * pesos[:, None]).sum(axis=0), 0, atol=1e-9)

    def test_marcadores(self, df):
        tabela = genes_marcadores(df, top=3)
        assert len(tabela) == 15
        assert set(tabela[ROTULO]) == set(df[ROTULO])
        assert tabela.groupby(ROTULO)["posicao"].max().eq(3).all()
        # o primeiro marcador é sempre o mais alto do tipo
        assert (tabela[tabela["posicao"] == 1]["media_padronizada"] > 0).all()


@pytest.fixture(scope="module")
def rodada(tmp_path_factory):
    raiz = tmp_path_factory.mktemp("projeto")
    resumo = executar(raiz=raiz, dados=DADOS, figuras=False)
    return raiz, resumo


class TestPipeline:
    def test_gera_relatorio_e_csvs(self, rodada):
        _, resumo = rodada
        assert Path(resumo["relatorio"]).exists()
        assert Path(resumo["varredura"]).exists()
        assert Path(resumo["estabilidade"]).exists()
        assert Path(resumo["marcadores"]).exists()

    def test_metricas_do_resumo(self, rodada):
        _, resumo = rodada
        m = resumo["metricas_padrao"]
        assert resumo["n"] == 1200
        assert m["acuracia_knn"] > 0.9
        assert m["ari_kmeans"] > 0.8
        assert resumo["metricas_pca"]["acuracia_knn"] < m["acuracia_knn"]
        assert resumo["melhor_perplexity"] in {5, 10, 15, 20, 30, 40, 50}

    def test_relatorio_tem_secoes(self, rodada):
        _, resumo = rodada
        texto = Path(resumo["relatorio"]).read_text(encoding="utf-8")
        for secao in (
            "## Resumo",
            "## Método",
            "## Varredura de perplexity",
            "## Comparação com o baseline linear",
            "## Estabilidade entre sementes",
            "## Genes marcadores",
            "## Limitações",
        ):
            assert secao in texto

    def test_dataset_ausente(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            executar(raiz=tmp_path, figuras=False)


class TestCli:
    def test_main_imprime_resumo(self, tmp_path, capsys):
        codigo = main(["--raiz", str(tmp_path), "--dados", str(DADOS), "--sem-figuras"])
        saida = capsys.readouterr().out
        assert codigo == 0
        assert "silhueta=" in saida
        assert "relatório:" in saida

    def test_main_com_perplexidades_customizadas(self, tmp_path, capsys):
        codigo = main(
            [
                "--raiz",
                str(tmp_path),
                "--dados",
                str(DADOS),
                "--perplexidades",
                "10,20",
                "--sem-figuras",
            ]
        )
        assert codigo == 0
        linhas = (
            (tmp_path / "reports" / "metricas_perplexity.csv")
            .read_text(encoding="utf-8")
            .strip()
            .splitlines()
        )
        assert len(linhas) == 3  # cabeçalho + 2 perplexities

    def test_main_com_arquivo_invalido(self, tmp_path, capsys):
        assert main(["--raiz", str(tmp_path), "--dados", "nao_existe.csv"]) == 2
        assert "erro" in capsys.readouterr().out

    def test_versao(self, capsys):
        assert main(["--version"]) == 0
        assert "0.1.0" in capsys.readouterr().out
