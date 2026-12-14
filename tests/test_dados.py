import numpy as np
import pandas as pd
import pytest

from celulas_tsne.dados import (
    COLUNAS,
    GENES,
    ROTULO,
    SchemaError,
    carregar,
    distribuicao_tipos,
    matriz,
    resumo,
    rotulos,
    salvar,
    validar,
)


class TestValidacao:
    def test_dataset_oficial(self, df):
        assert df.shape == (1200, 51)
        assert list(df.columns) == list(COLUNAS)
        assert df[ROTULO].nunique() == 5

    def test_coluna_ausente(self, df):
        with pytest.raises(SchemaError, match="ausentes"):
            validar(df.drop(columns=["gene_7"]))

    def test_coluna_extra(self, df):
        with pytest.raises(SchemaError, match="inesperadas"):
            validar(df.assign(extra=1))

    def test_valor_ausente(self, df):
        estragado = df.copy()
        estragado.loc[0, "gene_1"] = None
        with pytest.raises(SchemaError, match="ausentes"):
            validar(estragado)

    def test_rotulo_vazio(self, df):
        estragado = df.copy()
        estragado.loc[0, ROTULO] = "  "
        with pytest.raises(SchemaError, match="sem rótulo"):
            validar(estragado)

    def test_um_unico_tipo(self, df):
        estragado = df.copy()
        estragado[ROTULO] = "type_0"
        with pytest.raises(SchemaError, match="dois grupos"):
            validar(estragado)

    def test_poucas_celulas(self, df):
        with pytest.raises(SchemaError, match="50 células"):
            validar(df.head(10))

    def test_arquivo_inexistente(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            carregar(tmp_path / "nao.csv")


class TestUtilidades:
    def test_matriz_e_rotulos(self, df):
        X = matriz(df)
        y = rotulos(df)
        assert X.shape == (1200, 50)
        assert y.shape == (1200,)
        assert X.dtype == float
        np.testing.assert_array_equal(X[0], df.loc[0, list(GENES)].to_numpy(dtype=float))

    def test_resumo_por_gene(self, df):
        tabela = resumo(df)
        assert len(tabela) == 50
        assert {"mean", "std", "min", "max", "variancia"} <= set(tabela.columns)
        assert (tabela["variancia"] >= 0).all()

    def test_distribuicao_soma_um(self, df):
        tabela = distribuicao_tipos(df)
        assert len(tabela) == 5
        assert tabela["proporcao"].sum() == pytest.approx(1.0)
        assert tabela["n"].sum() == 1200

    def test_salvar_e_recarregar(self, df, tmp_path):
        caminho = salvar(df, tmp_path / "sub" / "celulas.csv")
        pd.testing.assert_frame_equal(carregar(caminho), df)
