import numpy as np
import pytest

from celulas_tsne.avaliacao import (
    acuracia_knn,
    ari_kmeans,
    confianca,
    estabilidade_entre_sementes,
    metricas,
    preservacao_vizinhanca,
    silhueta,
    tabela_perplexidades,
)
from celulas_tsne.embedding import estabilidade, rodar_tsne, varrer_perplexidades
from celulas_tsne.preparo import padronizar, reduzir_pca


class TestPreparo:
    def test_padronizacao(self, df, padronizado):
        assert padronizado.shape == (1200, 50)
        assert np.allclose(padronizado.mean(axis=0), 0, atol=1e-9)
        assert np.allclose(padronizado.std(axis=0), 1, atol=1e-9)

    def test_padronizar_exige_2d(self):
        with pytest.raises(ValueError):
            padronizar(np.array([1.0, 2.0]))

    def test_pca(self, padronizado):
        coords, variancia = reduzir_pca(padronizado, 2)
        assert coords.shape == (1200, 2)
        assert variancia.shape == (2,)
        assert 0 < variancia.sum() <= 1

    def test_pca_componentes_invalidos(self, padronizado):
        with pytest.raises(ValueError):
            reduzir_pca(padronizado, 0)
        with pytest.raises(ValueError):
            reduzir_pca(padronizado, 500)


class TestEmbedding:
    def test_formato(self, embedding):
        assert embedding.shape == (1200, 2)
        assert np.isfinite(embedding).all()

    def test_deterministico_com_mesma_semente(self, padronizado, embedding):
        novamente = rodar_tsne(padronizado, perplexity=30, semente=42)
        assert np.allclose(embedding, novamente)

    def test_init_pca_ignora_a_semente(self, padronizado, embedding):
        # Com init="pca" e method="barnes_hut" o resultado é determinístico:
        # a semente não altera o desenho.
        outra = rodar_tsne(padronizado, perplexity=30, semente=7)
        assert np.allclose(embedding, outra)

    def test_init_random_muda_com_a_semente(self, padronizado):
        primeira = rodar_tsne(padronizado, perplexity=30, semente=1, init="random")
        segunda = rodar_tsne(padronizado, perplexity=30, semente=2, init="random")
        assert not np.allclose(primeira, segunda)

    def test_perplexity_invalida(self, padronizado):
        with pytest.raises(ValueError):
            rodar_tsne(padronizado, perplexity=0)
        with pytest.raises(ValueError):
            rodar_tsne(padronizado, perplexity=5000)

    def test_varredura(self, padronizado):
        embeddings = varrer_perplexidades(padronizado, [10, 30], semente=42)
        assert set(embeddings) == {10.0, 30.0}
        assert all(coords.shape == (1200, 2) for coords in embeddings.values())

    def test_estabilidade(self, padronizado):
        embeddings = estabilidade(padronizado, [1, 2], perplexity=30)
        assert set(embeddings) == {1, 2}


class TestMetricas:
    def test_intervalos(self, padronizado, embedding, labels):
        resultado = metricas(padronizado, embedding, labels)
        assert 0 <= resultado["trustworthiness"] <= 1
        assert 0 <= resultado["vizinhanca"] <= 1
        assert -1 <= resultado["silhueta"] <= 1
        assert 0 <= resultado["acuracia_knn"] <= 1
        assert -1 <= resultado["ari_kmeans"] <= 1

    def test_tsne_separa_melhor_que_pca(self, padronizado, embedding, labels):
        m_tsne = metricas(padronizado, embedding, labels)
        coords_pca, _ = reduzir_pca(padronizado, 2)
        m_pca = metricas(padronizado, coords_pca, labels)
        assert m_tsne["acuracia_knn"] > m_pca["acuracia_knn"]
        assert m_tsne["silhueta"] > m_pca["silhueta"]

    def test_metricas_individuais(self, padronizado, embedding, labels):
        assert confianca(padronizado, embedding) > 0.8
        # Preservação de vizinhança cai em 2D: com 10 vizinhos, parte deles
        # fica fora da ilha depois da projeção — 0,31 é o valor real da base.
        assert 0.2 < preservacao_vizinhanca(padronizado, embedding) < 0.6
        assert silhueta(embedding, labels) > 0.3
        assert acuracia_knn(embedding, labels) > 0.9
        assert ari_kmeans(embedding, labels) > 0.8

    def test_tamanhos_incompativeis(self, padronizado, embedding, labels):
        with pytest.raises(ValueError):
            metricas(padronizado[:-1], embedding, labels)

    def test_tabela_perplexidades(self, padronizado, labels):
        embeddings = varrer_perplexidades(padronizado, [10, 30], semente=42)
        tabela = tabela_perplexidades(padronizado, embeddings, labels)
        assert list(tabela["perplexity"]) == [10.0, 30.0]
        assert {"trustworthiness", "silhueta", "acuracia_knn", "ari_kmeans"} <= set(tabela.columns)

    def test_estabilidade_entre_sementes(self, padronizado, labels):
        embeddings = estabilidade(padronizado, [1, 2], perplexity=30)
        tabela = estabilidade_entre_sementes(embeddings, labels)
        assert len(tabela) == 1
        assert tabela.loc[0, "ari_entre_sementes"] > 0.5
        assert tabela.loc[0, "procrustes"] >= 0
