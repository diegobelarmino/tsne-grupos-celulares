# t-SNE: grupos celulares por expressão gênica

Relatório gerado em 2026-12-14 por `python -m celulas_tsne`.

## Resumo

- **Células:** 1200; **genes:** 50; **tipos celulares:** 5 (balanceados: 237–242 células cada).
- **Perplexity entregue:** 30. **Melhor por acurácia kNN:** 50.
- No embedding entregue: silhueta 0,542 · acurácia kNN 0,968 · ARI do KMeans 0,913 · trustworthiness 0,918.
- O **PCA de 2 componentes** (baseline) retém 18,3% da variância e atinge acurácia kNN 0,639 — o t-SNE separa os tipos que o PCA mistura.

## Dataset

| cell_type | n | proporcao |
| --- | --- | --- |
| type_0 | 242 | 0,202 |
| type_1 | 240 | 0,200 |
| type_2 | 242 | 0,202 |
| type_3 | 239 | 0,199 |
| type_4 | 237 | 0,198 |

Cada linha é uma célula; as 50 colunas `gene_1`…`gene_50` são níveis de expressão já normalizados (média ≈ 0, desvio variável entre genes). `cell_type` é o rótulo verdadeiro, usado só para avaliação — o t-SNE é não supervisionado.

## Método

1. **Padronização** dos 50 genes (z-score) — sem isso genes de variância alta dominariam a vizinhança euclidiana.
2. **t-SNE** (`sklearn.manifold.TSNE`, `method="barnes_hut"`, `init="pca"`, `learning_rate="auto"`, `max_iter=1000`). `init="pca"` em vez de aleatório deixa o resultado mais estável entre sementes; `barnes_hut` é a aproximação padrão (~10x mais rápida que `exact`, sem perda visível na separação dos tipos).
3. **Varredura de perplexity** em 5, 10, 15, 20, 30, 40, 50 — a perplexity controla o equilíbrio entre estrutura local e global.
4. **Métricas** — trustworthiness e preservação de vizinhança (o quanto a vizinhança original sobrevive), silhueta no embedding, acurácia de kNN com 5 dobras e ARI de KMeans(k=5) contra os rótulos verdadeiros.
5. **Estabilidade** — três sementes com os mesmos parâmetros; ARI entre os KMeans de cada execução e distância de Procrustes (invariante a rotação e escala).
6. **Baseline** — PCA de 2 componentes com as mesmas métricas.

## Varredura de perplexity

| perplexity | trustworthiness | vizinhanca | silhueta | acuracia_knn | ari_kmeans |
| --- | --- | --- | --- | --- | --- |
| 5,000 | 0,891 | 0,285 | 0,456 | 0,950 | 0,878 |
| 10,000 | 0,908 | 0,309 | 0,508 | 0,958 | 0,898 |
| 15,000 | 0,913 | 0,316 | 0,521 | 0,964 | 0,915 |
| 20,000 | 0,917 | 0,322 | 0,534 | 0,966 | 0,911 |
| 30,000 | 0,918 | 0,318 | 0,542 | 0,968 | 0,913 |
| 40,000 | 0,924 | 0,319 | 0,529 | 0,970 | 0,925 |
| 50,000 | 0,921 | 0,314 | 0,523 | 0,974 | 0,925 |

A melhor acurácia kNN aparece em **perplexity=50** (silhueta 0,523). O recorte entregue usa perplexity=30, o valor clássico da literatura — a diferença entre os dois mostra que o resultado é estável na faixa testada, e não um pico isolado.

![Métricas em função da perplexity](reports/figuras/metricas_perplexity.png)

*Métricas em função da perplexity*

## Comparação com o baseline linear

| metodo | trustworthiness | vizinhanca | silhueta | acuracia_knn | ari_kmeans |
| --- | --- | --- | --- | --- | --- |
| t-SNE (perplexity=30) | 0,918 | 0,318 | 0,542 | 0,968 | 0,913 |
| t-SNE (perplexity=50, melhor) | 0,921 | 0,314 | 0,523 | 0,974 | 0,925 |
| PCA 2 componentes (baseline linear) | 0,738 | 0,058 | 0,148 | 0,639 | 0,412 |

Trustworthiness alta com acurácia kNN baixa no PCA indica que as duas primeiras componentes principais espalham os tipos celulares; o t-SNE reorganiza o espaço para que a vizinhança corresponda aos tipos.

## Estabilidade entre sementes

**`init="pca"` (padrão do sklearn, usado aqui):**

| semente_a | semente_b | ari_entre_sementes | procrustes |
| --- | --- | --- | --- |
| 0 | 1 | 1,000 | 0,000 |
| 0 | 2 | 1,000 | 0,000 |
| 1 | 2 | 1,000 | 0,000 |

**`init="random"` (inicialização aleatória):**

| semente_a | semente_b | ari_entre_sementes | procrustes |
| --- | --- | --- | --- |
| 0 | 1 | 0,951 | 0,454 |
| 0 | 2 | 0,965 | 0,601 |
| 1 | 2 | 0,961 | 0,516 |

Com `init="pca"` o resultado é determinístico: a semente não muda o desenho (ARI 1,0 e Procrustes ~0). Com `init="random"`, cada semente gera outra topologia — as ilhas continuam sendo os mesmos tipos (ARI ainda alto), mas a posição e a forma mudam (Procrustes na casa de 0,5). Ou seja: os **grupos** são estáveis; o **desenho** não. Por isso a inicialização via PCA é o padrão recomendado quando se compara execuções.

## Genes marcadores

Média padronizada (z-score) dos genes mais acima da média em cada tipo celular:

| cell_type | posicao | gene | media_padronizada |
| --- | --- | --- | --- |
| type_0 | 1 | gene_38 | 0,696 |
| type_0 | 2 | gene_48 | 0,672 |
| type_0 | 3 | gene_6 | 0,648 |
| type_0 | 4 | gene_8 | 0,624 |
| type_0 | 5 | gene_14 | 0,561 |
| type_1 | 1 | gene_17 | 0,962 |
| type_1 | 2 | gene_36 | 0,899 |
| type_1 | 3 | gene_22 | 0,869 |
| type_1 | 4 | gene_38 | 0,828 |
| type_1 | 5 | gene_21 | 0,665 |
| type_2 | 1 | gene_43 | 1,004 |
| type_2 | 2 | gene_18 | 0,936 |
| type_2 | 3 | gene_30 | 0,884 |
| type_2 | 4 | gene_21 | 0,564 |
| type_2 | 5 | gene_31 | 0,508 |
| type_3 | 1 | gene_19 | 0,938 |
| type_3 | 2 | gene_16 | 0,872 |
| type_3 | 3 | gene_44 | 0,799 |
| type_3 | 4 | gene_6 | 0,637 |
| type_3 | 5 | gene_1 | 0,475 |
| type_4 | 1 | gene_20 | 0,841 |
| type_4 | 2 | gene_14 | 0,709 |
| type_4 | 3 | gene_28 | 0,599 |
| type_4 | 4 | gene_50 | 0,546 |
| type_4 | 5 | gene_5 | 0,520 |

Esses genes explicam por que os tipos se separam no embedding: são os que mais contribuem para a distância entre grupos.

## Embeddings

![t-SNE com perplexity=30](reports/figuras/embedding_por_tipo.png)

*t-SNE com perplexity=30*

![Grade de perplexities (mesma semente)](reports/figuras/grade_perplexidades.png)

*Grade de perplexities (mesma semente)*

![Três sementes com os mesmos parâmetros](reports/figuras/estabilidade_sementes.png)

*Três sementes com os mesmos parâmetros*

![PCA de 2 componentes (baseline)](reports/figuras/pca_baseline.png)

*PCA de 2 componentes (baseline)*

![t-SNE com 3 dimensões](reports/figuras/tsne_3d.png)

*t-SNE com 3 dimensões*

## Exploração inicial

![Correlação entre os 50 genes](reports/figuras/correlacao_genes.png)

*Correlação entre os 50 genes*

A matriz não mostra blocos fortes de correlação — os genes carregam informação quase independente, o que favorece métodos baseados em distância como o t-SNE.

## Leitura biológica

- Os cinco tipos aparecem como ilhas separadas já com perplexity moderada; perplexities muito baixas (≤ 5) quebram um tipo em vários fragmentos, porque o algoritmo passa a enxergar só vizinhos imediatos.
- Perplexities altas (≥ 40) suavizam demais: os tipos continuam separados, mas os limites entre grupos ficam menos definidos.
- O KMeans aplicado ao embedding recupera os tipos sem usar rótulos (ARI alto), o que sustenta a leitura de que os grupos são reais e não um artefato da projeção.

## Limitações

- t-SNE preserva vizinhança local; **distâncias entre clusters não são interpretáveis** e o tamanho das ilhas não reflete proporção real.
- O desenho depende de perplexity, semente e inicialização; por isso as métricas e a varredura acompanham o resultado.
- O embedding não é uma transformação reutilizável: novas células exigem rodar o algoritmo de novo (diferente do PCA).
- Os dados são sintéticos; a leitura biológica é didática.

## Como reproduzir

```bash
pip install -e ".[dev]"
python -m celulas_tsne
pytest && ruff check .
```
