# Auditoria da resolução oficial (t-SNE)

Commit auditado:
[`2eed537`](https://github.com/rocketseat-education/Desenvolvimento-de-IA/commit/2eed537584887a12185cac94c1f6d45f62ff1dee)
— `ia-para-produtos-desafio-tsne/tsne-desafio.ipynb` + `datasets/synthetic_cell_data.csv`.

A auditoria foi feita com script (`json.load` do `.ipynb`, contagem de células, saídas e
ocorrências de termos), não por leitura superficial.

## O que o notebook oficial contém

| Medida | Valor |
| --- | ---: |
| Células totais / de código | 35 / 26 |
| Células de código **com saída** | 14 (12 sem saída — nunca executadas ou limpas) |
| Referências a `df_cosmeticos` (variável inexistente) | **5** |
| `n_iter` (parâmetro removido no sklearn ≥ 1.7) | 1 |
| `max_iter` (nome atual) | 0 |
| Métricas (silhouette, trustworthiness, ARI, CH, DB) | **0** |
| Perplexities testadas | 49 (`range(2, 51)`) |
| Gráficos Plotly / Matplotlib+Seaborn | 6 / 2 |
| Seção de conclusão | ausente |

## Evidências dos problemas

1. **Células quebradas.** `df_cosmeticos` aparece 5 vezes, mas o dataset carregado é
   `synthetic_cell_data.csv` em `df`. Essas células vêm do desafio anterior (cosméticos) e
   falham com `NameError`.
2. **API obsoleta.** O laço usa `TSNE(..., n_iter=250)`; o parâmetro foi renomeado para
   `max_iter` e removido nas versões atuais — o notebook não roda em ambiente novo.
3. **Nenhuma métrica.** A única "avaliação" é visual: animação de scatter por perplexity.
   Não há como dizer qual perplexity é melhor, nem se o embedding preserva vizinhança.
4. **EDA frágil.** `sns.pairplot(df_eda)` com 51 colunas numéricas gera 2.601 painéis
   (figura 2000×2000) — custo alto, leitura inviável.
5. **Sem conclusão.** O notebook termina nos gráficos animados.

## Comparação de recursos

| Recurso | Oficial | Este projeto |
| --- | --- | --- |
| Validação de schema (colunas, nulos, rótulos) | não | **sim** (`dados.validar`) |
| t-SNE 2D | sim | sim |
| t-SNE 3D | sim (Plotly interativo) | sim (matplotlib estático) |
| Varredura de perplexity | 49 valores, sem métrica | 7 valores (**configurável** com `--perplexidades`) × 5 métricas |
| Trustworthiness / preservação de vizinhança | não | **sim** |
| Silhueta do embedding | não | **sim** |
| Acurácia kNN (5 dobras) | não | **sim** |
| ARI de KMeans vs. rótulos | não | **sim** |
| Baseline linear (PCA) | não | **sim** (2 componentes, mesmas métricas) |
| Estabilidade entre sementes | não | **sim** (3 sementes) |
| Comparação de inicialização (`pca` vs `random`) | não | **sim** (ARI + Procrustes) |
| Genes marcadores por tipo | não | **sim** (média padronizada) |
| Relatório gerado | não | **sim** (`reports/relatorio.md`) |
| CSVs de resultados | não | **sim** (4 arquivos) |
| Testes automatizados | não | **39** |
| CI (3 versões de Python) | não | **sim** |
| Empacotamento instalável | Pipfile apenas | `pyproject.toml` + pacote `celulas_tsne` |
| Reprodutibilidade | não declarada | **verificada**: duas execuções geram CSV byte a byte idêntico |

## Números que sustentam a entrega

| Abordagem | Silhueta | kNN | ARI |
| --- | ---: | ---: | ---: |
| t-SNE (p=30) | 0,542 | 0,968 | 0,913 |
| PCA 2 comp. (baseline) | 0,148 | 0,639 | 0,412 |

- Varredura: kNN entre 0,950 (p=5) e 0,974 (p=50); trustworthiness 0,891 → 0,924.
- `init="pca"`: ARI 1,0 e Procrustes ~0 entre sementes (determinístico).
  `init="random"`: ARI 0,95–0,96, Procrustes 0,45–0,60 (grupos estáveis, desenho não).
- Duas execuções da pipeline: `reports/metricas_perplexity.csv` idêntico (sha256
  `5b9dd930…`).

## Onde a oficial ainda ganha

- **Interatividade**: animações Plotly por perplexity e scatter 3D navegável; as nossas figuras
  são PNG estáticas.
- **Densidade da varredura**: 49 valores por padrão; a nossa usa 7 (com métricas) e aceita
  `--perplexidades 2,3,4,...,50` quando se quer a varredura densa.

Nenhum dos dois muda a conclusão: os cinco tipos se separam, e a escolha de perplexity entre 15 e
50 é estável.

## Veredito

O projeto é **mais completo e mais rigoroso** que a resolução proposta: entrega métricas
objetivas, baseline, estabilidade, genes marcadores, relatório, testes e CI — coisas que o
notebook oficial não tem. As duas vantagens oficiais são estéticas (interatividade) ou de custo
(varredura densa sem avaliação), e a primeira pode ser adicionada sem mudar a análise.
