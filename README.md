# t-SNE: grupos celulares por expressão gênica

[![CI](https://github.com/diegobelarmino/tsne-grupos-celulares/actions/workflows/ci.yml/badge.svg)](https://github.com/diegobelarmino/tsne-grupos-celulares/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Pipeline completa de visualização não supervisionada de **1.200 células × 50 genes** com t-SNE:
varredura de perplexity com métricas objetivas, estabilidade entre sementes/inicializações,
baseline PCA, genes marcadores e relatório gerado automaticamente.

Desafio "Visualização de Grupos Celulares por Expressão Gênica" da formação de Machine Learning
da [Rocketseat](https://app.rocketseat.com.br/projects/desenvolvimento-de-ia-t-sne).
Auditoria da resolução oficial, com evidências, em
[`docs/auditoria-oficial.md`](docs/auditoria-oficial.md).

## O achado principal

O t-SNE separa os cinco tipos celulares — e o **baseline PCA não**:

| Abordagem | Silhueta | Acurácia kNN (5 dobras) | ARI do KMeans |
| --- | ---: | ---: | ---: |
| **t-SNE** (perplexity = 30) | **0,542** | **0,968** | **0,913** |
| t-SNE (perplexity = 50, melhor kNN) | 0,523 | 0,974 | 0,925 |
| PCA, 2 componentes (baseline) | 0,148 | 0,639 | 0,412 |

O PCA de 2 componentes retém apenas **18,3% da variância** e mistura os tipos (kNN 0,64). O
t-SNE reorganiza o espaço para que vizinhança corresponda a tipo celular (kNN 0,97) — e o ARI de
0,91 mostra que um **KMeans não supervisionado** no embedding recupera os rótulos verdadeiros.

## O que mais a análise mostra

**Perplexity.** A varredura de 5 a 50 é estável: kNN entre 0,950 e 0,974, trustworthiness entre
0,891 e 0,924. Perplexity baixa (5) fragmenta os tipos; alta (50) suaviza os limites.

| perplexity | trustworthiness | silhueta | kNN | ARI |
| ---: | ---: | ---: | ---: | ---: |
| 5 | 0,891 | 0,456 | 0,950 | 0,878 |
| 15 | 0,913 | 0,521 | 0,964 | 0,915 |
| 30 | 0,918 | 0,542 | 0,968 | 0,913 |
| 40 | 0,924 | 0,529 | 0,970 | 0,925 |
| 50 | 0,921 | 0,523 | 0,974 | 0,925 |

**Estabilidade.** Com `init="pca"` (padrão do sklearn e usado aqui), as três sementes produzem o
**mesmo** embedding: ARI 1,0 e Procrustes ~0. Com `init="random"`, as ilhas continuam sendo os
mesmos tipos (ARI 0,95–0,96), mas o desenho muda de posição e forma (Procrustes 0,45–0,60).
Conclusão: os grupos são estáveis, a geometria não — e por isso `init="pca"` é o padrão quando se
compara execuções.

## Dataset

`data/celulas.csv` — 1.200 células, 50 genes (`gene_1`…`gene_50`) e `cell_type`:

| Tipo | Células |
| --- | ---: |
| type_0 | 242 |
| type_1 | 240 |
| type_2 | 242 |
| type_3 | 239 |
| type_4 | 237 |

Fonte: [`rocketseat-education/Desenvolvimento-de-IA`](https://github.com/rocketseat-education/Desenvolvimento-de-IA/tree/HEAD/ia-para-produtos-desafio-tsne).
Os rótulos são usados **apenas na avaliação**; o t-SNE é não supervisionado.

## Método

1. **Padronização** dos 50 genes (z-score).
2. **t-SNE** (`sklearn.manifold.TSNE`, `method="barnes_hut"`, `init="pca"`,
   `learning_rate="auto"`, `max_iter=1000`).
3. **Varredura de perplexity** (5, 10, 15, 20, 30, 40, 50) com métricas em cada valor.
4. **Métricas**:
   - *trustworthiness* — vizinhos no embedding que eram vizinhos no espaço original;
   - *preservação de vizinhança* — fração dos 10 vizinhos que permanecem vizinhos;
   - *silhueta* — separação dos tipos no embedding;
   - *acurácia kNN* — classificador 5-NN com 5 dobras sobre o embedding;
   - *ARI de KMeans(k=5)* — descoberta não supervisionada vs. rótulos verdadeiros.
5. **Estabilidade** — 3 sementes × 2 inicializações (`pca` e `random`), com ARI entre execuções
   e distância de Procrustes (invariante a rotação/escala).
6. **Baseline PCA** — 2 componentes principais com as mesmas métricas.

## Genes marcadores

Média padronizada dos genes mais acima da média em cada tipo:

| Tipo | Genes (top 3) |
| --- | --- |
| type_0 | `gene_38` (0,70), `gene_48` (0,67), `gene_6` (0,65) |
| type_1 | `gene_17` (0,96), `gene_36` (0,90), `gene_22` (0,87) |
| type_2 | `gene_43` (1,00), `gene_18` (0,94), `gene_30` (0,88) |
| type_3 | `gene_19` (0,94), `gene_16` (0,87), `gene_44` (0,80) |
| type_4 | `gene_20` (0,84), `gene_14` (0,71), `gene_28` (0,60) |

## Figuras

### Embedding entregue (perplexity = 30)

![t-SNE](reports/figuras/embedding_por_tipo.png)

### Grade de perplexities

![Grade](reports/figuras/grade_perplexidades.png)

### Métricas por perplexity

![Métricas](reports/figuras/metricas_perplexity.png)

### Estabilidade entre sementes (init=pca)

![Estabilidade](reports/figuras/estabilidade_sementes.png)

### PCA (baseline linear)

![PCA](reports/figuras/pca_baseline.png)

### t-SNE em 3 dimensões

![3D](reports/figuras/tsne_3d.png)

Mais em [`reports/figuras/`](reports/figuras): matriz de correlação dos 50 genes.

## Como rodar

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"

python -m celulas_tsne                 # gera figuras, CSVs e reports/relatorio.md
python -m celulas_tsne --perplexity 50
python -m celulas_tsne --perplexidades 2,5,10,20,30,40,50   # varredura customizada
pytest && ruff check .
```

Saídas: `reports/relatorio.md`, `reports/metricas_perplexity.csv`,
`reports/estabilidade.csv`, `reports/estabilidade_init_random.csv`,
`reports/genes_marcadores.csv` e 7 figuras.

## Estrutura

```text
src/celulas_tsne/
  dados.py       # schema, validação, resumo e distribuição dos tipos
  preparo.py     # z-score e PCA
  embedding.py   # t-SNE: execução, varredura de perplexity, estabilidade
  avaliacao.py   # trustworthiness, vizinhança, silhueta, kNN, ARI, Procrustes
  marcadores.py  # genes que distinguem cada tipo
  graficos.py    # 7 figuras
  relatorio.py   # relatório em Markdown
  cli.py         # python -m celulas_tsne
tests/           # 38 testes, sem rede
reports/         # relatório, CSVs e figuras (versionados)
data/            # dataset oficial
```

## Cobertura do desafio

| Tarefa | Onde está |
| --- | --- |
| Carregar e explorar o dataset | `dados.py` (validação, resumo) + matriz de correlação |
| Aplicar t-SNE | `embedding.py` + `cli.py` |
| Variar perplexity e comparar | varredura de 5 a 50 com 5 métricas + grade de figuras |
| Visualizar os grupos | embeddings 2D, grade de perplexities e 3D |
| Interpretar os agrupamentos | `marcadores.py`, ARI do KMeans e leitura biológica no relatório |
| Discutir limitações | seção *Limitações* + análise de estabilidade |

## Limitações

- t-SNE preserva vizinhança local; **distâncias entre ilhas não são interpretáveis** e o tamanho
  delas não reflete proporção real de células.
- O desenho depende de perplexity, inicialização e semente — daí a varredura e a análise de
  estabilidade.
- O embedding não é reutilizável: uma célula nova exige rodar o algoritmo de novo.
- Dados sintéticos: a leitura biológica é didática.

## Licença

MIT © Diego Belarmino
