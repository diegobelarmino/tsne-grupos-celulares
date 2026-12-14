# Changelog

Todas as mudanças relevantes deste projeto são registradas aqui.
O formato segue [Keep a Changelog](https://keepachangelog.com/pt-BR/1.1.0/).

## [Não lançado]

### Adicionado

- Validação de schema do dataset de expressão gênica (1.200 células × 50 genes + `cell_type`).
- t-SNE com `init="pca"`, `barnes_hut` e `max_iter=1000`, determinístico entre sementes.
- Varredura de perplexity (5 a 50) com trustworthiness, preservação de vizinhança, silhueta,
  acurácia kNN (5 dobras) e ARI de KMeans contra os rótulos.
- Baseline PCA de 2 componentes com as mesmas métricas.
- Análise de estabilidade em 3 sementes × 2 inicializações (`pca` e `random`), com ARI entre
  execuções e distância de Procrustes.
- Genes marcadores por tipo celular (média padronizada).
- Relatório em Markdown, 7 figuras e 4 CSVs versionados.
- 39 testes cobrindo schema, preparo, embedding, métricas, marcadores e CLI.
- `--perplexidades` para varredura customizada (inclusive densa, como a da resolução oficial).
- `docs/auditoria-oficial.md` com evidências da comparação com o notebook da Rocketseat.

## [0.1.0] - 2026-12-14

### Adicionado

- Primeira versão da pipeline de t-SNE e do relatório.
