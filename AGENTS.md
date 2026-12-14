# AGENTS.md

Instruções para agentes de código que trabalharem neste repositório.

## Comandos

```bash
pip install -e ".[dev]"   # instala com dependências de desenvolvimento
pytest                    # testes (~1 min: roda vários t-SNE)
ruff check .              # lint
ruff format .             # formata
python -m celulas_tsne    # pipeline completa: figuras + relatório
```

## Regras

- Código, docstrings, mensagens e documentação em **português**; nomes de variáveis/funções
  também em português, exceto termos consagrados (`t-SNE`, `perplexity`, `embedding`, `ARI`).
- Type hints em toda função pública; `from __future__ import annotations` no topo.
- Determinismo: `random_state` explícito em todo sorteio. `init="pca"` + `barnes_hut` é
  determinístico; `init="random"` não é — os testes cobrem essa diferença.
- `method="exact"` custa ~23 s por execução (contra ~2 s do `barnes_hut`). Não use em teste.
- Mudança de comportamento exige teste em `tests/test_<modulo>.py`.
- Figuras e relatório são **versionados** (`reports/`) — rode `python -m celulas_tsne` e faça
  commit dos artefatos atualizados.
- Os rótulos (`cell_type`) só podem ser usados em avaliação; nunca no ajuste do t-SNE.

## Estrutura

```text
src/celulas_tsne/
  dados.py       # schema, validação, resumo, distribuição
  preparo.py     # z-score e PCA
  embedding.py   # t-SNE, varredura de perplexity, estabilidade
  avaliacao.py   # trustworthiness, vizinhança, silhueta, kNN, ARI, Procrustes
  marcadores.py  # genes que distinguem cada tipo
  graficos.py    # figuras do relatório
  relatorio.py   # Markdown
  cli.py         # python -m celulas_tsne
tests/           # pytest, sem rede
reports/         # relatório, CSVs e figuras
data/            # dataset oficial
```

## Antes de concluir uma tarefa

Rode `pytest` e `ruff check .`. Se a pipeline mudou, regenere `reports/` e atualize o README
(tabela do achado principal e seção *Limitações*).
