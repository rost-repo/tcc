# TCC — Texto das proposições e orientação das bancadas

Pergunta central: quanto o texto votado de uma proposição explica a orientação das bancadas na Câmara dos Deputados além do alinhamento governo × oposição?

## Ambiente

Requer [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

Isso cria o `.venv` com a versão de Python e as dependências travadas no `uv.lock`.

## Estrutura

```
src/tcc/            código reutilizável (coleta, limpeza, modelagem)
scripts/            passos do pipeline, numerados e rodados em ordem
dados/brutos/       arquivos baixados (fora do Git, recriáveis pelos scripts)
dados/processados/  saídas intermediárias (fora do Git)
notebooks/          exploração; nenhum passo do pipeline depende deles
```

## Reprodução

Os passos do pipeline ficam em `scripts/` e são rodados em ordem com `uv run python scripts/<passo>.py`. Cada passo será documentado aqui quando for criado.
