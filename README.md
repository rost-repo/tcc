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

| Passo | Script | O que faz | Saída |
|---|---|---|---|
| 1 | `scripts/01_baixar_votacoes.py` | Baixa votações, orientações e proposições vinculadas da Câmara, 2003–2025 | `dados/brutos/votacoes/`, `dados/registro_downloads.csv` |
| 1.2 | `scripts/02_inventario.py` | Conta votações, orientações e proposições por ano, sem filtrar | `dados/processados/inventario_*.csv` |

`dados/registro_downloads.csv` fica no Git: guarda URL, data e SHA-256 de cada arquivo baixado, para saber qual versão dos dados abertos foi usada (a Câmara atualiza os arquivos com o tempo).
