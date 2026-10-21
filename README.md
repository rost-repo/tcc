# TCC — Texto das proposições e orientação das bancadas

Duas perguntas sobre as votações de texto principal no Plenário da Câmara dos Deputados:

1. **P1, disputa:** o texto votado prevê se a votação vai a voto nominal (disputa registrada) ou fica simbólica?
2. **P2, posição:** quando há disputa, quanto o texto explica a orientação de cada bancada além do alinhamento governo × oposição (campo do autor)?

A P1 usa todas as votações de texto principal; a P2, só as nominais, que são as únicas com orientação registrada.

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
| 1.1b | `scripts/01b_baixar_proposicoes.py` | Baixa temas e autores das proposições, 1989–2025 | `dados/brutos/proposicoes/` |
| 1.1c | `scripts/01c_baixar_votos.py` | Baixa os votos por deputado, 2003–2025 | `dados/brutos/votos/` |
| 1.1d | `scripts/01d_baixar_ministerios.py` | Fontes da composição ministerial: tabela do IPEA (Atlas do Estado, 1985–2023) e release do cabinet_compositions (2015–2026, commit fixado) | `dados/brutos/ministerios/` |
| 1.3 | `scripts/03_filtrar_plenario.py` | Votações do Plenário (2003–2025) com governo, marcação de nominal (D16) e placar | `dados/processados/votacoes_plenario.parquet` |
| 1.4 | `scripts/04_classificar_tipo.py` | Tipo de cada votação (regra versão 1) e amostra de 50 para conferência manual | `dados/processados/votacoes_tipo.parquet`, `dados/manuais/amostra_tipo*.csv` |
| 1.4a | `scripts/04a_conferir_amostra.py` | Ferramenta de terminal para classificar a amostra à mão, uma votação por vez | `dados/manuais/amostra_tipo.csv` |
| 1.4b | `scripts/04b_comparar_amostra.py` | Compara a classificação manual da amostra com a das regras e mede o erro | terminal |
| 1.4c | `scripts/04c_classificar_llm.py` | Grupo de cada votação (texto principal, outro mérito, não mérito) pelo Claude Haiku via `claude -p`, para cruzar com a regra | `dados/llm/tipo_votacao.jsonl`, `dados/processados/votacoes_tipo_llm.parquet` |
| 1.4d | `scripts/04d_cruzar_regra_llm.py` | Cruza regra × LLM e mostra quem acerta na amostra manual | `dados/processados/discordancias_regra_llm.csv` |
| 1.5 | `scripts/05_vincular_proposicao.py` | Proposição de cada votação (a do id da votação; MSC e REC trocadas pela outra ligada) com sigla, número, ano e ementa | `dados/processados/votacoes_proposicao.parquet` |
| 1.6 | `scripts/06_posicao_partidos.py` | Posição de cada partido em cada nominal: maioria dos votos dos deputados, obstrução como Não (D27) | `dados/processados/posicao_partidos.parquet` |
| 1.7 | `scripts/07_marcar_unanimes.py` | Marca as nominais quase unânimes: lado perdedor abaixo de 2,5% (e 1% como variação) (D13) | `dados/processados/votacoes_marcadas.parquet` |
| 1.8 | `scripts/08_composicao_ministerial.py` | Partidos da base em cada data (ministro filiado + partido do vice; IPEA até 2014, cabinet_compositions depois) e base_governo nos pares da P2 (D14, D23, D29) | `dados/processados/base_governo.parquet`, `dados/processados/posicao_partidos_base.parquet` |
| 1.9 | `scripts/09_contagens.py` | Conferência final da etapa 1 e tabelas de saída: P1 (votações de texto principal do núcleo, com rótulos) e P2 (pares partido × nominal) | `dados/processados/p1_votacoes.parquet`, `dados/processados/p2_pares.parquet` |

`dados/registro_downloads.csv` fica no Git: guarda URL, data e SHA-256 de cada arquivo baixado, para saber qual versão dos dados abertos foi usada (a Câmara atualiza os arquivos com o tempo).

## Análises exploratórias

Ficam em `analises/` e não fazem parte do pipeline: servem para tomar as decisões de tratamento. Resultados e discussão no doc de análise exploratória.

| Análise | Script | Depende de |
|---|---|---|
| A1 | `analises/a1_nominal_tipo_governo_tema.py` | passos 1 e 1.1b |
| A2 | `analises/a2_quem_e_contestado.py` | passos 1 e 1.1b |
| A3 | `analises/a3_margem_placar.py` | passos 1, 1.1b e 1.1c |
| A5 | `analises/a5_orientacao_voto.py` | passos 1, 1.1b e 1.1c |
| A7 | `analises/a7_disputa_em_volta.py` | passos 1 e 1.1b |
