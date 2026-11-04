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
scripts/dados/      tratamento dos dados: dataset, texto votado e atributos (passos 1.x, 2.x e 4.1)
scripts/modelos/    divisão treino/teste, baselines e modelos (etapas 4 em diante)
analises/           análises exploratórias, fora do pipeline
dados/brutos/       arquivos baixados (fora do Git, recriáveis pelos scripts)
dados/processados/  saídas intermediárias (fora do Git)
notebooks/          exploração; nenhum passo do pipeline depende deles
```

## Reprodução

Os passos são rodados em ordem: primeiro todos os de `scripts/dados/`, que produzem as tabelas, depois os de `scripts/modelos/`, que só leem essas tabelas. Comando: `uv run python scripts/dados/<passo>.py` ou `uv run python scripts/modelos/<passo>.py`. A numeração dos arquivos segue a ordem de execução.

| Passo | Script | O que faz | Saída |
|---|---|---|---|
| 1 | `scripts/dados/01_baixar_votacoes.py` | Baixa votações, orientações e proposições vinculadas da Câmara, 2003–2025 | `dados/brutos/votacoes/`, `dados/registro_downloads.csv` |
| 1.2 | `scripts/dados/02_inventario.py` | Conta votações, orientações e proposições por ano, sem filtrar | `dados/processados/inventario_*.csv` |
| 1.1b | `scripts/dados/01b_baixar_proposicoes.py` | Baixa temas e autores das proposições, 1989–2025 | `dados/brutos/proposicoes/` |
| 1.1c | `scripts/dados/01c_baixar_votos.py` | Baixa os votos por deputado, 2003–2025 | `dados/brutos/votos/` |
| 1.1d | `scripts/dados/01d_baixar_ministerios.py` | Fontes da composição ministerial: tabela do IPEA (Atlas do Estado, 1985–2023) e release do cabinet_compositions (2015–2026, commit fixado) | `dados/brutos/ministerios/` |
| 1.3 | `scripts/dados/03_filtrar_plenario.py` | Votações do Plenário (2003–2025) com governo, marcação de nominal (D16) e placar | `dados/processados/votacoes_plenario.parquet` |
| 1.4 | `scripts/dados/04_classificar_tipo.py` | Tipo de cada votação (regra versão 1) e amostra de 50 para conferência manual | `dados/processados/votacoes_tipo.parquet`, `dados/manuais/amostra_tipo*.csv` |
| 1.4a | `scripts/dados/04a_conferir_amostra.py` | Ferramenta de terminal para classificar a amostra à mão, uma votação por vez | `dados/manuais/amostra_tipo.csv` |
| 1.4b | `scripts/dados/04b_comparar_amostra.py` | Compara a classificação manual da amostra com a das regras e mede o erro | terminal |
| 1.4c | `scripts/dados/04c_classificar_llm.py` | Grupo de cada votação (texto principal, outro mérito, não mérito) pelo Claude Haiku via `claude -p`, para cruzar com a regra | `dados/llm/tipo_votacao.jsonl`, `dados/processados/votacoes_tipo_llm.parquet` |
| 1.4d | `scripts/dados/04d_cruzar_regra_llm.py` | Cruza regra × LLM e mostra quem acerta na amostra manual | `dados/processados/discordancias_regra_llm.csv` |
| 1.5 | `scripts/dados/05_vincular_proposicao.py` | Proposição de cada votação (a do id da votação; MSC e REC trocadas pela outra ligada) com sigla, número, ano e ementa | `dados/processados/votacoes_proposicao.parquet` |
| 1.6 | `scripts/dados/06_posicao_partidos.py` | Posição de cada partido em cada nominal: maioria dos votos dos deputados, obstrução como Não (D27) | `dados/processados/posicao_partidos.parquet` |
| 1.7 | `scripts/dados/07_marcar_unanimes.py` | Marca as nominais quase unânimes: lado perdedor abaixo de 2,5% (e 1% como variação) (D13) | `dados/processados/votacoes_marcadas.parquet` |
| 1.8 | `scripts/dados/08_composicao_ministerial.py` | Partidos da base em cada data (ministro filiado + partido do vice; IPEA até 2014, cabinet_compositions depois) e base_governo nos pares da P2 (D14, D23, D29) | `dados/processados/base_governo.parquet`, `dados/processados/posicao_partidos_base.parquet` |
| 1.9 | `scripts/dados/09_contagens.py` | Conferência final da etapa 1 e tabelas de saída: P1 (votações de texto principal do núcleo, com rótulos) e P2 (pares partido × nominal) | `dados/processados/p1_votacoes.parquet`, `dados/processados/p2_pares.parquet` |
| 2.1 | `scripts/dados/10_objeto_votado.py` | Objeto votado pela descrição (projeto, substitutivo, PLV etc.) | `dados/processados/p1_objeto.parquet` |
| 2.2 | `scripts/dados/11_baixar_relacionadas.py` a `13_escolher_documento.py` (+ `13a`, `13b`) | Fichas e relacionadas pela API e escolha do documento votado | `dados/brutos/api/`, `dados/processados/p1_documento.parquet` |
| 2.3 | `scripts/dados/14_baixar_pdfs.py`, `14b_baixar_senado.py` | PDFs do inteiro teor (e avulsos do Senado para 7 MPs) | `dados/brutos/pdf/`, `dados/brutos/pdf_senado/` |
| 2.4 | `scripts/dados/15_medir_pdfs.py`, `16_extrair_texto.py`, `16b_extrair_senado.py` | Texto dos PDFs, com OCR nas páginas escaneadas ou ilegíveis | `dados/processados/texto_paginas*.parquet` |
| 2.5 | `scripts/dados/17_parte_normativa.py` | Parte normativa do texto votado | `dados/processados/texto_normativo.parquet` |
| 2.6 | `scripts/dados/18_corpus.py` | Corpus da P1, uma linha por votação | `dados/processados/corpus_p1.parquet` |
| 4.1 | `scripts/dados/19_autoria.py` | Autor de cada proposição e campo dele na data da votação (D32) | `dados/processados/p1_autoria.parquet` |
| 4.1c | `scripts/dados/19c_relator.py` | Relator do texto votado e campo dele na data da votação (D35) | `dados/processados/p1_relator.parquet` |
| 4.2 | `scripts/modelos/20_divisao.py` | Divisão por janela crescente, com validação interna em janela crescente nos anos anteriores (D33; regra em `src/tcc/divisao.py`) | `dados/processados/p1_divisao.parquet` |
| 4.3 | `scripts/modelos/21_baseline_p1.py` | Baselines sem texto da P1 e métricas (D34; métricas em `src/tcc/metricas.py`) | `dados/processados/p1_baseline_*` |
| 4.3b | `scripts/modelos/21b_bootstrap_baseline_p1.py` | Intervalos de confiança dos baselines da P1 por bootstrap por proposição (regra em `src/tcc/bootstrap.py`) | `dados/processados/p1_baseline_bootstrap_*` |
| 5.1 | `scripts/dados/22_tratar_texto.py` | Tratamento do texto normativo para os modelos: `texto_limpo` (embeddings) e `texto_tfidf` (D36; regras em `src/tcc/texto.py`, stopwords em `dados/manuais/stopwords_pt.txt`) | `dados/processados/texto_tratado.parquet` |
| 5.2 | `scripts/dados/23_estrutura_texto.py` | Medidas de estrutura do texto: palavras, dispositivos, normas citadas, novas redações, alterações e revogações (D38; regras em `src/tcc/texto.py`) | `dados/processados/texto_estrutura.parquet` |
| 5.3 | `scripts/dados/24_embeddings_e5.py` (GPU: `uv sync --group gpu`) | Embeddings congelados do multilingual-e5-large, texto integral (pedaços de 512 tokens, média) e ementa (D38) | `dados/processados/e5_texto.npz`, `e5_ementa.npz`, `e5_info.json` |
| 5.4 | `scripts/modelos/25_finetune_p1.py texto` e `... ementa` (GPU) | Fine-tuning do RoBERTaLexPT-base, um modelo por ano previsto (2016–2025) × 3 sementes, na janela crescente (D38) | `dados/processados/p1_finetune_previsoes_<entrada>.parquet`, `finetune_<entrada>_info.json`, `dados/processados/finetune_e20/` (20 épocas; `finetune/` = primeira versão, 3 épocas) |
| 5.5 | `scripts/modelos/26_texto_p1.py` | Texto sobre o baseline da P1: só o texto, modelo único e empilhamento, com os eixos (ementa, relator, tema, critério), bootstrap e variante principal pela validação interna (D37, D38) | `dados/processados/p1_texto_previsoes.parquet`, `p1_texto_validacao.csv`, `p1_texto_metricas.csv`, `dados/processados/texto_cache/` |
| 5.6 | `scripts/modelos/27_conteudo_p1.py` | TF-IDF além da estrutura: TF-IDF + estrutura num modelo único (pesos dos dois escolhidos na validação) contra cada um sozinho, comparação com estrutura + tema e correlação das previsões com as medidas de estrutura | `dados/processados/p1_conteudo_previsoes.parquet`, `p1_conteudo_comparacoes.csv`, `p1_conteudo_correlacoes.csv` |
| 5.7 | `scripts/modelos/28_topicos_p1.py` | Assunto além da estrutura: tópicos LDA ajustados no treino de cada ano (K pela validação) e e5, cada um com a estrutura num modelo único, contra cada um sozinho; palavras dos tópicos (D40) | `dados/processados/p1_topicos_previsoes.parquet`, `p1_topicos_comparacoes.csv`, `p1_topicos_correlacoes.csv`, `p1_topicos_validacao.csv`, `p1_topicos_palavras.csv`, `dados/processados/texto_cache/lda/` |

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
| A8 | `analises/a8_fracao_sim.py` | passo 1.9 |
