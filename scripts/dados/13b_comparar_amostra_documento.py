"""Passo 2.2c, conferência: compara a escolha da regra com a marcação da amostra.

A marcação (dados/manuais/amostra_documento_marcada.csv) diz, para cada
votação da amostra do 13a, qual candidato foi votado, pela leitura dos PDFs,
com a justificativa.

Imprime os acertos e, para cada erro, a descrição da votação, a escolha da
regra e a da marcação, com o órgão de cada candidato (statusProposicao).

Uso:
    uv run python scripts/dados/13b_comparar_amostra_documento.py
"""

import json

import pandas as pd

from tcc.camara import RAIZ

PROC = RAIZ / "dados" / "processados"
CAND = RAIZ / "dados" / "brutos" / "api" / "candidatos"
MANUAIS = RAIZ / "dados" / "manuais"


def orgao(cid) -> str:
    d = json.loads((CAND / f"{cid}.json").read_text(encoding="utf-8"))["dados"]
    return d["statusProposicao"]["siglaOrgao"]


def main() -> None:
    marca = pd.read_csv(MANUAIS / "amostra_documento_marcada.csv", dtype=str)
    doc = pd.read_parquet(PROC / "p1_documento.parquet")[["id", "documento_id"]]
    desc = pd.read_parquet(PROC / "p1_votacoes.parquet")[["id", "descricao"]]
    c = marca.merge(doc, on="id").merge(desc, on="id")
    c["acerto"] = c["documento_id"] == c["documento_votado"]
    print(f"Amostra: {len(c)}; regra acerta {c['acerto'].sum()} ({c['acerto'].mean():.0%})\n")
    for e in c[~c["acerto"]].itertuples():
        print(f"{e.id}: {e.descricao[:150]}")
        print(f"  regra:   {e.documento_id} ({orgao(e.documento_id)})")
        print(f"  marcado: {e.documento_votado} ({orgao(e.documento_votado)}) — {e.justificativa}\n")


if __name__ == "__main__":
    main()
