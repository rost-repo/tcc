"""Passo 2.2c, conferência: amostra das votações cujo documento foi escolhido
por data e baixa os PDFs dos candidatos delas.

Sorteia AMOSTRA das votações do período principal com `como == "data"`
(p1_documento.parquet), com semente fixa, e grava, para cada uma, a
descrição e todos os candidatos que passaram pelo filtro de data, em ordem de
id, sem dizer qual a regra escolheu:

    dados/manuais/amostra_documento.csv
        id, data, descricao, candidato_id, sigla, numero, data_apresentacao, url

Depois baixa o inteiro teor (PDF) de cada candidato para
dados/brutos/pdf/{candidato_id}.pdf, com registro e SHA-256. Pula os que já
existem; pode ser rodado de novo.

A marcação (qual candidato foi votado, pela leitura dos PDFs) fica em
dados/manuais/amostra_documento_marcada.csv, preenchida à parte, e é
comparada com a regra por 13b_comparar_amostra_documento.py.

Uso:
    uv run python scripts/dados/13a_amostra_documento.py
"""

import json
import time

import pandas as pd

from tcc.camara import RAIZ
from tcc.coleta import baixar, registrar
from tcc.texto import SIGLAS_DO_OBJETO

PROC = RAIZ / "dados" / "processados"
API_DIR = RAIZ / "dados" / "brutos" / "api"
PDF = RAIZ / "dados" / "brutos" / "pdf"
SAIDA = RAIZ / "dados" / "manuais" / "amostra_documento.csv"
REGISTRO = RAIZ / "dados" / "registro_downloads.csv"
AMOSTRA = 30
SEMENTE = 2026
PAUSA = 0.5


def main() -> None:
    p1 = pd.read_parquet(PROC / "p1_votacoes.parquet")
    doc = pd.read_parquet(PROC / "p1_documento.parquet").merge(
        p1[["id", "data", "periodo", "proposicao_id", "descricao"]], on="id")
    alvo = doc[(doc["como"] == "data") & (doc["periodo"] == "principal")]
    amostra = alvo.sample(AMOSTRA, random_state=SEMENTE).sort_values("data")

    linhas = []
    for v in amostra.itertuples():
        rel = json.loads((API_DIR / "relacionadas" / f"{v.proposicao_id}.json").read_text(encoding="utf-8"))["dados"]
        siglas = SIGLAS_DO_OBJETO[v.objeto_votado]
        for r in sorted(rel, key=lambda r: r["id"]):
            if r["siglaTipo"] not in siglas:
                continue
            c = json.loads((API_DIR / "candidatos" / f"{r['id']}.json").read_text(encoding="utf-8"))["dados"]
            if c["dataApresentacao"][:10] > v.data.strftime("%Y-%m-%d"):
                continue
            linhas.append(dict(id=v.id, data=v.data.date(), descricao=v.descricao, candidato_id=c["id"],
                               sigla=c["siglaTipo"], numero=c["numero"], data_apresentacao=c["dataApresentacao"],
                               url=c["urlInteiroTeor"]))
    tab = pd.DataFrame(linhas)
    SAIDA.parent.mkdir(parents=True, exist_ok=True)
    tab.to_csv(SAIDA, index=False, encoding="utf-8")
    print(f"Amostra: {tab['id'].nunique()} votações, {len(tab)} candidatos -> {SAIDA.relative_to(RAIZ)}", flush=True)

    for n, c in enumerate(tab.drop_duplicates("candidato_id").itertuples(), 1):
        arquivo = PDF / f"{c.candidato_id}.pdf"
        if arquivo.exists() or not c.url:
            continue
        baixar(c.url, arquivo)
        registrar(REGISTRO, arquivo, c.url, RAIZ)
        print(f"  {n} {arquivo.name}", flush=True)
        time.sleep(PAUSA)


if __name__ == "__main__":
    main()
