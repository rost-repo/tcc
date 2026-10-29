"""Passo 2.2b: baixa a ficha de cada documento candidato a texto votado.

Para cada votação da P1 cujo objeto (passo 2.1) não é o próprio projeto ou a
MP, os candidatos são as relacionadas da proposição (passo 2.2a) com a sigla
do objeto:

    plv                     -> PLV
    substitutivo            -> SBT
    subemenda_substitutiva  -> SSP
    emenda_substitutiva     -> ESP e EMP (a sigla ESP cobre só 18 das 41)
    emenda_aglutinativa     -> EMA

A lista de relacionadas não traz data nem link do texto. A ficha de cada
candidato (/proposicoes/{id}) traz os dois: dataApresentacao, para escolher
entre vários candidatos o que existia na data da votação, e urlInteiroTeor,
o PDF que o passo 2.3 vai baixar.

Saída: dados/brutos/api/candidatos/{id}.json, com registro e SHA-256 em
dados/registro_downloads.csv. Pula o que já existe; pode ser interrompido e
rodado de novo.

Entradas: p1_votacoes.parquet (1.9), p1_objeto.parquet (2.1),
          dados/brutos/api/relacionadas/ (2.2a).

Uso:
    uv run python scripts/dados/12_baixar_candidatos.py
"""

import json
import time

import pandas as pd

from tcc.camara import RAIZ
from tcc.coleta import baixar, registrar
from tcc.texto import SIGLAS_DO_OBJETO

PROC = RAIZ / "dados" / "processados"
API_DIR = RAIZ / "dados" / "brutos" / "api"
DESTINO = API_DIR / "candidatos"
REGISTRO = RAIZ / "dados" / "registro_downloads.csv"
API = "https://dadosabertos.camara.leg.br/api/v2/proposicoes"
PAUSA = 0.2


def candidatos() -> list[str]:
    p1 = pd.read_parquet(PROC / "p1_votacoes.parquet").merge(pd.read_parquet(PROC / "p1_objeto.parquet"), on="id")
    ids = set()
    for objeto, siglas in SIGLAS_DO_OBJETO.items():
        for pid in p1.loc[p1["objeto_votado"] == objeto, "proposicao_id"].astype(str).unique():
            rel = json.loads((API_DIR / "relacionadas" / f"{pid}.json").read_text(encoding="utf-8"))["dados"]
            ids |= {str(r["id"]) for r in rel if r["siglaTipo"] in siglas}
    return sorted(ids)


def main() -> None:
    ids = candidatos()
    faltam = [i for i in ids if not (DESTINO / f"{i}.json").exists()]
    print(f"Candidatos: {len(ids)}; já baixados: {len(ids) - len(faltam)}; a baixar: {len(faltam)}", flush=True)
    inicio = time.time()
    for n, cid in enumerate(faltam, 1):
        url = f"{API}/{cid}"
        arquivo = DESTINO / f"{cid}.json"
        baixar(url, arquivo)
        registrar(REGISTRO, arquivo, url, RAIZ)
        time.sleep(PAUSA)
        if n % 50 == 0 or n == len(faltam):
            seg = (time.time() - inicio) / n
            print(f"  {n}/{len(faltam)} ({n / len(faltam):.0%}) · {seg:.1f} s/doc · faltam ~{seg * (len(faltam) - n) / 60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
