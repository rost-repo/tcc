"""Passo 2.2c: escolhe o documento votado de cada votação da P1.

Regra, por votação:

- Objeto "projeto" ou "mpv" (2.1): o documento é a própria proposição, e o
  link vem da ficha dela (2.2a).
- Outros objetos: candidatos = relacionadas da proposição com a sigla do
  objeto (SIGLAS_DO_OBJETO), com a ficha baixada no 2.2b. Depois, nesta ordem:
    1. ficam só os apresentados até o dia da votação;
    2. se a descrição traz o número do documento (PLV nº 3, Emenda
       Aglutinativa nº 1...), ficam só os de mesmo número, quando houver;
    3. na emenda substitutiva, ESP tem preferência sobre EMP;
    4. se ainda sobra mais de um, fica o apresentado por último antes da
       votação, e a votação é marcada como escolhida por data.

A coluna `como` diz como cada documento foi escolhido: proposicao, unico,
numero, data (mais de um candidato, escolhido o mais recente) ou
sem_candidato. `n_candidatos` = candidatos depois do filtro de data.

Entradas: p1_votacoes.parquet (1.9), p1_objeto.parquet (2.1),
          dados/brutos/api/{proposicoes,relacionadas,candidatos}/ (2.2a e 2.2b).
Saída: dados/processados/p1_documento.parquet (id, objeto_votado,
       documento_id, documento_sigla, documento_numero, documento_data,
       url_inteiro_teor, como, n_candidatos).

Uso:
    uv run python scripts/13_escolher_documento.py
"""

import json

import pandas as pd

from tcc.camara import RAIZ
from tcc.texto import SIGLAS_DO_OBJETO, numero_do_documento

PROC = RAIZ / "dados" / "processados"
API_DIR = RAIZ / "dados" / "brutos" / "api"
SAIDA = PROC / "p1_documento.parquet"
PREFERENCIA = {"ESP": 0, "EMP": 1}


def ficha(pasta: str, pid: str) -> dict:
    return json.loads((API_DIR / pasta / f"{pid}.json").read_text(encoding="utf-8"))["dados"]


def escolher(v) -> dict:
    pid = str(v.proposicao_id)
    if v.objeto_votado in ("projeto", "mpv"):
        f = ficha("proposicoes", pid)
        return dict(documento_id=str(f["id"]), documento_sigla=f["siglaTipo"], documento_numero=str(f["numero"]),
                    documento_data=f["dataApresentacao"], url_inteiro_teor=f["urlInteiroTeor"],
                    como="proposicao", n_candidatos=1)
    siglas = SIGLAS_DO_OBJETO[v.objeto_votado]
    rel = [r for r in ficha("relacionadas", pid) if r["siglaTipo"] in siglas]
    cand = [ficha("candidatos", str(r["id"])) for r in rel]
    dia = v.data.strftime("%Y-%m-%d")
    cand = [c for c in cand if (c["dataApresentacao"] or "")[:10] <= dia]
    n = len(cand)
    como = "unico"
    if n == 0:
        return dict(como="sem_candidato", n_candidatos=0)
    if n > 1 and pd.notna(v.numero_doc):
        mesmo = [c for c in cand if str(c["numero"]) == str(v.numero_doc)]
        if mesmo:
            cand, como = mesmo, "numero"
    if len(cand) > 1:
        melhor = min(PREFERENCIA.get(c["siglaTipo"], 0) for c in cand)
        cand = [c for c in cand if PREFERENCIA.get(c["siglaTipo"], 0) == melhor]
    if len(cand) > 1:
        cand.sort(key=lambda c: c["dataApresentacao"])
        cand, como = cand[-1:], "data"
    c = cand[0]
    return dict(documento_id=str(c["id"]), documento_sigla=c["siglaTipo"], documento_numero=str(c["numero"]),
                documento_data=c["dataApresentacao"], url_inteiro_teor=c["urlInteiroTeor"], como=como, n_candidatos=n)


def main() -> None:
    p1 = pd.read_parquet(PROC / "p1_votacoes.parquet").merge(pd.read_parquet(PROC / "p1_objeto.parquet"), on="id")
    p1["numero_doc"] = numero_do_documento(p1["descricao"])
    doc = pd.DataFrame([escolher(v) for v in p1.itertuples()], index=p1.index)
    out = pd.concat([p1[["id", "objeto_votado"]], doc], axis=1)
    out["sem_url"] = out["url_inteiro_teor"].isna() | out["url_inteiro_teor"].eq("")
    out.drop(columns="sem_url").to_parquet(SAIDA, index=False)

    pd.set_option("display.width", 200, "display.max_rows", 200)
    out = out.merge(p1[["id", "periodo", "nominal"]], on="id")
    print(f"Votações da P1: {len(out)}\n")
    print("Como o documento foi escolhido, por objeto:")
    print(pd.crosstab(out["objeto_votado"], out["como"], margins=True), "\n")
    print("Sem link do inteiro teor (fora as sem candidato):", int((out["sem_url"] & out["como"].ne("sem_candidato")).sum()), "\n")
    ok = out["como"].ne("sem_candidato") & ~out["sem_url"]
    print("Com documento e link, por período × nominal (%):")
    print((pd.crosstab(out["periodo"], out["nominal"], values=ok, aggfunc="mean") * 100).round(1), "\n")
    print("Candidatos depois do filtro de data, nas escolhidas por data:")
    print(out.loc[out["como"] == "data", "n_candidatos"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
