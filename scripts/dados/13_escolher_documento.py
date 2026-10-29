"""Passo 2.2c: escolhe o documento votado de cada votação da P1.

Regra, por votação:

- Objeto "projeto" ou "mpv" (2.1): o documento é a própria proposição, e o
  link vem da ficha dela (2.2a).
- Outros objetos: candidatos = relacionadas da proposição com a sigla do
  objeto (SIGLAS_DO_OBJETO), com a ficha baixada no 2.2b. Depois, nesta ordem:
    1. ficam só os apresentados até o dia da votação; se nenhum foi, os
       apresentados até DIAS_DEPOIS (2) dias depois, e a votação é marcada
       como "posterior" (o parecer de Plenário às vezes é registrado no dia
       seguinte);
    2. se a descrição traz o número do documento (PLV nº 3, Emenda
       Aglutinativa nº 1...), ficam só os de mesmo número, quando houver;
    3. na emenda substitutiva, ESP tem preferência sobre EMP;
    4. se ainda sobra mais de um e algum foi apresentado no dia da votação ou
       na véspera (parecer do relator em Plenário), ficam só esses;
    5. senão, se algum é de um órgão citado na descrição ("adotado pela
       Comissão de ..."), ficam só esses (orgao_citado em src/tcc/texto.py;
       o órgão vem de statusProposicao.uriOrgao da ficha e o nome, de
       dados/brutos/orgaos/orgaos.csv, passo 12b);
    6. se ainda sobra mais de um, fica o apresentado por último antes da
       votação.

A regra 5 entrou depois da conferência da amostra (13a/13b): nos 3 erros
de 30, a descrição citava uma comissão e a regra pegava o substitutivo mais
recente, de outra comissão.

A coluna `como` diz como cada documento foi escolhido: proposicao, unico,
numero, data (mais de um candidato, desempate pelas regras 4 a 6),
posterior (documento registrado depois da votação, regra 1) ou
sem_candidato. "data" = havia mais de um candidato depois das regras 1 a 3,
e a escolha saiu das regras 4 a 6; `regra_data` diz qual: plenario (4),
comissao (5) ou recente (6). `n_candidatos` = candidatos depois do filtro de
data.

Entradas: p1_votacoes.parquet (1.9), p1_objeto.parquet (2.1),
          dados/brutos/api/{proposicoes,relacionadas,candidatos}/ (2.2a e 2.2b).
Saída: dados/processados/p1_documento.parquet (id, objeto_votado,
       documento_id, documento_sigla, documento_numero, documento_data,
       url_inteiro_teor, como, regra_data, n_candidatos).

Uso:
    uv run python scripts/dados/13_escolher_documento.py
"""

import json
from datetime import timedelta

import pandas as pd

from tcc.camara import RAIZ
from tcc.texto import SIGLAS_DO_OBJETO, numero_do_documento, orgao_citado

PROC = RAIZ / "dados" / "processados"
API_DIR = RAIZ / "dados" / "brutos" / "api"
SAIDA = PROC / "p1_documento.parquet"
PREFERENCIA = {"ESP": 0, "EMP": 1}
DIAS_DEPOIS = 2
ORGAOS = RAIZ / "dados" / "brutos" / "orgaos" / "orgaos.csv"
_orgaos = pd.read_csv(ORGAOS, sep=";", encoding="utf-8-sig", dtype=str, keep_default_na=False).set_index("uri")


def ficha(pasta: str, pid: str) -> dict:
    return json.loads((API_DIR / pasta / f"{pid}.json").read_text(encoding="utf-8"))["dados"]


def citado(descricao: str, c: dict) -> bool:
    uri = c["statusProposicao"].get("uriOrgao") or ""
    if uri not in _orgaos.index:
        return False
    o = _orgaos.loc[uri]
    return orgao_citado(descricao, o["sigla"], o["nome"])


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
    antes = [c for c in cand if (c["dataApresentacao"] or "")[:10] <= dia]
    como = "unico"
    if not antes:
        # Documento registrado depois da votação: o parecer de Plenário às
        # vezes só entra no sistema no dia seguinte (PLV, até 2 dias depois).
        limite = (v.data + timedelta(days=DIAS_DEPOIS)).strftime("%Y-%m-%d")
        antes = [c for c in cand if (c["dataApresentacao"] or "")[:10] <= limite]
        como = "posterior"
    cand = antes
    n = len(cand)
    if n == 0:
        return dict(como="sem_candidato", n_candidatos=0)
    if n > 1 and pd.notna(v.numero_doc):
        mesmo = [c for c in cand if str(c["numero"]) == str(v.numero_doc)]
        if mesmo:
            cand = mesmo
            como = "numero" if como == "unico" else como
    if len(cand) > 1:
        melhor = min(PREFERENCIA.get(c["siglaTipo"], 0) for c in cand)
        cand = [c for c in cand if PREFERENCIA.get(c["siglaTipo"], 0) == melhor]
    regra_data = None
    if len(cand) > 1:
        como = "data" if como == "unico" else como
        vespera = (v.data - timedelta(days=1)).strftime("%Y-%m-%d")
        plenario = [c for c in cand if c["dataApresentacao"][:10] >= vespera]
        citados = [c for c in cand if citado(v.descricao, c)]
        if plenario:
            cand, regra_data = plenario, "plenario"
        elif citados:
            cand, regra_data = citados, "comissao"
        else:
            regra_data = "recente"
        cand = sorted(cand, key=lambda c: c["dataApresentacao"])[-1:]
    c = cand[0]
    return dict(regra_data=regra_data, documento_id=str(c["id"]), documento_sigla=c["siglaTipo"], documento_numero=str(c["numero"]),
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
    print("Escolhidas por data, por regra:")
    print(pd.crosstab(out["regra_data"], out["periodo"], margins=True), "\n")
    print("Candidatos depois do filtro de data, nas escolhidas por data:")
    print(out.loc[out["como"] == "data", "n_candidatos"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
