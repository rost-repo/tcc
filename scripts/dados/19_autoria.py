"""Passo 4.1: autor de cada proposição da P1 e o campo dele na data da votação.

O baseline principal (etapa 4) é a disputa de campo pela autoria: a bancada
tende a votar Sim quando o autor é do mesmo campo e Não quando é do campo
oposto. Este passo dá o campo do autor (base, oposição ou sem campo) em cada
votação da P1. O campo da bancada já está na P2 (base_governo, passo 1.8).

Regras (D32):
- Autor = primeiro signatário (ordemAssinatura = 1) do arquivo
  proposicoesAutores (passo 1.1b). Todas as proposições da P1 têm um só.
- Campo medido na data da votação, não na da apresentação: base = partido
  na base do governo nesse dia (base_governo.parquet, passo 1.8).
- Deputado: o partido do arquivo de autores é o da apresentação. Usa-se o
  partido do último voto nominal do deputado até JANELA dias antes da
  votação (arquivo de votos, a mesma fonte da P2). Se ele não votou nesse
  intervalo (já não era deputado), fica o partido da apresentação.
- Senador ("Senado Federal - <nome>", com partido): o partido do arquivo,
  porque não há votos do Senado no projeto.
- Poder Executivo: se o projeto foi enviado pelo governo da votação, base.
  Se foi enviado por um governo anterior, o campo é o do partido do
  presidente que enviou, na data da votação (ex.: PL de Bolsonaro votado em
  2023 = PL, oposição; enviado por FHC antes de 2003 = PSDB). Data de
  envio = dataApresentacao da ficha da API (passo 2.2a).
- Sem partido (Senado como órgão, comissões, Mesa, Judiciário, MPU, DPU,
  sociedade civil, deputado sem partido): sem campo.
Partidos sempre levados à linhagem na data da votação (D31).

Entradas: dados/processados/p1_votacoes.parquet (1.9),
          dados/brutos/proposicoes/proposicoesAutores-*.csv (1.1b),
          dados/brutos/votos/ e dados/brutos/votacoes/ (1.1, 1.1c),
          dados/brutos/api/proposicoes/{id}.json (2.2a),
          dados/processados/base_governo.parquet (1.8).
Saída: dados/processados/p1_autoria.parquet, uma linha por votação da P1:
       id, proposicao_id, tipo_autor (deputado, senador, executivo, outro,
       sem_autor), nome_autor, partido_apresentacao, partido_autor,
       origem_partido (voto, apresentacao, presidente, nenhum),
       governo_envio (só Executivo), campo_autor (base, oposicao, sem_campo).

Uso:
    uv run python scripts/dados/19_autoria.py
"""

import json

import pandas as pd

from tcc.camara import RAIZ, ler_anual, ler_votos
from tcc.partidos import SEM_PARTIDO, linhagem_na_data
from tcc.periodos import governo, partido_do_presidente

P1 = RAIZ / "dados" / "processados" / "p1_votacoes.parquet"
AUTORES = RAIZ / "dados" / "brutos" / "proposicoes"
FICHAS = RAIZ / "dados" / "brutos" / "api" / "proposicoes"
BASE = RAIZ / "dados" / "processados" / "base_governo.parquet"
SAIDA = RAIZ / "dados" / "processados" / "p1_autoria.parquet"
ANOS = range(2003, 2026)
JANELA = 180  # dias
INICIO_LULA = "2003-01-01"


def primeiros_autores(ids: set[str]) -> pd.DataFrame:
    arquivos = sorted(AUTORES.glob("proposicoesAutores-*.csv"))
    a = pd.concat([pd.read_csv(f, sep=";", encoding="utf-8-sig", dtype=str, keep_default_na=False)
                   for f in arquivos])
    a = a[a["idProposicao"].isin(ids) & (a["ordemAssinatura"] == "1")]
    assert not a["idProposicao"].duplicated().any(), "proposição com mais de um primeiro autor"
    return a[["idProposicao", "idDeputadoAutor", "tipoAutor", "nomeAutor", "siglaPartidoAutor"]]


def tipo_autor(r) -> str:
    if r.tipoAutor == "Deputado(a)":
        return "deputado"
    if r.nomeAutor == "Poder Executivo":
        return "executivo"
    if r.nomeAutor.upper().startswith("SENADO FEDERAL - ") and r.siglaPartidoAutor:
        return "senador"
    return "outro"


def votos_por_deputado() -> pd.DataFrame:
    """Um partido por deputado e data de votação nominal, com a data da votação
    (não dataHoraVoto, que tem registros refeitos com data posterior)."""
    partes = []
    for ano in ANOS:
        datas = ler_anual("votacoes", ano)[["id", "data"]]
        v = ler_votos(ano, ["idVotacao", "deputado_id", "deputado_siglaPartido"])
        partes.append(v.merge(datas, left_on="idVotacao", right_on="id"))
    v = pd.concat(partes)
    v["data"] = pd.to_datetime(v["data"])
    v = v.drop_duplicates(["deputado_id", "data"], keep="last").sort_values("data")
    return v[["deputado_id", "data", "deputado_siglaPartido"]]


def data_envio(pid: str) -> str | None:
    f = FICHAS / f"{pid}.json"
    if not f.exists():
        return None
    return json.loads(f.read_text(encoding="utf-8"))["dados"]["dataApresentacao"][:10]


def na_base(base: pd.DataFrame, partido: str, data: str) -> bool:
    b = base[base["partido"] == partido]
    return bool(((b["inicio"] <= data) & (data < b["fim"])).any())


def main() -> None:
    p1 = pd.read_parquet(P1)[["id", "data", "governo", "periodo", "proposicao_id", "sigla", "nominal"]]
    p1["proposicao_id"] = p1["proposicao_id"].astype(str)
    p1["data"] = pd.to_datetime(p1["data"])
    base = pd.read_parquet(BASE)

    aut = primeiros_autores(set(p1["proposicao_id"]))
    aut["tipo_autor"] = [tipo_autor(r) for r in aut.itertuples()]
    x = p1.merge(aut, left_on="proposicao_id", right_on="idProposicao", how="left")
    x["tipo_autor"] = x["tipo_autor"].fillna("sem_autor")
    x["idDeputadoAutor"] = x["idDeputadoAutor"].fillna("")
    x["ordem"] = range(len(x))

    # Deputado: partido do último voto até JANELA dias antes.
    v = votos_por_deputado().rename(columns={"deputado_id": "idDeputadoAutor", "data": "data_voto"})
    x = x.sort_values("data")
    x = pd.merge_asof(x, v, left_on="data", right_on="data_voto", by="idDeputadoAutor", direction="backward")
    x = x.sort_values("ordem").reset_index(drop=True)
    dia = x["data"].dt.strftime("%Y-%m-%d")
    recente = (x["data"] - x["data_voto"]).dt.days <= JANELA
    dep = x["tipo_autor"] == "deputado"

    partido = pd.Series("", index=x.index)
    origem = pd.Series("nenhum", index=x.index)
    usa_voto = dep & recente
    partido[usa_voto] = x.loc[usa_voto, "deputado_siglaPartido"]
    origem[usa_voto] = "voto"
    usa_arq = (dep & ~recente) | (x["tipo_autor"] == "senador")
    partido[usa_arq] = x.loc[usa_arq, "siglaPartidoAutor"]
    origem[usa_arq] = "apresentacao"

    # Executivo: governo que enviou e partido do presidente na data de envio.
    exe = x["tipo_autor"] == "executivo"
    envio = x.loc[exe, "proposicao_id"].map(data_envio)
    x["governo_envio"] = None
    tem_envio = envio.notna()
    x.loc[envio[tem_envio].index, "governo_envio"] = governo(envio[tem_envio]).astype(str).values
    pres = partido_do_presidente(envio[tem_envio]).str.split("|").str[-1]
    # Enviados antes de 2003 (FHC, PSDB): periodos.py começa em Lula I.
    fhc = envio[tem_envio] < INICIO_LULA
    x.loc[fhc[fhc].index, "governo_envio"] = "FHC"
    pres[fhc] = "PSDB"
    mesmo = exe & (x["governo_envio"] == x["governo"].astype(str))
    anterior = exe & x["governo_envio"].notna() & ~mesmo
    partido[anterior] = pres.reindex(x.index)[anterior]
    origem[anterior] = "presidente"

    x["partido_apresentacao"] = x["siglaPartidoAutor"].fillna("")
    lin = [linhagem_na_data(p, d) if p else "" for p, d in zip(partido, dia)]
    x["partido_autor"] = ["" if p == SEM_PARTIDO else p for p in lin]
    campo = pd.Series("sem_campo", index=x.index)
    com_partido = x["partido_autor"] != ""
    campo[com_partido] = ["base" if na_base(base, p, d) else "oposicao"
                          for p, d in zip(x.loc[com_partido, "partido_autor"], dia[com_partido])]
    campo[mesmo] = "base"
    origem[mesmo] = "governo_da_votacao"
    x["origem_partido"] = origem
    x["campo_autor"] = campo

    saida = x[["id", "proposicao_id", "tipo_autor", "nomeAutor", "partido_apresentacao", "partido_autor",
               "origem_partido", "governo_envio", "campo_autor"]].rename(columns={"nomeAutor": "nome_autor"})
    saida.to_parquet(SAIDA, index=False)

    pd.set_option("display.width", 200)
    print(f"Votações da P1: {len(x)}; proposições: {x['proposicao_id'].nunique()}")
    print("\n== tipo de autor × campo (todas | período principal)")
    for nome, s in [("todas", x), ("principal", x[x["periodo"] == "principal"])]:
        print(f"-- {nome}")
        print(pd.crosstab(s["tipo_autor"], s["campo_autor"], margins=True).to_string())
    print("\n== origem do partido")
    print(x["origem_partido"].value_counts().to_string())
    arq = x.loc[usa_voto, "siglaPartidoAutor"]
    mudou = [linhagem_na_data(a, d) != p for a, d, p in
             zip(arq, dia[usa_voto], x.loc[usa_voto, "partido_autor"])]
    print(f"\n== deputados com partido pelo voto: {usa_voto.sum()}; "
          f"partido diferente do da apresentação: {sum(mudou)}")
    print(f"Executivo sem ficha (sem data de envio): {(exe & x['governo_envio'].isna()).sum()}")
    print("\n== Executivo de governo anterior (governo de envio → governo da votação)")
    ant = x[anterior]
    print(ant.groupby(["governo_envio", ant["governo"].astype(str), "partido_autor", "campo_autor"])
          .size().to_string() if len(ant) else "nenhum")
    print("\n== fração nominal por campo do autor, período principal")
    pr = x[x["periodo"] == "principal"]
    print(pr.groupby("campo_autor")["nominal"].agg(votacoes="size", nominais="sum", taxa="mean").to_string())
    print(f"\nSalvo em {SAIDA.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
