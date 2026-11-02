"""Passo 4.1c: relator do texto votado e o campo dele na data da votação (D35).

O plano manda manter o partido do relator como metadado no baseline (ele não
define o campo da proposição, que vem do autor, D32). Na P1, um substitutivo
de relator do campo oposto ao do autor é o tipo de caso que pode virar
disputa.

Regras:
- Relator = primeiro signatário do documento votado (p1_documento, passo
  2.2c) no arquivo proposicoesAutores (1.1b), quando é deputado: o autor de
  um substitutivo, PLV, subemenda ou emenda de Plenário é o relator que o
  apresentou.
- Sem relator: projeto ou MP votados no texto original (o documento é a
  própria proposição), documento de comissão (comissão mista de MP, comissão
  permanente) ou sem documento.
- Partido do relator na data da votação pela mesma regra do autor (D32):
  o do último voto nominal dele até JANELA dias antes da votação; sem voto
  nesse intervalo, o do arquivo (apresentação). Linhagem na data (D31).
- campo_relator = base, oposicao, sem_campo (deputado sem partido) ou
  sem_relator; base pelo base_governo.parquet (1.8).

Entradas: dados/processados/p1_votacoes.parquet (1.9), p1_documento.parquet
          (2.2c), base_governo.parquet (1.8); dados/brutos/proposicoes/
          proposicoesAutores-*.csv (1.1b); dados/brutos/votos/ e votacoes/ (1.1).
Saída: dados/processados/p1_relator.parquet (id, relator, partido_relator,
       origem_partido_relator, campo_relator).

Uso:
    uv run python scripts/dados/19c_relator.py
"""

import pandas as pd

from tcc.camara import RAIZ, ler_anual, ler_votos
from tcc.partidos import SEM_PARTIDO, linhagem_na_data

PROC = RAIZ / "dados" / "processados"
AUTORES = RAIZ / "dados" / "brutos" / "proposicoes"
SAIDA = PROC / "p1_relator.parquet"
ANOS = range(2003, 2026)
JANELA = 180  # dias, como no passo 4.1 (D32)


def votos_por_deputado() -> pd.DataFrame:
    """Partido de cada deputado em cada data de votação nominal (mesma função do passo 4.1)."""
    partes = []
    for ano in ANOS:
        datas = ler_anual("votacoes", ano)[["id", "data"]]
        v = ler_votos(ano, ["idVotacao", "deputado_id", "deputado_siglaPartido"])
        partes.append(v.merge(datas, left_on="idVotacao", right_on="id"))
    v = pd.concat(partes)
    v["data"] = pd.to_datetime(v["data"])
    v = v.drop_duplicates(["deputado_id", "data"], keep="last").sort_values("data")
    return v[["deputado_id", "data", "deputado_siglaPartido"]]


def main() -> None:
    p1 = pd.read_parquet(PROC / "p1_votacoes.parquet")[["id", "data", "periodo", "nominal"]]
    doc = pd.read_parquet(PROC / "p1_documento.parquet")[["id", "objeto_votado", "documento_id"]]
    x = p1.merge(doc, on="id", how="left")
    x["data"] = pd.to_datetime(x["data"])
    x["documento_id"] = x["documento_id"].astype("Int64").astype(str)

    arquivos = sorted(AUTORES.glob("proposicoesAutores-*.csv"))
    a = pd.concat([pd.read_csv(f, sep=";", encoding="utf-8-sig", dtype=str, keep_default_na=False)
                   for f in arquivos])
    a = a[(a["ordemAssinatura"] == "1") & (a["tipoAutor"] == "Deputado(a)")]
    a = a.drop_duplicates("idProposicao")[["idProposicao", "idDeputadoAutor", "nomeAutor", "siglaPartidoAutor"]]

    original = x["objeto_votado"].isin(["projeto", "mpv"])
    x = x.merge(a, left_on="documento_id", right_on="idProposicao", how="left")
    x.loc[original.values, ["idDeputadoAutor", "nomeAutor", "siglaPartidoAutor"]] = None

    x["ordem"] = range(len(x))
    x["idDeputadoAutor"] = x["idDeputadoAutor"].fillna("")
    v = votos_por_deputado().rename(columns={"deputado_id": "idDeputadoAutor", "data": "data_voto"})
    x = pd.merge_asof(x.sort_values("data"), v, left_on="data", right_on="data_voto",
                      by="idDeputadoAutor", direction="backward").sort_values("ordem").reset_index(drop=True)
    tem_relator = x["idDeputadoAutor"] != ""
    recente = (x["data"] - x["data_voto"]).dt.days <= JANELA
    dia = x["data"].dt.strftime("%Y-%m-%d")

    partido = pd.Series("", index=x.index)
    origem = pd.Series("nenhum", index=x.index)
    usa_voto = tem_relator & recente
    usa_arq = tem_relator & ~recente
    partido[usa_voto] = x.loc[usa_voto, "deputado_siglaPartido"]
    origem[usa_voto] = "voto"
    partido[usa_arq] = x.loc[usa_arq, "siglaPartidoAutor"].fillna("")
    origem[usa_arq] = "apresentacao"
    lin = [linhagem_na_data(p, d) if p else "" for p, d in zip(partido, dia)]
    x["partido_relator"] = ["" if p == SEM_PARTIDO else p for p in lin]

    base = pd.read_parquet(PROC / "base_governo.parquet")

    def na_base(p, d):
        b = base[base["partido"] == p]
        return bool(((b["inicio"] <= d) & (d < b["fim"])).any())

    campo = pd.Series("sem_relator", index=x.index)
    campo[tem_relator] = "sem_campo"
    com_partido = tem_relator & (x["partido_relator"] != "")
    campo[com_partido] = ["base" if na_base(p, d) else "oposicao"
                          for p, d in zip(x.loc[com_partido, "partido_relator"], dia[com_partido])]
    x["campo_relator"] = campo
    x["origem_partido_relator"] = origem
    saida = x[["id", "nomeAutor", "partido_relator", "origem_partido_relator", "campo_relator"]]
    saida = saida.rename(columns={"nomeAutor": "relator"})
    saida.to_parquet(SAIDA, index=False)

    pd.set_option("display.width", 200)
    print(f"Votações da P1: {len(x)}")
    print("\n== objeto votado × campo do relator")
    print(pd.crosstab(x["objeto_votado"].fillna("sem_documento"), x["campo_relator"], margins=True).to_string())
    print("\n== origem do partido do relator")
    print(x["origem_partido_relator"].value_counts().to_string())
    pr = x[x["periodo"] == "principal"]
    print("\n== fração nominal por campo do relator, período principal")
    print(pr.groupby("campo_relator")["nominal"].agg(votacoes="size", nominais="sum", taxa="mean").to_string())
    print(f"\nSalvo em {SAIDA.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
