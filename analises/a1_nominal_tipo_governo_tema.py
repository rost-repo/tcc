"""A1: fração de votações nominais por tipo de proposição, governo, urgência e tema.

Pergunta: o que muda a chance de uma votação de texto principal ir a voto
nominal? O que mudar muito a taxa precisa entrar no baseline da P1, senão o
texto "ganha" só por carregar essa informação.

Universo: votações do Plenário, 2003 a 2025, classificadas como texto
principal pela regra de tipo VERSÃO 0 (src/tcc/votacoes.py, ainda não
validada). Nominal pelo critério D16 (campos ou placar na descrição).

Definições:
- tipo: sigla da proposição vinculada (PDC e PDL juntos, porque PDL substituiu
  PDC em 2019). Quando a votação tem várias proposições vinculadas, usa a
  primeira de um tipo principal (PL, PLP, PEC, MPV, PLV, PDC, PDL, PRC).
- urgência prévia: existe votação de urgência aprovada no Plenário para a
  mesma proposição antes da votação analisada (requerimento aprovado ou
  alteração de regime por apensação). Só usa informação anterior ao voto.
  A categoria de urgência separa a urgência sem placar (simbólica ou
  unânime) da urgência que já foi a voto nominal; analisada só nos PL,
  porque MPs tramitam em urgência pela Constituição.
- núcleo da P1: PL e MPV (decisões D18 e D19); a quebra por ano mostra
  quando a taxa muda (hipótese: votação remota a partir de 2020).
- tema: temas da Câmara para a proposição; uma proposição com vários temas
  conta em cada um deles.

Entradas: dados/brutos/votacoes (passo 1) e dados/brutos/proposicoes (passo 1.1b).
Saídas: dados/processados/analises/a1/*.csv

Uso:
    uv run python analises/a1_nominal_tipo_governo_tema.py
"""

from pathlib import Path

import pandas as pd

from tcc.camara import RAIZ, ler_anual
from tcc.periodos import ORDEM, governo
from tcc.votacoes import classificar_v0, marcar_nominal

ANOS = range(2003, 2026)
PASTA_PROP = RAIZ / "dados" / "brutos" / "proposicoes"
SAIDA = RAIZ / "dados" / "processados" / "analises" / "a1"
TIPOS_PRINCIPAIS = ["PL", "PLP", "PEC", "MPV", "PLV", "PDC", "PDL", "PRC"]
# Núcleo da P1 (decisões D18 e D19): sem PEC/PLP (quórum) e sem decretos e resoluções.
# MSC fica fora: as 29 votações ligadas a MSC são, pela descrição, de projetos de
# decreto legislativo (a vinculação aponta a mensagem, não o PDC).
NUCLEO_P1 = ["PL", "MPV"]
MIN_TEMA = 20  # temas com menos votações aparecem só no CSV, não no resumo


def carregar() -> pd.DataFrame:
    vot = pd.concat([ler_anual("votacoes", a) for a in ANOS], ignore_index=True)
    vot = vot[vot["siglaOrgao"] == "PLEN"].copy()
    vot["tipo_votacao"] = classificar_v0(vot["descricao"])
    vot = marcar_nominal(vot)
    vot["data"] = pd.to_datetime(vot["data"])
    vot["governo"] = governo(vot["data"])

    prop = pd.concat([ler_anual("votacoesProposicoes", a) for a in ANOS], ignore_index=True)
    prop = prop[~prop["proposicao_id"].isin(["", "0"])].copy()
    prop["prioridade"] = (~prop["proposicao_siglaTipo"].isin(TIPOS_PRINCIPAIS)).astype(int)
    prop = prop.sort_values(["idVotacao", "prioridade"]).drop_duplicates("idVotacao")
    vot = vot.merge(
        prop[["idVotacao", "proposicao_id", "proposicao_siglaTipo"]],
        left_on="id", right_on="idVotacao", how="left",
    )
    vot["tipo_prop"] = vot["proposicao_siglaTipo"].replace({"PDC": "PDC/PDL", "PDL": "PDC/PDL"})
    return vot


def marcar_urgencia(vot: pd.DataFrame) -> pd.Series:
    """True quando houve urgência aprovada antes, para a mesma proposição."""
    urg = vot[(vot["tipo_votacao"] == "urgencia") & vot["proposicao_id"].notna()]
    primeira = urg.groupby("proposicao_id")["dataHoraRegistro"].min()
    momento = vot["dataHoraRegistro"].where(vot["dataHoraRegistro"] != "", vot["data"].dt.strftime("%Y-%m-%dT23:59:59"))
    anterior = vot["proposicao_id"].map(primeira)
    return anterior.notna() & (anterior < momento)


def categoria_urgencia(vot: pd.DataFrame) -> pd.Series:
    """Tipo de urgência anterior à votação, para a mesma proposição.

    - sem urgência prévia
    - urgência sem placar: aprovada por votação simbólica ou "por unanimidade"
    - urgência nominal: ao menos uma votação de urgência anterior teve placar
      (critério D16), ou seja, a disputa já apareceu antes do texto ir a voto
    """
    urg = vot[(vot["tipo_votacao"] == "urgencia") & vot["proposicao_id"].notna()]
    momento = vot["dataHoraRegistro"].where(vot["dataHoraRegistro"] != "", vot["data"].dt.strftime("%Y-%m-%dT23:59:59"))
    primeira = urg.groupby("proposicao_id")["dataHoraRegistro"].min()
    primeira_nominal = urg[urg["nominal"]].groupby("proposicao_id")["dataHoraRegistro"].min()
    qualquer = vot["proposicao_id"].map(primeira)
    nominal = vot["proposicao_id"].map(primeira_nominal)
    cat = pd.Series("sem urgência prévia", index=vot.index)
    cat[qualquer.notna() & (qualquer < momento)] = "urgência sem placar"
    cat[nominal.notna() & (nominal < momento)] = "urgência nominal"
    return cat


def temas() -> pd.DataFrame:
    arquivos = sorted(PASTA_PROP.glob("proposicoesTemas-*.csv"))
    t = pd.concat(
        [pd.read_csv(f, sep=";", encoding="utf-8-sig", dtype=str, keep_default_na=False) for f in arquivos],
        ignore_index=True,
    )
    t["proposicao_id"] = t["uriProposicao"].str.rsplit("/", n=1).str[-1]
    return t[["proposicao_id", "tema"]].drop_duplicates()


def taxa(df: pd.DataFrame, por) -> pd.DataFrame:
    g = df.groupby(por, observed=True)["nominal"].agg(votacoes="size", nominais="sum")
    g["pct_nominal"] = (100 * g["nominais"] / g["votacoes"]).round(1)
    return g


def main() -> None:
    vot = carregar()
    vot["urgencia_previa"] = marcar_urgencia(vot)
    vot["urgencia_categoria"] = categoria_urgencia(vot)
    tp = vot[vot["tipo_votacao"] == "texto_principal"].copy()
    tp["ano"] = tp["data"].dt.year
    nucleo = tp[tp["tipo_prop"].isin(NUCLEO_P1)]

    t = temas()
    tp_tema = tp.merge(t, on="proposicao_id", how="left")
    tp_tema["tema"] = tp_tema["tema"].replace("", pd.NA).fillna("(sem tema)")

    resultados = {
        "geral": taxa(tp.assign(todas="todas"), "todas"),
        "por_tipo": taxa(tp, "tipo_prop").sort_values("votacoes", ascending=False),
        "por_governo": taxa(tp, "governo"),
        "tipo_x_governo": taxa(tp, ["tipo_prop", "governo"]),
        "por_urgencia": taxa(tp, "urgencia_previa"),
        "urgencia_x_governo": taxa(tp, ["urgencia_previa", "governo"]),
        "por_tema": taxa(tp_tema, "tema").sort_values("votacoes", ascending=False),
        "por_tema_sem_pec_plp": taxa(tp_tema[~tp_tema["tipo_prop"].isin(["PEC", "PLP"])], "tema").sort_values("votacoes", ascending=False),
        "por_tema_nucleo_p1": taxa(tp_tema[tp_tema["tipo_prop"].isin(NUCLEO_P1)], "tema").sort_values("votacoes", ascending=False),
        "urgencia_categoria_pl": taxa(tp[tp["tipo_prop"] == "PL"], "urgencia_categoria"),
        "urgencia_categoria_pl_x_governo": taxa(tp[tp["tipo_prop"] == "PL"], ["urgencia_categoria", "governo"]),
        "urgencia_categoria_pl_2019_2025": taxa(tp[(tp["tipo_prop"] == "PL") & (tp["ano"] >= 2019)], "urgencia_categoria"),
        "por_ano": taxa(tp, "ano"),
        "nucleo_p1_por_ano": taxa(nucleo, "ano"),
        "origem_nominal": tp["origem_nominal"].value_counts().to_frame("votacoes"),
    }

    SAIDA.mkdir(parents=True, exist_ok=True)
    for nome, tabela in resultados.items():
        tabela.to_csv(SAIDA / f"{nome}.csv")

    pd.set_option("display.width", 200)
    pd.set_option("display.max_rows", 200)
    for nome, tabela in resultados.items():
        if nome == "tipo_x_governo":
            pv = tabela["pct_nominal"].unstack("governo").reindex(columns=ORDEM)
            n = tabela["votacoes"].unstack("governo").reindex(columns=ORDEM)
            print("\n== % nominal por tipo e governo (n entre parênteses)")
            print((pv.round(0).astype("Int64").astype(str) + "% (" + n.fillna(0).astype(int).astype(str) + ")").to_string())
        elif nome == "urgencia_categoria_pl_x_governo":
            print("\n== PL: % nominal por categoria de urgência e governo (n entre parênteses)")
            pv = tabela["pct_nominal"].unstack("governo").reindex(columns=ORDEM)
            n = tabela["votacoes"].unstack("governo").reindex(columns=ORDEM)
            print((pv.round(0).astype("Int64").astype(str) + "% (" + n.fillna(0).astype(int).astype(str) + ")").to_string())
        elif nome == "urgencia_x_governo":
            print("\n== % nominal por urgência prévia e governo")
            print(tabela["pct_nominal"].unstack("governo").reindex(columns=ORDEM).to_string())
        elif nome.startswith("por_tema"):
            print(f"\n== {nome} (só temas com {MIN_TEMA}+ votações)")
            print(tabela[tabela["votacoes"] >= MIN_TEMA].to_string())
        else:
            print(f"\n== {nome}")
            print(tabela.to_string())

    sem_prop = tp["proposicao_id"].isna().sum()
    sem_tema = (tp_tema.groupby("id")["tema"].first() == "(sem tema)").sum()
    print(f"\nTexto principal sem proposição vinculada: {sem_prop}; sem tema: {sem_tema}")


if __name__ == "__main__":
    main()
