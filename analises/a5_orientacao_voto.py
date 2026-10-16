"""A5: orientação da bancada × voto individual.

Serve à P2: antes de usar a orientação como rótulo, ver o quanto ela cobre
as votações, o quanto os deputados seguem a orientação e como votam os
partidos que não orientam (se votam em bloco, a posição deles vale igual).

Universo: votações nominais de texto principal do Plenário com votos por
deputado (regra de tipo VERSÃO 0, não validada; nominal pelo critério D16),
2003–2025. Inclui PEC e PLP, que ficam na P2 (D19).

Ligação orientação → partido (versão exploratória; a normalização de
verdade é o passo 1.6):
- partido: a sigla da bancada é a sigla de um partido (com apelidos como
  "Republican" → REPUBLICANOS e "Solidaried" → SOLIDARIEDADE);
- federação: "Fdr PT-PCdoB-PV" vale para cada partido listado;
- bloco: o nome do bloco ("Bl MdbPsdRepPode", "PmdbPtbPscPtc") é quebrado
  nas siglas que o compõem. Nomes truncados ("...") cobrem só os partidos
  listados;
- liderança: Governo, Maioria, Minoria e Oposição não são partido e ficam
  de fora da ligação; a orientação do Governo é contada à parte.
Quando um partido tem orientação própria e também pelo bloco, vale a
própria (partido > federação > bloco).

Partido do deputado: o do arquivo de votos (deputado_siglaPartido).

Medidas por par (partido, votação):
- disciplina: entre os votos Sim e Não do partido, a fração que segue a
  orientação, quando ela é Sim ou Não;
- maioria contra: a maioria do partido votou o contrário da orientação;
- coesão (índice de Rice): |Sim − Não| / (Sim + Não), de 0 (dividido ao
  meio) a 1 (todos iguais). Para partidos sem orientação, Liberado ou vazio,
  é a medida de se o partido teve posição mesmo sem orientar.

Ausências: os arquivos não trazem a lista de deputados em exercício em
cada data, então não dá para contar ausentes. Fica só o número de
deputados que registraram voto em cada votação.

Entradas: dados/brutos/votacoes (passo 1), dados/brutos/proposicoes (1.1b)
e dados/brutos/votos (1.1c).
Saídas: dados/processados/analises/a5/*.csv

Uso:
    uv run python analises/a5_orientacao_voto.py
"""

import re

import pandas as pd

from tcc.camara import RAIZ, ler_anual, ler_votos
from tcc.periodos import ORDEM
from tcc.universo import NUCLEO_P1, carregar_plenario

SAIDA = RAIZ / "dados" / "processados" / "analises" / "a5"
MIN_PARES = 100  # partidos com menos pares aparecem só no CSV

LIDERANCAS = {"GOVERNO", "GOV.", "MAIORIA", "MINORIA", "OPOSIÇÃO"}
# Apelidos de sigla (bancada e deputado) para uma sigla canônica.
APELIDOS = {
    "REPUBLICAN": "REPUBLICANOS", "SOLIDARIED": "SOLIDARIEDADE", "SD": "SOLIDARIEDADE",
    "SDD": "SOLIDARIEDADE", "PODEMOS": "PODE", "PATRI": "PATRIOTA", "CIDADAN": "CIDADANIA",
    "UNIAO": "UNIÃO",
}
# Pedaços de nome de bloco que não são a sigla inteira.
PEDACOS_BLOCO = {
    "AVAN": "AVANTE", "SOLID": "SOLIDARIEDADE", "REP": "REPUBLICANOS", "UNI": "UNIÃO",
    "CID": "CIDADANIA", "NOVO": "NOVO",
}
FEDERACOES_EM_BLOCO = {"FDRPT": ["PT", "PCDOB", "PV"], "FDRPSDB": ["PSDB", "CIDADANIA"],
                       "FDRPSOL": ["PSOL", "REDE"]}


def canonica(sigla: str) -> str:
    s = sigla.strip().upper()
    return APELIDOS.get(s, s)


def partidos_da_bancada(bancada: str) -> tuple[str, list[str]]:
    """Fonte da orientação e os partidos a que ela se aplica."""
    b = bancada.strip()
    if b.upper() in LIDERANCAS or b == "":
        return "liderança", []
    if b.startswith("Fdr "):
        return "federação", [canonica(p) for p in b[4:].split("-")]
    if "/" in b:
        return "bloco", [canonica(p) for p in b.split("/")]
    if canonica(b) == canonica(b).upper() and re.fullmatch(r"[A-ZÃ.]+|PCdoB|PTdoB", b, re.IGNORECASE) \
            and not re.search(r"[a-z][A-Z]", b.replace("PCdoB", "X").replace("PTdoB", "X")):
        return "partido", [canonica(b)]
    # Bloco: quebra o nome nas siglas (CamelCase), com e sem o prefixo "Bl ".
    nome = b.removeprefix("Bl ").rstrip(".")
    if nome == "Bloco Parlamentar":
        return "bloco", []
    pedacos = re.findall(r"PCdoB|PTdoB|Pcdob|Ptdob|Fdr[A-Z][A-Za-z]*?(?=[A-Z][a-z]|$)|[A-Z][a-z]*", nome)
    partidos = []
    for p in pedacos:
        up = p.upper()
        if up in FEDERACOES_EM_BLOCO:
            partidos += FEDERACOES_EM_BLOCO[up]
        else:
            partidos.append(canonica(PEDACOS_BLOCO.get(up, up)))
    return "bloco", partidos


def orientacoes_por_partido(ids: pd.Series, anos) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Orientação de cada partido em cada votação, com a fonte, e a do Governo."""
    o = pd.concat([ler_anual("votacoesOrientacoes", a) for a in anos], ignore_index=True)
    o = o[o["idVotacao"].isin(ids)]
    gov = o[o["siglaBancada"].str.upper().isin({"GOVERNO", "GOV."})][["idVotacao", "orientacao"]]
    linhas = []
    for r in o.itertuples():
        fonte, partidos = partidos_da_bancada(r.siglaBancada)
        for p in partidos:
            linhas.append((r.idVotacao, p, r.orientacao, fonte, r.siglaBancada))
    lig = pd.DataFrame(linhas, columns=["idVotacao", "partido", "orientacao", "fonte", "bancada"])
    prioridade = {"partido": 0, "federação": 1, "bloco": 2}
    lig["prio"] = lig["fonte"].map(prioridade)
    lig = lig.sort_values("prio").drop_duplicates(["idVotacao", "partido"]).drop(columns="prio")
    return lig, gov.drop_duplicates("idVotacao")


def votos_por_partido(ids: pd.Series, anos) -> pd.DataFrame:
    partes = []
    for ano in anos:
        v = ler_votos(ano, ["idVotacao", "voto", "deputado_siglaPartido"])
        partes.append(v[v["idVotacao"].isin(ids)])
    v = pd.concat(partes, ignore_index=True)
    v["partido"] = v["deputado_siglaPartido"].map(canonica)
    t = pd.crosstab([v["idVotacao"], v["partido"]], v["voto"])
    t = t.rename(columns={"Sim": "sim", "Não": "nao", "Obstrução": "obstrucao", "Abstenção": "abstencao",
                          "Artigo 17": "art17"})
    for c in ["sim", "nao", "obstrucao", "abstencao", "art17"]:
        if c not in t:
            t[c] = 0
    return t[["sim", "nao", "obstrucao", "abstencao", "art17"]].reset_index()


def grupo_tipo(tipo_prop: pd.Series) -> pd.Series:
    g = pd.Series("outros", index=tipo_prop.index)
    g[tipo_prop.isin(NUCLEO_P1)] = "núcleo P1 (PL, MPV)"
    g[tipo_prop.isin(["PEC", "PLP"])] = "PEC e PLP"
    return g


def main() -> None:
    vot = carregar_plenario()
    tp = vot[(vot["tipo_votacao"] == "texto_principal") & (vot["origem_nominal"] == "campos")].copy()
    tp["ano"] = tp["data"].dt.year
    tp["grupo_tipo"] = grupo_tipo(tp["tipo_prop"])
    anos = sorted(tp["ano"].unique())

    lig, gov = orientacoes_por_partido(tp["id"], anos)
    vp = votos_por_partido(tp["id"], anos)
    vp = vp[vp["partido"].isin(["", "S.PART."]) == False]  # noqa: E712 (sem partido fica de fora)
    pares = vp.merge(lig, on=["idVotacao", "partido"], how="left")
    pares["orientacao"] = pares["orientacao"].fillna("sem orientação")
    pares["fonte"] = pares["fonte"].fillna("sem orientação")
    pares.loc[pares["orientacao"] == "", "orientacao"] = "vazia"
    pares = pares.merge(tp[["id", "ano", "governo", "grupo_tipo"]], left_on="idVotacao", right_on="id")

    sn = pares["sim"] + pares["nao"]
    pares["rice"] = ((pares["sim"] - pares["nao"]).abs() / sn).where(sn > 0)
    orient_sn = pares["orientacao"].isin(["Sim", "Não"])
    segue = pares["sim"].where(pares["orientacao"] == "Sim", pares["nao"])
    contra = pares["nao"].where(pares["orientacao"] == "Sim", pares["sim"])
    pares["disciplina"] = (segue / sn).where(orient_sn & (sn > 0))
    pares["maioria_contra"] = (contra > segue) & orient_sn
    pares["deputados"] = pares[["sim", "nao", "obstrucao", "abstencao", "art17"]].sum(axis=1)

    # Por votação
    pv = pares.groupby("idVotacao").agg(
        partidos=("partido", "size"),
        com_orientacao=("fonte", lambda s: (s != "sem orientação").sum()),
        deputados=("deputados", "sum"),
    )
    pv = pv.join(tp.set_index("id")[["ano", "governo", "grupo_tipo"]])
    pv["tem_governo"] = pv.index.isin(gov["idVotacao"])
    pv = pv.join(gov.set_index("idVotacao")["orientacao"].rename("orientacao_governo"))

    por_ano = pv.groupby("ano").agg(
        votacoes=("partidos", "size"),
        deputados_media=("deputados", "mean"),
        partidos_media=("partidos", "mean"),
        pct_partidos_com_orientacao=("com_orientacao", "sum"),
        pct_com_governo=("tem_governo", "mean"),
    )
    por_ano["pct_partidos_com_orientacao"] = (100 * por_ano["pct_partidos_com_orientacao"]
                                              / pv.groupby("ano")["partidos"].sum()).round(1)
    por_ano["pct_com_governo"] = (100 * por_ano["pct_com_governo"]).round(1)
    por_ano[["deputados_media", "partidos_media"]] = por_ano[["deputados_media", "partidos_media"]].round(1)

    fonte_por_ano = pd.crosstab(pares["ano"], pares["fonte"], normalize="index").mul(100).round(1)
    valor_orientacao = pd.crosstab(pares["grupo_tipo"], pares["orientacao"], normalize="index").mul(100).round(1)

    com = pares[orient_sn]
    disciplina_geral = com.groupby("grupo_tipo").agg(
        pares=("disciplina", "size"),
        disciplina_media=("disciplina", "mean"),
        pct_disciplina_100=("disciplina", lambda s: (s == 1).mean()),
        maioria_contra=("maioria_contra", "sum"),
    )
    disciplina_por_ano = com.groupby("ano").agg(
        pares=("disciplina", "size"),
        disciplina_media=("disciplina", "mean"),
        maioria_contra=("maioria_contra", "sum"),
    )
    disciplina_por_partido = com[com["ano"] >= 2015].groupby("partido").agg(
        pares=("disciplina", "size"),
        disciplina_media=("disciplina", "mean"),
        maioria_contra=("maioria_contra", "sum"),
    ).sort_values("pares", ascending=False)
    for t in [disciplina_geral, disciplina_por_ano, disciplina_por_partido]:
        t["disciplina_media"] = (100 * t["disciplina_media"]).round(1)
    disciplina_geral["pct_disciplina_100"] = (100 * disciplina_geral["pct_disciplina_100"]).round(1)

    sem = pares[~orient_sn & (sn > 0)]
    coesao_sem_orientacao = sem.groupby("orientacao").agg(
        pares=("rice", "size"),
        rice_mediana=("rice", "median"),
        pct_rice_acima_0_8=("rice", lambda s: (s >= 0.8).mean()),
    )
    coesao_sem_orientacao["pct_rice_acima_0_8"] = (100 * coesao_sem_orientacao["pct_rice_acima_0_8"]).round(1)
    coesao_sem_orientacao["rice_mediana"] = coesao_sem_orientacao["rice_mediana"].round(2)

    resultados = {
        "pares_partido_votacao": pares.drop(columns="id").set_index(["idVotacao", "partido"]),
        "por_votacao": pv,
        "cobertura_por_ano": por_ano,
        "fonte_da_orientacao_por_ano": fonte_por_ano,
        "valor_da_orientacao_por_grupo_tipo": valor_orientacao,
        "disciplina_por_grupo_tipo": disciplina_geral,
        "disciplina_por_ano": disciplina_por_ano,
        "disciplina_por_partido_2015_2025": disciplina_por_partido,
        "coesao_sem_orientacao_sim_nao": coesao_sem_orientacao,
        "maioria_contra_orientacao": pares[pares["maioria_contra"]].drop(columns="id")
        .set_index(["idVotacao", "partido"]),
        "bancadas_nao_ligadas": lig.groupby(["fonte", "bancada"]).size().rename("pares").to_frame(),
    }

    SAIDA.mkdir(parents=True, exist_ok=True)
    for nome, tabela in resultados.items():
        tabela.to_csv(SAIDA / f"{nome}.csv")

    pd.set_option("display.width", 200)
    print(f"Nominais de texto principal com votos por deputado: {len(tp)}")
    print(f"Pares (partido, votação): {len(pares)}")
    for nome in ["cobertura_por_ano", "fonte_da_orientacao_por_ano", "valor_da_orientacao_por_grupo_tipo",
                 "disciplina_por_grupo_tipo", "disciplina_por_ano", "coesao_sem_orientacao_sim_nao"]:
        print(f"\n== {nome}")
        print(resultados[nome].to_string())
    d = resultados["disciplina_por_partido_2015_2025"]
    print(f"\n== disciplina_por_partido_2015_2025 (partidos com {MIN_PARES}+ pares)")
    print(d[d["pares"] >= MIN_PARES].to_string())
    print(f"\nPares com a maioria contra a orientação: {pares['maioria_contra'].sum()} de {orient_sn.sum()}")


if __name__ == "__main__":
    main()
