"""Passo 1.9: conferência final da etapa 1 e tabelas de saída da P1 e da P2.

Junta o que os passos 1.3 a 1.8 produziram nas duas tabelas que as etapas
seguintes usam, e confere a base:

- P1 (dados/processados/p1_votacoes.parquet): uma linha por votação de
  texto principal do núcleo (PL e MPV, D18 e D19), simbólicas e nominais,
  com o rótulo principal (nominal, D26), o rótulo de robustez (a proposição
  teve votação nominal de mérito, texto principal ou destaque/emenda, no
  mesmo dia, D26), a marca de quase unânime (D13), o período (principal
  2015–2025 ou secundário 2003–2014, D17) e os dados da proposição.
- P2 (dados/processados/p2_pares.parquet): os pares (partido, votação) das
  nominais da P1, com a posição (D27), a coesão, a base do governo (D23) e
  a marca de quase unânime da votação.

Conferências impressas: o funil de contagens; a tabela por ano; ids únicos;
placar dos campos contra a soma dos votos por deputado; proposições com
mais de uma votação de texto principal; cobertura de proposição e de base.

Entradas: dados/processados/votacoes_marcadas.parquet (1.7) e
          dados/processados/posicao_partidos_base.parquet (1.8).
Saídas: dados/processados/p1_votacoes.parquet, dados/processados/p2_pares.parquet

Uso:
    uv run python scripts/dados/09_contagens.py
"""

import pandas as pd

from tcc.camara import RAIZ, ler_votos

VOT = RAIZ / "dados" / "processados" / "votacoes_marcadas.parquet"
PARES = RAIZ / "dados" / "processados" / "posicao_partidos_base.parquet"
SAIDA_P1 = RAIZ / "dados" / "processados" / "p1_votacoes.parquet"
SAIDA_P2 = RAIZ / "dados" / "processados" / "p2_pares.parquet"
NUCLEO_P1 = ["PL", "MPV"]
ANOS = range(2003, 2026)
INICIO_PRINCIPAL = 2015
COLUNAS_P1 = ["id", "data", "ano", "governo", "periodo", "proposicao_id", "sigla", "numero", "ano_prop",
              "titulo", "ementa", "descricao", "aprovacao", "nominal", "origem_nominal",
              "merito_nominal_mesmo_dia", "minoria_pct", "quase_unanime", "quase_unanime_1"]


def main() -> None:
    vot = pd.read_parquet(VOT)
    pares = pd.read_parquet(PARES)
    vot["periodo"] = vot["ano"].ge(INICIO_PRINCIPAL).map({True: "principal", False: "secundario"})
    vot["dia"] = vot["data"].dt.strftime("%Y-%m-%d")

    merito_nom = vot[vot["nominal"] & vot["grupo"].isin(["texto_principal", "merito_outro"])]
    chaves = set(zip(merito_nom["proposicao_id"], merito_nom["dia"]))
    vot["merito_nominal_mesmo_dia"] = [(p, d) in chaves for p, d in zip(vot["proposicao_id"], vot["dia"])]

    p1 = vot[(vot["grupo"] == "texto_principal") & vot["sigla"].isin(NUCLEO_P1)][COLUNAS_P1]
    p1.to_parquet(SAIDA_P1, index=False)
    p2 = pares[pares["id"].isin(p1.loc[p1["nominal"], "id"])].merge(
        p1[["id", "periodo", "quase_unanime", "quase_unanime_1"]], on="id")
    p2.to_parquet(SAIDA_P2, index=False)

    pd.set_option("display.width", 200)
    tp = vot[vot["grupo"] == "texto_principal"]
    princ = p1[p1["periodo"] == "principal"]
    print("== funil")
    funil = [
        ("votações do Plenário, 2003–2025", len(vot), vot["nominal"].sum()),
        ("texto principal", len(tp), tp["nominal"].sum()),
        ("núcleo da P1 (PL e MPV)", len(p1), p1["nominal"].sum()),
        ("núcleo, período principal 2015–2025", len(princ), princ["nominal"].sum()),
        ("núcleo, principal, sem quase unânimes", (~princ["quase_unanime"].fillna(False).astype(bool)).sum(),
         (princ["nominal"] & ~princ["quase_unanime"].fillna(False).astype(bool)).sum()),
    ]
    print(pd.DataFrame(funil, columns=["recorte", "votações", "nominais"]).to_string(index=False))

    print("\n== P1 por ano (núcleo)")
    g = p1.groupby("ano")
    por_ano = pd.DataFrame({
        "votações": g.size(), "nominais": g["nominal"].sum(),
        "% nominal": (100 * g["nominal"].mean()).round(1),
        "robustez (mérito nominal no dia)": g["merito_nominal_mesmo_dia"].sum(),
        "quase unânimes": g["quase_unanime"].sum().astype(int),
    })
    pg = p2.groupby("ano")
    por_ano["pares P2"] = pg.size()
    por_ano["% pares na base"] = (100 * pg["base_governo"].mean()).round(1)
    print(por_ano.fillna(0).astype({"pares P2": int}).to_string())

    print("\n== P2: pares por período")
    print(p2.groupby("periodo").agg(votacoes=("id", "nunique"), pares=("id", "size"),
                                    na_base=("base_governo", "sum")).to_string())

    print("\n== conferências")
    print(f"ids de votação únicos: {vot['id'].is_unique}; pares (partido, votação) únicos: "
          f"{not pares.duplicated(['id', 'partido']).any()}")
    com_votos = vot[vot["origem_nominal"] == "campos"]
    votos = pd.concat([ler_votos(a, ["idVotacao", "voto"]) for a in ANOS], ignore_index=True)
    votos = votos[votos["idVotacao"].isin(com_votos["id"])]
    soma = pd.crosstab(votos["idVotacao"], votos["voto"]).rename(columns={"Sim": "sim_dep", "Não": "nao_dep"})
    cmp = com_votos.join(soma[["sim_dep", "nao_dep"]], on="id", how="inner")
    igual = (cmp["sim"] == cmp["sim_dep"]) & (cmp["nao"] == cmp["nao_dep"])
    print(f"placar dos campos (Sim e Não) = contagem no arquivo de votos por deputado: {igual.mean():.1%} "
          f"de {len(cmp)} nominais; diferentes: {(~igual).sum()}, maior diferença de Sim: "
          f"{(cmp['sim'] - cmp['sim_dep']).abs().max():.0f}")
    n_tp = p1.groupby("proposicao_id").size()
    print(f"proposições do núcleo: {len(n_tp)}; com mais de uma votação de texto principal: {(n_tp > 1).sum()} "
          f"(máximo {n_tp.max()})")
    print(f"P1 sem proposição: {p1['proposicao_id'].isna().sum()}; P2 sem base calculada: "
          f"{p2['base_governo'].isna().sum()}; nominais da P1 sem pares: "
          f"{(~p1.loc[p1['nominal'], 'id'].isin(p2['id'])).sum()}")
    print(f"\nSalvo em {SAIDA_P1.relative_to(RAIZ)} e {SAIDA_P2.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
