"""Passo 1.8: partidos da base do governo em cada data e nos pares da P2 (D14, D23, D29).

Base = partidos com ministro filiado no gabinete (filiação pessoal do
ministro), mais o partido do vice-presidente. Ministro sem filiação não
leva partido para a base. Não entram cargos de segundo escalão, apoio
declarado nem a forma como o partido vota (seria circular com a P2, D14).

Fontes (passo 1.1d):
- 2003–2014: tabela do IPEA (Atlas do Estado Brasileiro), coluna "Partido
  do Ministro", com as datas de entrada e saída de cada ministro;
- 2015–2025: release do cabinet_compositions (Maciel), que já vem como
  conjuntos de partidos por período;
- vice-presidente: dados/manuais/vice_presidentes.csv, com fonte por linha.

Os nomes dos partidos são levados à linhagem (src/tcc/partidos.py) para
comparar com a sigla do deputado no voto, que muda com o tempo (PMDB e MDB,
PR e PL, DEM e PSL depois União).

Checagem: de 2015 a 2022 as duas fontes se sobrepõem; o script mostra em
quantos dias o conjunto de partidos com ministro coincide entre elas.

Entradas: dados/brutos/ministerios/ (passo 1.1d), dados/manuais/vice_presidentes.csv,
          dados/processados/posicao_partidos.parquet (passo 1.6).
Saídas: dados/processados/base_governo.parquet (um partido por linha, com o
        intervalo [inicio, fim) e a origem: ministro ou vice),
        dados/processados/posicao_partidos_base.parquet (pares do 1.6 com a
        coluna base_governo).

Uso:
    uv run python scripts/dados/08_composicao_ministerial.py
"""

import pandas as pd

from tcc.camara import RAIZ
from tcc.partidos import linhagem, linhagem_na_data
from tcc.periodos import governo
from tcc.votacoes import GRUPOS

PASTA = RAIZ / "dados" / "brutos" / "ministerios"
VICES = RAIZ / "dados" / "manuais" / "vice_presidentes.csv"
PARES = RAIZ / "dados" / "processados" / "posicao_partidos.parquet"
SAIDA_BASE = RAIZ / "dados" / "processados" / "base_governo.parquet"
SAIDA_PARES = RAIZ / "dados" / "processados" / "posicao_partidos_base.parquet"
INICIO, CORTE_FONTES, FIM = "2003-01-01", "2015-01-01", "2026-01-01"
SEM_PARTIDO_IPEA = {"sfp", ""}
NUCLEO_P1 = ["PL", "MPV"]


def ministros_ipea() -> pd.DataFrame:
    """Um ministro filiado por linha: partido (linhagem), inicio, fim."""
    r = pd.read_csv(PASTA / "ipea_partido_gabinete_ministerio.csv", sep=";", encoding="utf-8-sig",
                    dtype=str, keep_default_na=False, header=None, skiprows=1)
    r.columns = ["governo", "gov_inicio", "gov_fim", "classe", "ministerio", "partido_pasta",
                 "ministro", "inicio", "fim", "partido_ministro"]
    r = r[~r["partido_ministro"].str.strip().isin(SEM_PARTIDO_IPEA)].copy()
    for c in ["inicio", "fim"]:
        r[c] = pd.to_datetime(r[c], format="%d/%m/%Y", errors="coerce").dt.strftime("%Y-%m-%d")
    r = r[r["inicio"].notna() & r["fim"].notna()]
    r["partido"] = r["partido_ministro"].map(linhagem)
    return r[["partido", "inicio", "fim", "ministro", "ministerio"]]


def conjuntos_por_dia(intervalos: pd.DataFrame, inicio: str, fim: str) -> pd.Series:
    """Conjunto de partidos em cada dia de [inicio, fim), a partir de intervalos [inicio, fim).

    DEM e PSL viram União nos dias a partir da fusão (linhagem_na_data).
    """
    dias = pd.date_range(inicio, fim, inclusive="left").strftime("%Y-%m-%d")
    conj = {d: set() for d in dias}
    for p, a, b in zip(intervalos["partido"], intervalos["inicio"], intervalos["fim"]):
        a, b = max(a, inicio), min(b, fim)
        if a >= b:
            continue
        for d in pd.date_range(a, b, inclusive="left").strftime("%Y-%m-%d"):
            conj[d].add(linhagem_na_data(p, d))
    return pd.Series(conj)


def periodos_maciel() -> pd.DataFrame:
    """Um partido por linha e período do cabinet_compositions, em linhagem."""
    m = pd.read_csv(PASTA / "maciel_cabinet_periods.csv", dtype=str, keep_default_na=False)
    linhas = [(linhagem(p), r.start_inclusive, r.end_exclusive)
              for r in m.itertuples() for p in r.party_set.split(";") if p]
    return pd.DataFrame(linhas, columns=["partido", "inicio", "fim"])


def compactar(dias: pd.Series, origem: str) -> pd.DataFrame:
    """Dias consecutivos com o mesmo partido viram um intervalo [inicio, fim)."""
    linhas = []
    for p in sorted(set().union(*dias)):
        dentro = dias.map(lambda s: p in s)
        ini = None
        for d, v in dentro.items():
            if v and ini is None:
                ini = d
            if not v and ini is not None:
                linhas.append((p, ini, d, origem))
                ini = None
        if ini is not None:
            linhas.append((p, ini, (pd.Timestamp(dentro.index[-1]) + pd.Timedelta(days=1)).strftime("%Y-%m-%d"), origem))
    return pd.DataFrame(linhas, columns=["partido", "inicio", "fim", "origem"])


def main() -> None:
    ipea = ministros_ipea()
    maciel = periodos_maciel()
    vices = pd.read_csv(VICES, dtype=str)
    vices["partido"] = vices["partido"].map(linhagem)

    dias_ipea = conjuntos_por_dia(ipea, INICIO, CORTE_FONTES)
    dias_maciel = conjuntos_por_dia(maciel, CORTE_FONTES, FIM)
    ministros = pd.concat([dias_ipea, dias_maciel])
    dias_vice = conjuntos_por_dia(vices, INICIO, FIM)
    base = pd.concat([compactar(ministros, "ministro"), compactar(dias_vice, "vice")], ignore_index=True)
    base.to_parquet(SAIDA_BASE, index=False)

    pd.set_option("display.width", 200)
    # Checagem nas datas em que as duas fontes existem (IPEA até 2022).
    sobrep_ipea = conjuntos_por_dia(ipea, CORTE_FONTES, "2023-01-01")
    sobrep_maciel = dias_maciel[sobrep_ipea.index]
    iguais = pd.Series([a == b for a, b in zip(sobrep_ipea, sobrep_maciel)], index=sobrep_ipea.index)
    print(f"== checagem IPEA × cabinet_compositions, 2015–2022: conjuntos iguais em "
          f"{iguais.mean():.1%} dos {len(iguais)} dias")
    dif = pd.DataFrame({"so_ipea": [sorted(a - b) for a, b in zip(sobrep_ipea, sobrep_maciel)],
                        "so_maciel": [sorted(b - a) for a, b in zip(sobrep_ipea, sobrep_maciel)]},
                       index=sobrep_ipea.index)
    dif = dif[~iguais]
    if len(dif):
        chave = dif["so_ipea"].map(",".join) + " | " + dif["so_maciel"].map(",".join)
        print("dias por diferença (só no IPEA | só no cabinet_compositions):")
        print(chave.value_counts().head(15).to_string())

    so_vice = [(p, a, b) for p, a, b in zip(vices["partido"], vices["inicio"], vices["fim"])]
    print("\n== partido do vice sem ministro filiado")
    for p, a, b in so_vice:
        dias = [d for d in ministros.index if a <= d < b]
        sem = sum(p not in ministros[d] for d in dias)
        if sem:
            print(f"  {p}: {sem} de {len(dias)} dias de {a} a {b}")

    print("\n== partidos na base por governo (dias com ministro filiado ou vice)")
    todos = pd.Series({d: ministros[d] | dias_vice.get(d, set()) for d in ministros.index})
    gov = governo(pd.to_datetime(pd.Series(todos.index)))
    tab = (pd.DataFrame({"governo": gov.values, "partidos": todos.values})
           .explode("partidos").groupby(["governo", "partidos"], observed=True).size().rename("dias").reset_index())
    for g, ps in tab.groupby("governo", observed=True)["partidos"]:
        print(f"  {g}: {', '.join(sorted(ps))}")

    pares = pd.read_parquet(PARES)
    data = pd.to_datetime(pares["data"]).dt.strftime("%Y-%m-%d")
    part = [linhagem_na_data(p, d) for p, d in zip(pares["partido"], data)]
    pares["base_governo"] = [p in todos.get(d, set()) for p, d in zip(part, data)]
    # Quanto a troca de fonte em 2015 importa: nos pares de 2015–2022, a base
    # pelo IPEA no lugar do cabinet_compositions.
    sob = (data >= CORTE_FONTES) & (data < "2023-01-01")
    pelo_ipea = pd.Series([p in sobrep_ipea.get(d, set()) | dias_vice.get(d, set()) for p, d in zip(part, data)],
                          index=pares.index)
    tp = sob & (pares["grupo"] == "texto_principal")
    print(f"\n== pares de texto principal de 2015–2022 cuja base mudaria com o IPEA: "
          f"{(pelo_ipea[tp] != pares.loc[tp, 'base_governo']).sum()} de {tp.sum()}")
    pares.to_parquet(SAIDA_PARES, index=False)
    print("\n== pares (partido, votação) na base, por grupo")
    print(pares.groupby("grupo")["base_governo"].agg(pares="size", na_base="sum").reindex(GRUPOS).to_string())
    nuc = pares[(pares["grupo"] == "texto_principal") & pares["sigla"].isin(NUCLEO_P1)]
    print("\n== texto principal do núcleo: posição por campo")
    print(pd.crosstab(nuc["base_governo"].map({True: "base", False: "fora da base"}), nuc["posicao"]).to_string())
    print(f"\nSalvo em {SAIDA_BASE.relative_to(RAIZ)} e {SAIDA_PARES.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
