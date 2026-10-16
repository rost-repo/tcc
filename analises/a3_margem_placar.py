"""A3: quão disputadas são as votações nominais?

A P1 usa "foi a voto nominal" como rótulo de disputa. Mas uma votação pode
ir a voto nominal e terminar quase unânime (alguém pediu o registro, não
houve divisão real). Esta análise mede o tamanho da minoria no placar para
saber quanto do rótulo nominal é disputa de fato.

Universo: votações de texto principal do Plenário que foram nominais
(regra de tipo VERSÃO 0, não validada; nominal pelo critério D16), 2003–2025.
Período principal da P1 = 2015–2025 (D17).

Placar: votosSim e votosNao dos campos. Nas 20 nominais só pela descrição
(D16), o placar é lido do texto ("Sim: 254; Não: 31; ..."); quando "Não"
não aparece, conta como zero.

Minoria = votos do lado perdedor / (Sim + Não), em %. Abstenções e
obstrução (votosOutros) ficam fora da conta e são reportadas à parte.
Faixas: abaixo de 1% e de 2,5% são os cortes de quase unanimidade da D13
(Kornilova et al. 2018; Zucco & Lauderdale 2011).

Entradas: dados/brutos/votacoes (passo 1) e dados/brutos/proposicoes (1.1b).
Saídas: dados/processados/analises/a3/*.csv

Uso:
    uv run python analises/a3_margem_placar.py
"""

import pandas as pd

from tcc.camara import RAIZ
from tcc.periodos import ORDEM
from tcc.universo import NUCLEO_P1, carregar_plenario

SAIDA = RAIZ / "dados" / "processados" / "analises" / "a3"
FAIXAS = [0, 1, 2.5, 10, 25, 50.01]
ROTULOS = ["< 1%", "1% a 2,5%", "2,5% a 10%", "10% a 25%", "25% a 50%"]


def placar(tp: pd.DataFrame) -> pd.DataFrame:
    """Sim, Não e Outros de cada votação, dos campos ou da descrição."""
    num = lambda c: pd.to_numeric(tp[c].replace("", "0"))
    sim, nao, outros = num("votosSim"), num("votosNao"), num("votosOutros")
    desc = tp["origem_nominal"] == "descricao"
    d_sim = tp["descricao"].str.extract(r"(?i)sim:\s*(\d+)")[0]
    d_nao = tp["descricao"].str.extract(r"(?i)n[ãa]o:\s*(\d+)")[0]
    d_tot = tp["descricao"].str.extract(r"(?i)total:\s*(\d+)")[0]
    sim = sim.where(~desc, pd.to_numeric(d_sim).fillna(0))
    nao = nao.where(~desc, pd.to_numeric(d_nao).fillna(0))
    outros = outros.where(~desc, (pd.to_numeric(d_tot) - sim - nao).fillna(0))
    return tp.assign(sim=sim.astype(int), nao=nao.astype(int), outros=outros.astype(int))


def grupo_tipo(tipo_prop: pd.Series) -> pd.Series:
    g = pd.Series("outros (PDC/PDL, PRC, MSC, sem proposição)", index=tipo_prop.index)
    g[tipo_prop.isin(NUCLEO_P1)] = "núcleo P1 (PL, MPV)"
    g[tipo_prop.isin(["PEC", "PLP"])] = "PEC e PLP"
    return g


def faixas(df: pd.DataFrame, por=None) -> pd.DataFrame:
    """Contagem e % de votações por faixa de minoria."""
    if por is None:
        t = df["faixa"].value_counts().reindex(ROTULOS, fill_value=0).to_frame("votacoes")
    else:
        t = df.groupby(por, observed=True)["faixa"].value_counts().unstack("faixa", fill_value=0)
        t = t.reindex(columns=ROTULOS, fill_value=0).stack().to_frame("votacoes")
    tot = t.groupby(level=list(range(t.index.nlevels - 1)) if por is not None else None)["votacoes"].transform("sum") \
        if por is not None else t["votacoes"].sum()
    t["pct"] = (100 * t["votacoes"] / tot).round(1)
    return t


def resumo(df: pd.DataFrame, por) -> pd.DataFrame:
    g = df.groupby(por, observed=True)
    r = g.agg(
        nominais=("minoria_pct", "size"),
        minoria_mediana=("minoria_pct", "median"),
        quase_unanime_1=("minoria_pct", lambda s: (s < 1).sum()),
        quase_unanime_2_5=("minoria_pct", lambda s: (s < 2.5).sum()),
        rejeitadas=("aprovacao", lambda s: (s == "0").sum()),
        outros_mediana=("outros", "median"),
    )
    r["pct_abaixo_2_5"] = (100 * r["quase_unanime_2_5"] / r["nominais"]).round(1)
    r["minoria_mediana"] = r["minoria_mediana"].round(1)
    return r


def main() -> None:
    vot = carregar_plenario()
    tp = vot[(vot["tipo_votacao"] == "texto_principal") & vot["nominal"]].copy()
    tp = placar(tp)
    tp["grupo_tipo"] = grupo_tipo(tp["tipo_prop"])
    tp["ano"] = tp["data"].dt.year
    tp["periodo"] = tp["ano"].map(lambda a: "2015–2025" if a >= 2015 else "2003–2014")
    tp["minoria_pct"] = 100 * tp[["sim", "nao"]].min(axis=1) / (tp["sim"] + tp["nao"])
    tp["faixa"] = pd.cut(tp["minoria_pct"], FAIXAS, right=False, labels=ROTULOS)
    nucleo = tp[tp["grupo_tipo"] == "núcleo P1 (PL, MPV)"]
    principal = nucleo[nucleo["periodo"] == "2015–2025"]

    resultados = {
        "por_votacao": tp[["id", "data", "governo", "tipo_prop", "grupo_tipo", "origem_nominal", "aprovacao",
                           "sim", "nao", "outros", "minoria_pct", "faixa", "descricao"]].set_index("id"),
        "resumo_por_grupo_tipo": resumo(tp, "grupo_tipo"),
        "resumo_nucleo_por_periodo": resumo(nucleo, "periodo"),
        "resumo_nucleo_por_governo": resumo(nucleo, "governo"),
        "resumo_nucleo_por_ano": resumo(nucleo, "ano"),
        "faixas_por_grupo_tipo": faixas(tp, "grupo_tipo"),
        "faixas_nucleo_2015_2025": faixas(principal),
        "faixas_nucleo_por_governo": faixas(nucleo, "governo"),
    }

    SAIDA.mkdir(parents=True, exist_ok=True)
    for nome, tabela in resultados.items():
        tabela.to_csv(SAIDA / f"{nome}.csv")

    pd.set_option("display.width", 200)
    print(f"Nominais de texto principal: {len(tp)} (placar da descrição em {(tp['origem_nominal'] == 'descricao').sum()})")
    print(f"Núcleo P1: {len(nucleo)}, das quais {len(principal)} em 2015–2025")
    for nome in ["resumo_por_grupo_tipo", "resumo_nucleo_por_periodo", "resumo_nucleo_por_governo"]:
        t = resultados[nome]
        if nome == "resumo_nucleo_por_governo":
            t = t.reindex(ORDEM)
        print(f"\n== {nome}")
        print(t.to_string())
    print("\n== faixas da minoria, núcleo P1, 2015–2025")
    print(resultados["faixas_nucleo_2015_2025"].to_string())
    print("\n== faixas da minoria por grupo de tipo (% dentro do grupo)")
    print(resultados["faixas_por_grupo_tipo"]["pct"].unstack("faixa").to_string())
    print("\n== % abaixo de 2,5% por ano, núcleo P1")
    print(resultados["resumo_nucleo_por_ano"][["nominais", "quase_unanime_2_5", "pct_abaixo_2_5", "minoria_mediana"]].to_string())


if __name__ == "__main__":
    main()
