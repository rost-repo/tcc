"""A2 (junta as antigas A2 e A4): quem costuma ser contestado?

Os dados abertos não dizem quem pediu a votação nominal (verificação,
requerimento ou acordo): nas 24.747 votações do Plenário, só 19 descrições
mencionam isso. Por isso o autor da proposição serve de proxy: projetos de
quem vão mais a voto nominal?

Universo: núcleo da P1 (PL e MPV), texto principal do Plenário pela regra de
tipo VERSÃO 0 (não validada), nominal pelo critério D16.

Autor: primeiro signatário (ordemAssinatura = 1) no arquivo de autores da
Câmara. MPV conta como autoria do Executivo. O partido do autor é o que
consta nesse arquivo, que pode ser o atual e não o da época; é uma limitação
desta versão. A versão por campo (base × oposição) espera a composição
ministerial (passo 1.8).

Entradas: dados/brutos/votacoes (passo 1) e dados/brutos/proposicoes (1.1b).
Saídas: dados/processados/analises/a2/*.csv

Uso:
    uv run python analises/a2_quem_e_contestado.py
"""

import pandas as pd

from tcc.camara import RAIZ
from tcc.periodos import ORDEM, partido_do_presidente
from tcc.universo import NUCLEO_P1, carregar_plenario, ler_proposicoes, taxa

SAIDA = RAIZ / "dados" / "processados" / "analises" / "a2"
MIN_PARTIDO = 15  # partidos com menos votações aparecem só no CSV


def autores_principais() -> pd.DataFrame:
    a = ler_proposicoes("proposicoesAutores")
    a = a[a["ordemAssinatura"] == "1"].drop_duplicates("idProposicao")
    return a.rename(columns={"idProposicao": "proposicao_id"})[
        ["proposicao_id", "tipoAutor", "siglaPartidoAutor"]
    ]


def grupo_autor(df: pd.DataFrame) -> pd.Series:
    pres = partido_do_presidente(df["data"])
    do_presidente = [
        bool(p) and s in p.split("|") for p, s in zip(pres, df["siglaPartidoAutor"].fillna(""))
    ]
    g = pd.Series("outros", index=df.index)
    deputado = df["tipoAutor"] == "Deputado(a)"
    g[deputado] = "deputado de outro partido"
    g[deputado & pd.Series(do_presidente, index=df.index)] = "deputado do partido do presidente"
    g[df["tipoAutor"] == "Senador(a)"] = "Senado"
    g[df["tipoAutor"].str.contains("Legislativo", na=False)] = "Senado"
    g[df["tipoAutor"].str.contains("COMISS", na=False)] = "comissão"
    g[(df["tipo_prop"] == "MPV") | (df["tipoAutor"] == "Órgão do Poder Executivo")] = "Executivo"
    return g


def main() -> None:
    vot = carregar_plenario()
    tp = vot[(vot["tipo_votacao"] == "texto_principal") & vot["tipo_prop"].isin(NUCLEO_P1)].copy()
    tp = tp.merge(autores_principais(), on="proposicao_id", how="left")
    tp["grupo_autor"] = grupo_autor(tp)
    tp["periodo"] = tp["data"].dt.year.map(lambda a: "2019–2025" if a >= 2019 else "2003–2018")
    dep = tp[tp["tipoAutor"] == "Deputado(a)"]

    resultados = {
        "por_grupo": taxa(tp, "grupo_autor").sort_values("votacoes", ascending=False),
        "grupo_x_periodo": taxa(tp, ["grupo_autor", "periodo"]),
        "grupo_x_governo": taxa(tp, ["grupo_autor", "governo"]),
        "partido_autor_2019_2025": taxa(dep[dep["periodo"] == "2019–2025"], "siglaPartidoAutor")
        .sort_values("votacoes", ascending=False),
        "partido_autor_x_governo": taxa(dep, ["siglaPartidoAutor", "governo"]),
    }

    SAIDA.mkdir(parents=True, exist_ok=True)
    for nome, tabela in resultados.items():
        tabela.to_csv(SAIDA / f"{nome}.csv")

    pd.set_option("display.width", 200)
    for nome, tabela in resultados.items():
        if nome == "grupo_x_governo":
            pv = tabela["pct_nominal"].unstack("governo").reindex(columns=ORDEM)
            n = tabela["votacoes"].unstack("governo").reindex(columns=ORDEM)
            print("\n== % nominal por grupo de autor e governo (n entre parênteses)")
            print((pv.round(0).astype("Int64").astype(str) + "% (" + n.fillna(0).astype(int).astype(str) + ")").to_string())
        elif nome == "grupo_x_periodo":
            print("\n== % nominal por grupo de autor e período")
            print(tabela.to_string())
        elif nome == "partido_autor_2019_2025":
            print(f"\n== deputados autores por partido, 2019–2025 (partidos com {MIN_PARTIDO}+ votações)")
            print(tabela[tabela["votacoes"] >= MIN_PARTIDO].to_string())
        elif nome == "partido_autor_x_governo":
            continue
        else:
            print(f"\n== {nome}")
            print(tabela.to_string())

    print(f"\nSem autor no arquivo: {tp['tipoAutor'].isna().sum()} de {len(tp)}")


if __name__ == "__main__":
    main()
