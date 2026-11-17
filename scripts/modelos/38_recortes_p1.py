"""Resultados complementares da P1: AUROC por ano, recortes do teste e ajuste fino com o período anterior.

Não treina nada: lê as previsões de teste já salvas (2019 a 2025, C pela AUROC) dos passos 5.5
(26, com e sem --rotulo merito) e do fine-tuning com mais dados (33 --antigos) e calcula:

1. AUROC de cada modelo em cada ano de teste (pontual), para a tabela e o gráfico por ano.
2. Recortes do teste, nos dois rótulos: AUROC média por ano dentro do recorte e ganho sobre os
   metadados, com IC 95% do bootstrap pareado por proposição (o mesmo de src/tcc/bootstrap.py,
   só com a AUROC, para caber no tempo). Os modelos são os do teste completo; só muda o
   conjunto de votações avaliado.
   - objeto votado: texto original (o projeto ou a MPV como editada) × texto reescrito na
     tramitação (substitutivo, PLV, subemenda substitutiva, emenda substitutiva ou aglutinativa);
   - tipo da proposição: PL × MPV;
   - sem quase unânimes (só no rótulo texto principal, onde a marca existe): o teste sem as
     nominais em que o lado perdedor teve menos de 2,5% dos votos (D13);
   - por governo: Bolsonaro (2019–2022) e Lula III (2023–2025), para dizer com IC se o ganho do
     texto se mantém depois da troca de governo.
   Recortes pequenos têm anos com poucas positivas: a AUROC desses anos varia muito, e o IC
   mostra isso.
3. Ajuste fino com o período anterior (só no rótulo texto principal, o único em que o 33 rodou):
   o fine-tuning treinado também com 2003 a 2014 contra o fine-tuning do 5.4 e contra os
   metadados, no teste completo, com IC.
4. Tamanho isolado, nos dois rótulos: o número de palavras do texto votado usado direto como
   pontuação (sem modelo, sem treino: quanto maior o texto, mais provável), contra os metadados,
   e os modelos de texto contra ele, no teste completo, com IC. Mostra quanto do ganho do texto
   o tamanho sozinho já dá.
5. Diferença do ganho entre recortes complementares (texto reescrito × original, PL × MPV), nos
   dois rótulos, para estrutura, TF-IDF e e5 combinados: o ganho sobre os metadados em um recorte
   menos o ganho no outro, com IC 95% e IC com correção de Bonferroni pelas 12 comparações
   (3 modelos × 2 rótulos × 2 divisões). Em cada repetição, o bootstrap reamostra o teste inteiro
   (por proposição, estratificado por ano) e calcula os dois ganhos nas votações sorteadas de
   cada recorte. É o teste de interação: diz se o texto acrescenta mais em um recorte do que no
   outro, o que os intervalos de cada recorte, lidos lado a lado, não dizem.

Saídas: dados/processados/p1_auroc_por_ano.csv (rotulo, variante, ano, auroc) e
        dados/processados/p1_recortes.csv (rotulo, recorte, variante, n, positivas,
        auroc_media_ano, comparado_com, ganho, ic_inf, ic_sup) e
        dados/processados/p1_recortes_diferencas.csv (rotulo, divisao, variante, ganho_a, ganho_b,
        diferenca, ic_inf, ic_sup, ic_inf_bonferroni, ic_sup_bonferroni).

Uso:
    uv run python scripts/modelos/38_recortes_p1.py               # tudo
    uv run python scripts/modelos/38_recortes_p1.py --diferencas  # só o item 5
"""

import sys

import numpy as np
import pandas as pd

from tcc.bootstrap import (N_REPETICOES, SEMENTE, amostrar, auroc_media_ano, auroc_rapida, blocos_por_ano,
                           intervalo)
from tcc.camara import RAIZ

PROC = RAIZ / "dados" / "processados"
META = "baseline|-|-|meta"
FT = "ft|texto|so_texto|-"
FT_ANTIGOS = "ft_antigos|texto|so_texto|-"
PALAVRAS = "palavras (tamanho isolado)"
VARIANTES = [META, "estrutura|texto|unico|meta", "tfidf|texto|unico|meta", "e5|texto|unico|meta",
             "estrutura|texto|so_texto|-", "tfidf|texto|so_texto|-", "e5|texto|so_texto|-", FT]
ROTULOS = {"texto principal": "", "mérito": "_merito"}
ORIGINAL = {"projeto", "mpv"}
COMBINADOS = ["estrutura|texto|unico|meta", "tfidf|texto|unico|meta", "e5|texto|unico|meta"]
N_COMPARACOES = 12  # 3 modelos × 2 rótulos × 2 divisões


def carregar(sufixo: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tabela larga de previsões (uma coluna por variante) e os dados de cada votação de teste."""
    d = pd.read_parquet(PROC / f"p1_texto_previsoes{sufixo}.parquet")
    d = d[(d["criterio"] == "auroc") & d["variante"].isin(VARIANTES)]
    if sufixo == "":
        d = pd.concat([d, pd.read_parquet(PROC / "p1_finetune_mais_previsoes.parquet")], ignore_index=True)
    p = d.pivot(index="id", columns="variante", values="p")
    lab = d.drop_duplicates("id").set_index("id")[["ano_teste", "nominal", "proposicao_id"]].loc[p.index]
    v = pd.read_parquet(PROC / "p1_votacoes.parquet").set_index("id")
    lab["sigla"] = v["sigla"]
    lab["quase_unanime"] = v["quase_unanime"].astype("boolean").fillna(False).astype(bool)
    lab["objeto_votado"] = pd.read_parquet(PROC / "p1_objeto.parquet").set_index("id")["objeto_votado"]
    p[PALAVRAS] = pd.read_parquet(PROC / "texto_estrutura.parquet").set_index("id")["palavras"].reindex(p.index)
    assert p[PALAVRAS].notna().all()
    return p[[c for c in VARIANTES + [FT_ANTIGOS, PALAVRAS] if c in p.columns]], lab


def reamostrar_auroc(y, previsoes: dict, ano, grupo) -> dict:
    """{variante: array com a AUROC média por ano em cada repetição} (bootstrap pareado por proposição)."""
    rng = np.random.default_rng(SEMENTE)
    blocos = blocos_por_ano(ano, grupo)
    reps = {k: np.empty(N_REPETICOES) for k in previsoes}
    for i in range(N_REPETICOES):
        pos = amostrar(blocos, rng)
        for k, p in previsoes.items():
            reps[k][i] = auroc_media_ano(y[pos], p[pos], ano[pos])
    return reps


def comparar(rotulo, recorte, p, lab, mascara, pares) -> list[dict]:
    """AUROC média por ano de cada variante no recorte e ganho (com IC) sobre a comparada."""
    y = lab["nominal"].to_numpy(int)[mascara]
    ano = lab["ano_teste"].to_numpy()[mascara]
    grupo = lab["proposicao_id"].astype(str).to_numpy()[mascara]
    prev = {v: p[v].to_numpy(float)[mascara] for v in p.columns}
    ponto = {v: auroc_media_ano(y, prev[v], ano) for v in prev}
    reps = reamostrar_auroc(y, prev, ano, grupo)
    linhas = []
    for v, ref in pares:
        lin = {"rotulo": rotulo, "recorte": recorte, "variante": v, "n": int(mascara.sum()), "positivas": int(y.sum()),
               "auroc_media_ano": ponto[v], "comparado_com": ref}
        if ref:
            lin["ganho"] = ponto[v] - ponto[ref]
            lin["ic_inf"], lin["ic_sup"] = intervalo(reps[v] - reps[ref])
        linhas.append(lin)
    return linhas


def diferencas(rotulo, divisao, p, lab, ma, mb) -> list[dict]:
    """Ganho sobre os metadados no recorte a menos o ganho no recorte b, com IC (item 5)."""
    y = lab["nominal"].to_numpy(int)
    ano = lab["ano_teste"].to_numpy()
    prev = {v: p[v].to_numpy(float) for v in [META] + COMBINADOS}

    def ganhos(pos):
        a, b = pos[ma[pos]], pos[mb[pos]]
        ra = {v: auroc_media_ano(y[a], x[a], ano[a]) for v, x in prev.items()}
        rb = {v: auroc_media_ano(y[b], x[b], ano[b]) for v, x in prev.items()}
        return ({v: ra[v] - ra[META] for v in COMBINADOS}, {v: rb[v] - rb[META] for v in COMBINADOS})

    ponto_a, ponto_b = ganhos(np.arange(len(y)))
    rng = np.random.default_rng(SEMENTE)
    blocos = blocos_por_ano(ano, lab["proposicao_id"].astype(str).to_numpy())
    reps = {v: np.empty(N_REPETICOES) for v in COMBINADOS}
    for i in range(N_REPETICOES):
        ga, gb = ganhos(amostrar(blocos, rng))
        for v in COMBINADOS:
            reps[v][i] = ga[v] - gb[v]
    linhas = []
    for v in COMBINADOS:
        inf, sup = intervalo(reps[v])
        inf_b, sup_b = intervalo(reps[v], 1 - 0.05 / N_COMPARACOES)
        linhas.append({"rotulo": rotulo, "divisao": divisao, "variante": v, "ganho_a": ponto_a[v],
                       "ganho_b": ponto_b[v], "diferenca": ponto_a[v] - ponto_b[v], "ic_inf": inf, "ic_sup": sup,
                       "ic_inf_bonferroni": inf_b, "ic_sup_bonferroni": sup_b})
    return linhas


def so_diferencas() -> pd.DataFrame:
    """Item 5: diferenças de ganho entre recortes complementares, nos dois rótulos."""
    linhas = []
    for rotulo, sufixo in ROTULOS.items():
        p, lab = carregar(sufixo)
        original = lab["objeto_votado"].isin(ORIGINAL).to_numpy()
        pl, mpv = (lab["sigla"] == "PL").to_numpy(), (lab["sigla"] == "MPV").to_numpy()
        linhas += diferencas(rotulo, "reescrito - original", p, lab, ~original, original)
        linhas += diferencas(rotulo, "PL - MPV", p, lab, pl, mpv)
    df = pd.DataFrame(linhas)
    df.to_csv(PROC / "p1_recortes_diferencas.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.float_format", "{:+.3f}".format)
    print("\n======== Diferença de ganho entre recortes (a - b)")
    print(df.to_string(index=False))
    print("\nSalvo em dados/processados/p1_recortes_diferencas.csv")
    return df


def main() -> None:
    por_ano, recortes = [], []
    for rotulo, sufixo in ROTULOS.items():
        p, lab = carregar(sufixo)
        print(f"\n######## Rótulo {rotulo}: {len(lab)} votações de teste, {int(lab['nominal'].sum())} positivas")
        for v in p.columns:
            for a, g in lab.groupby("ano_teste"):
                por_ano.append({"rotulo": rotulo, "variante": v, "ano": a,
                                "auroc": auroc_rapida(g["nominal"].to_numpy(int), p.loc[g.index, v].to_numpy(float))})

        pares = [(META, None)] + [(v, META) for v in VARIANTES if v != META]
        original = lab["objeto_votado"].isin(ORIGINAL).to_numpy()
        mascaras = {"Teste completo": np.ones(len(lab), bool),
                    "Texto original": original, "Texto reescrito": ~original,
                    "PL": (lab["sigla"] == "PL").to_numpy(), "MPV": (lab["sigla"] == "MPV").to_numpy(),
                    "Bolsonaro": lab["ano_teste"].between(2019, 2022).to_numpy(),
                    "Lula III": lab["ano_teste"].between(2023, 2025).to_numpy()}
        if sufixo == "":
            mascaras["Sem quase unânimes"] = ~lab["quase_unanime"].to_numpy()
        for nome, m in mascaras.items():
            recortes += comparar(rotulo, nome, p[VARIANTES], lab, m, pares)
        if FT_ANTIGOS in p.columns:
            recortes += comparar(rotulo, "Teste completo", p[[META, FT, FT_ANTIGOS]], lab, np.ones(len(lab), bool),
                                 [(FT_ANTIGOS, FT), (FT_ANTIGOS, META)])
        textos = ["estrutura|texto|unico|meta", "tfidf|texto|unico|meta", "e5|texto|unico|meta",
                  "estrutura|texto|so_texto|-", "tfidf|texto|so_texto|-", "e5|texto|so_texto|-"]
        recortes += comparar(rotulo, "Teste completo", p[[META, PALAVRAS] + textos], lab, np.ones(len(lab), bool),
                             [(PALAVRAS, META)] + [(v, PALAVRAS) for v in textos])

    pa = pd.DataFrame(por_ano)
    pa.to_csv(PROC / "p1_auroc_por_ano.csv", index=False)
    rc = pd.DataFrame(recortes)
    rc.to_csv(PROC / "p1_recortes.csv", index=False)
    imprimir(pa, rc)
    print("\nSalvo em dados/processados/p1_auroc_por_ano.csv e p1_recortes.csv")
    so_diferencas()


def imprimir(pa: pd.DataFrame, rc: pd.DataFrame) -> None:
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.float_format", "{:.3f}".format)
    for rotulo in ROTULOS:
        print(f"\n======== {rotulo} · AUROC por ano")
        print(pa[pa["rotulo"] == rotulo].pivot(index="variante", columns="ano", values="auroc").to_string())
        r = rc[rc["rotulo"] == rotulo].copy()
        r["ganho IC"] = [f"[{a:+.3f}; {b:+.3f}]" if pd.notna(a) else "" for a, b in zip(r["ic_inf"], r["ic_sup"])]
        print(f"\n======== {rotulo} · recortes")
        print(r[["recorte", "variante", "n", "positivas", "auroc_media_ano", "comparado_com", "ganho", "ganho IC"]]
              .to_string(index=False))


if __name__ == "__main__":
    so_diferencas() if "--diferencas" in sys.argv else main()
