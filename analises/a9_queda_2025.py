"""A9: por que os modelos ordenam mal em 2025?

Em 2025, os metadados quase não ordenam (AUROC/ano 0,47 a 0,51 no rótulo texto
principal), a estrutura cai para 0,50 e o TF-IDF tem o pior ano (0,58 no texto
principal, 0,64 no mérito). Na aba Subgrupos, quase todos os temas caem juntos
em 2025. Este script procura a causa comparando 2025 com os outros anos de
teste, só com dados e previsões já salvos (não treina nada):

1. Volume, taxa de disputadas e quase unânimes, por ano e rótulo.
2. Dados: fração com texto recuperado e como o documento votado foi escolhido.
3. Composição: tipo (PL × MPV), autor, objeto votado, tamanho do texto.
4. Sinais isolados: AUROC dentro do ano de cada variável (tamanho, MPV,
   Executivo, substitutivo, campo do autor) e das previsões dos modelos.
5. Taxa de disputadas por grupo e por ano: a relação variável → disputa mudou?
6. 2025 por semestre, e as votações de 2025 em que o TF-IDF mais errou.
8. Dois grupos de textos curtos que viraram disputa em 2025: projetos de
   órgãos (tipo de autor "outro": tribunais criando ou transformando cargos) e
   homenagens (dia nacional, denominação, título). Taxa de disputadas por ano
   e AUROC de 2025 sem eles.

Rótulos: texto principal (nominal) e mérito (merito_nominal_mesmo_dia).
Teste = votações com ano_grupo de 2019 a 2025 (como nos modelos).

Uso:
    uv run python analises/a9_queda_2025.py
"""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from tcc.camara import RAIZ

PROC = RAIZ / "dados" / "processados"
ANOS = list(range(2019, 2026))
ROTULOS = {"texto principal": "nominal", "mérito": "merito_nominal_mesmo_dia"}
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 40)
pd.set_option("display.float_format", "{:.3f}".format)


def auroc(y, x):
    y = np.asarray(y)
    return roc_auc_score(y, x) if 0 < y.sum() < len(y) else np.nan


def carregar() -> pd.DataFrame:
    c = pd.read_parquet(PROC / "corpus_p1.parquet")[["id", "data", "sigla", "nominal", "merito_nominal_mesmo_dia",
                                                     "minoria_pct", "quase_unanime", "objeto_votado", "como",
                                                     "tem_texto", "ementa"]]
    c = (c.merge(pd.read_parquet(PROC / "p1_divisao.parquet")[["id", "ano_grupo"]], on="id")
          .merge(pd.read_parquet(PROC / "p1_autoria.parquet")[["id", "tipo_autor", "campo_autor"]], on="id")
          .merge(pd.read_parquet(PROC / "texto_estrutura.parquet")[["id", "palavras"]], on="id", how="left"))
    c = c[c["ano_grupo"].between(2019, 2025)].copy()
    c["data"] = pd.to_datetime(c["data"])
    c["nominal"] = c["nominal"].astype(int)
    c["merito_nominal_mesmo_dia"] = c["merito_nominal_mesmo_dia"].astype(int)
    c["mpv"] = (c["sigla"] == "MPV").astype(int)
    c["executivo"] = (c["tipo_autor"] == "executivo").astype(int)
    c["substitutivo"] = c["objeto_votado"].isin(["substitutivo", "subemenda_substitutiva"]).astype(int)
    c["oposicao"] = (c["campo_autor"] == "oposicao").astype(int)
    c["palavras"] = c["palavras"].fillna(0)
    c["orgao"] = c["tipo_autor"] == "outro"
    c["homenagem"] = c["ementa"].str.contains(r"Institui o Dia|Inscreve|Denomina|Confere o título|Declara .*patrimônio|Patrono",
                                              case=False, regex=True)
    # previsões de teste (C pela AUROC) de cada rótulo
    for nome, arq in [("texto principal", "p1_texto_previsoes.parquet"), ("mérito", "p1_texto_previsoes_merito.parquet")]:
        p = pd.read_parquet(PROC / arq)
        p = p[(p["criterio"] == "auroc") & p["variante"].isin(["baseline|-|-|meta", "tfidf|texto|unico|meta"])]
        p = p.pivot(index="id", columns="variante", values="p")
        c[f"meta|{nome}"] = c["id"].map(p["baseline|-|-|meta"])
        c[f"tfidf|{nome}"] = c["id"].map(p["tfidf|texto|unico|meta"])
    return c


def main() -> None:
    c = carregar()
    g = c.groupby("ano_grupo")

    print("== 1. Volume e rótulos por ano de teste")
    t1 = pd.DataFrame({"votações": g.size(), "% disp. texto principal": 100 * g["nominal"].mean(),
                       "% disp. mérito": 100 * g["merito_nominal_mesmo_dia"].mean()})
    nom = c[c["nominal"] == 1].groupby("ano_grupo")
    t1["% quase unânimes entre nominais"] = 100 * nom["quase_unanime"].mean()
    t1["minoria mediana nas nominais (%)"] = nom["minoria_pct"].median()
    print(t1.to_string())

    print("\n== 2. Dados: texto recuperado e como o documento votado foi escolhido (% por ano)")
    t2 = pd.DataFrame({"% com texto": 100 * g["tem_texto"].mean()})
    t2 = t2.join(100 * pd.crosstab(c["ano_grupo"], c["como"], normalize="index"))
    print(t2.to_string())

    print("\n== 3. Composição por ano (%), e tamanho mediano do texto (palavras)")
    t3 = pd.DataFrame({"% MPV": 100 * g["mpv"].mean(), "% Executivo": 100 * g["executivo"].mean(),
                       "% substitutivo": 100 * g["substitutivo"].mean(), "% autor oposição": 100 * g["oposicao"].mean(),
                       "palavras (mediana)": g["palavras"].median()})
    print(t3.to_string())
    print(100 * pd.crosstab(c["ano_grupo"], c["objeto_votado"], normalize="index"))

    for nome, col in ROTULOS.items():
        print(f"\n######## Rótulo {nome}")
        print("\n== 4. AUROC dentro do ano de cada sinal isolado e dos modelos")
        sinais = {"tamanho (palavras)": "palavras", "é MPV": "mpv", "é do Executivo": "executivo",
                  "é substitutivo": "substitutivo", "autor da oposição": "oposicao",
                  "modelo: metadados": f"meta|{nome}", "modelo: TF-IDF": f"tfidf|{nome}"}
        t4 = pd.DataFrame({k: g.apply(lambda d, s=s: auroc(d[col], d[s])) for k, s in sinais.items()})
        print(t4.to_string())

        print("\n== 5. Taxa de disputadas (%) por grupo e ano")
        t5 = pd.DataFrame({
            "PL": 100 * c[c["mpv"] == 0].groupby("ano_grupo")[col].mean(),
            "MPV": 100 * c[c["mpv"] == 1].groupby("ano_grupo")[col].mean(),
            "deputado/outro": 100 * c[c["executivo"] == 0].groupby("ano_grupo")[col].mean(),
            "Executivo": 100 * c[c["executivo"] == 1].groupby("ano_grupo")[col].mean(),
            "projeto original": 100 * c[c["objeto_votado"] == "projeto"].groupby("ano_grupo")[col].mean(),
            "substitutivo": 100 * c[c["substitutivo"] == 1].groupby("ano_grupo")[col].mean(),
            "texto curto (≤ mediana)": 100 * c[c["palavras"] <= c["palavras"].median()].groupby("ano_grupo")[col].mean(),
            "texto longo (> mediana)": 100 * c[c["palavras"] > c["palavras"].median()].groupby("ano_grupo")[col].mean(),
        })
        print(t5.to_string())

        print("\n== 6. Por semestre (2023 a 2025): votações, % disputadas e AUROC do TF-IDF e do tamanho")
        s = c[c["ano_grupo"] >= 2023].copy()
        s["semestre"] = s["data"].dt.year.astype(str) + "-" + np.where(s["data"].dt.month <= 6, "1", "2")
        gs = s.groupby("semestre")
        t6 = pd.DataFrame({"votações": gs.size(), "% disp.": 100 * gs[col].mean(),
                           "AUROC TF-IDF": gs.apply(lambda d: auroc(d[col], d[f"tfidf|{nome}"])),
                           "AUROC tamanho": gs.apply(lambda d: auroc(d[col], d["palavras"])),
                           "AUROC metadados": gs.apply(lambda d: auroc(d[col], d[f"meta|{nome}"]))})
        print(t6.to_string())

        d25 = c[c["ano_grupo"] == 2025].copy()
        d25["posicao"] = d25[f"tfidf|{nome}"].rank(pct=True)
        cols = ["data", "sigla", "objeto_votado", "tipo_autor", "palavras", "minoria_pct", "posicao", "ementa"]
        d25["ementa"] = d25["ementa"].str.slice(0, 90)
        print(f"\n== 7. 2025: as 12 disputadas que o TF-IDF pôs mais embaixo")
        print(d25[d25[col] == 1].sort_values("posicao")[cols].head(12).to_string(index=False))
        print(f"\n== 7b. 2025: as 12 simbólicas que o TF-IDF pôs mais em cima")
        print(d25[d25[col] == 0].sort_values("posicao", ascending=False)[cols].head(12).to_string(index=False))

        print("\n== 8. Órgãos e homenagens: votações e % disputadas por ano")
        resto = c[~c["orgao"] & ~c["homenagem"]]
        t8 = pd.DataFrame({"órgãos: n": c[c["orgao"]].groupby("ano_grupo").size(),
                           "órgãos: % disp.": 100 * c[c["orgao"]].groupby("ano_grupo")[col].mean(),
                           "homenagens: n": c[c["homenagem"]].groupby("ano_grupo").size(),
                           "homenagens: % disp.": 100 * c[c["homenagem"]].groupby("ano_grupo")[col].mean(),
                           "resto: % disp.": 100 * resto.groupby("ano_grupo")[col].mean()}).fillna(0)
        print(t8.to_string())
        t8b = pd.DataFrame({k: resto.groupby("ano_grupo").apply(lambda d, s=s_: auroc(d[col], d[s_]))
                            for k, s_ in [("TF-IDF", f"tfidf|{nome}"), ("tamanho", "palavras"), ("metadados", f"meta|{nome}")]})
        print("AUROC dentro do ano sem órgãos e homenagens:")
        print(t8b.to_string())


if __name__ == "__main__":
    main()
