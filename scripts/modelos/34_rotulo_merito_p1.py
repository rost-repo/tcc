"""Etapa 6 (validade): a P1 com o rótulo de robustez da D26.

Rótulo alternativo: a votação de texto principal conta como disputada se a
proposição teve alguma votação nominal de mérito (o próprio texto, destaque
ou emenda) no mesmo dia; coluna merito_nominal_mesmo_dia do p1_votacoes
(passo 1.9). É um superconjunto do rótulo principal: toda nominal de texto
principal já entra, e entram também os textos aprovados no simbólico com
destaque ou emenda votados no nominal.

Pergunta: o ganho do texto sobre os metadados muda quando a disputa que foi
para os destaques também conta? Tudo o mais é o passo 5.5 (26_texto_p1.py),
com as mesmas funções: divisão, validação interna em janela crescente, grades
de C e do peso w, limiar, métricas e bootstrap pareado por proposição. Só o
rótulo muda, no treino, na validação e no teste.

Variantes: baseline de metadados e os modelos únicos de estrutura, TF-IDF e e5
(texto integral, baseline de metadados, sem tema). C pelo critério da AUROC
média por ano. O fine-tuning fica de fora (precisaria treinar de novo na GPU).

Cache em dados/processados/texto_cache_merito/ (separado do cache do 5.5,
que é do rótulo principal). O TF-IDF é o mais lento.

Saídas: dados/processados/p1_merito_previsoes.parquet,
        p1_merito_validacao.csv e p1_merito_metricas.csv.

Uso:
    uv run python scripts/modelos/34_rotulo_merito_p1.py
"""

import importlib.util

import numpy as np
import pandas as pd

from tcc.bootstrap import intervalo, medir, reamostrar
from tcc.camara import RAIZ
from tcc.metricas import metricas

PROC = RAIZ / "dados" / "processados"
_spec = importlib.util.spec_from_file_location("m26", RAIZ / "scripts" / "modelos" / "26_texto_p1.py")
m26 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m26)
m26.CACHE = PROC / "texto_cache_merito"

CRITERIO = "auroc"
BASELINE = "baseline|-|-|meta"
VARIANTES = {BASELINE: None, "estrutura|texto|unico|meta": "estrutura",
             "tfidf|texto|unico|meta": "tfidf", "e5|texto|unico|meta": "e5"}


def carregar():
    d, e5, ft, mt = m26.carregar()
    rot = pd.read_parquet(PROC / "p1_votacoes.parquet")[["id", "merito_nominal_mesmo_dia"]]
    d = d.merge(rot, on="id", how="left", validate="1:1")
    assert d["merito_nominal_mesmo_dia"].notna().all()
    d["nominal_principal"] = d["nominal"].astype(int)
    d["nominal"] = d["merito_nominal_mesmo_dia"].astype(int)
    assert (d["nominal"] >= d["nominal_principal"]).all(), "o alternativo deveria conter o principal"
    return m26.Base(d, e5, ft, mt)


def resumir(prev: pd.DataFrame, val: pd.DataFrame) -> pd.DataFrame:
    larga = prev.pivot_table(index=["id", "ano_teste", "nominal", "proposicao_id"], columns="variante",
                             values="p").reset_index()
    y, ano, grupo = larga["nominal"].to_numpy(int), larga["ano_teste"].to_numpy(), larga["proposicao_id"].astype(str)
    previsoes = {v: larga[v].to_numpy(float) for v in VARIANTES}
    print(f"\nBootstrap: {len(previsoes)} previsões, {len(y)} votações de teste, {y.sum()} disputadas")
    reps = reamostrar(y, previsoes, ano, grupo)
    ponto = medir(y, previsoes, ano)
    vmed = val.groupby("variante")["auroc_validacao"].mean()
    linhas = []
    for v in VARIANTES:
        g = prev[prev["variante"] == v]
        m = metricas(g["nominal"], g["p"], g["limiar"])
        lin = {"variante": v, "auroc_validacao": vmed[v], "auroc_media_ano": ponto[(v, "auroc_media_ano")],
               "brier": ponto[(v, "brier")], "f1": m["f1"], "f1_macro": m["f1_macro"], "acuracia": m["acuracia"]}
        if v != BASELINE:
            dif = reps[(v, "auroc_media_ano")] - reps[(BASELINE, "auroc_media_ano")]
            lin |= {"ganho_auroc": ponto[(v, "auroc_media_ano")] - ponto[(BASELINE, "auroc_media_ano")],
                    "ganho_auroc_ic_inf": intervalo(dif)[0], "ganho_auroc_ic_sup": intervalo(dif)[1],
                    "ganho_auroc_frac_positiva": float(np.mean(dif > 0))}
        linhas.append(lin)
    return pd.DataFrame(linhas)


def main() -> None:
    m26.CACHE.mkdir(parents=True, exist_ok=True)
    B = carregar()
    teste = np.isin(B.ano, list(m26.ANOS_TESTE))
    print(f"Votações desde {m26.INICIO}: {len(B.y)} ({B.y.sum()} disputadas no alternativo, "
          f"{B.d['nominal_principal'].sum()} no principal); teste: {teste.sum()} ({B.y[teste].sum()} disputadas)")
    prev, val = [], []
    for nome, rep in VARIANTES.items():
        g = m26.com_cache(nome, lambda: m26.grade_unico(B, rep, None if rep is None else "texto", "meta"))
        p, v = m26.teste(B, g, CRITERIO, nome)
        prev.append(p), val.extend(v)
    prev = pd.concat(prev, ignore_index=True).merge(
        B.d[["id", "nominal", "nominal_principal", "proposicao_id"]], on="id")
    prev.to_parquet(PROC / "p1_merito_previsoes.parquet", index=False)
    val = pd.DataFrame(val)
    val.to_csv(PROC / "p1_merito_validacao.csv", index=False)
    metr = resumir(prev, val)
    metr.to_csv(PROC / "p1_merito_metricas.csv", index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.float_format", "{:.3f}".format)
    print("\n== Rótulo alternativo (nominal de mérito no mesmo dia), C por AUROC")
    print(metr.to_string(index=False))
    arq = PROC / "p1_texto_metricas.csv"
    if arq.exists():
        princ = pd.read_csv(arq)
        princ = princ[princ["variante"].isin(list(VARIANTES)) & (princ["criterio"] == CRITERIO)]
        print("\n== Rótulo principal, mesmas variantes (passo 5.5)")
        print(princ[["variante", "auroc_media_ano", "ganho_auroc", "ganho_auroc_ic_inf", "ganho_auroc_ic_sup"]]
              .to_string(index=False))
    print("\nSalvo em dados/processados/p1_merito_previsoes.parquet, p1_merito_validacao.csv e p1_merito_metricas.csv")


if __name__ == "__main__":
    main()
