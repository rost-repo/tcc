"""Passo 5.6: o TF-IDF acrescenta conteúdo além da estrutura do texto? (P1)

No passo 5.5, a estrutura (seis contagens) e o TF-IDF deram ganhos parecidos
e previsões parecidas. Este passo separa as duas coisas, com o mesmo desenho
do 5.5 (D33, D37): janela crescente, C e peso escolhidos na validação interna,
nos dois critérios (Brier e AUROC), e bootstrap pareado por proposição.

A estrutura passa a fazer parte do baseline, do mesmo jeito que o tema no 5.5:
- baseline|-|-|meta_estrutura: metadados + as seis medidas de estrutura
  (log(1 + contagem), padronizadas), sem peso a escolher (peso 1).
- tfidf|texto|unico|meta_estrutura: esse baseline + TF-IDF do texto integral
  com peso w escolhido na validação, como no modelo único do 5.5.

Comparações (diferença de AUROC média por ano no teste, IC 95%):
1. TF-IDF sobre metadados + estrutura: o conteúdo acrescenta algo além da
   estrutura? (a pergunta deste passo)
2. Metadados + estrutura contra metadados: o ganho da estrutura com peso 1,
   para conferir que bate com o estrutura|texto|unico|meta do 5.5.
3. TF-IDF (modelo único, sobre metadados) contra estrutura + tema
   (estrutura|texto|unico|meta_tema, já rodada no 5.5): o que o TF-IDF ganha
   a mais é só o assunto da proposição?
4. Estrutura + tema contra estrutura (as duas do 5.5): o tema acrescenta
   algo por cima da estrutura?

Além disso, a correlação de Spearman, dentro de cada ano de teste e depois a
média dos anos, entre a previsão do TF-IDF (e a da estrutura, como
referência) e cada uma das seis medidas de estrutura: mostra se o TF-IDF,
na prática, está reaprendendo o tamanho do texto.

Reusa o cache do 5.5 (dados/processados/texto_cache/) e guarda as duas
variantes novas lá. Demora mais ou menos o mesmo que o TF-IDF do 5.5.

Entradas: as do passo 5.5 e dados/processados/p1_texto_previsoes.parquet.
Saídas: dados/processados/p1_conteudo_previsoes.parquet (as duas variantes
        novas), p1_conteudo_comparacoes.csv e p1_conteudo_correlacoes.csv.

Uso:
    uv run python scripts/modelos/27_conteudo_p1.py
"""

import importlib.util

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr

from tcc.bootstrap import intervalo, medir, reamostrar
from tcc.camara import RAIZ
from tcc.texto import ESTRUTURA

PROC = RAIZ / "dados" / "processados"
_spec = importlib.util.spec_from_file_location("b26", RAIZ / "scripts" / "modelos" / "26_texto_p1.py")
b26 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(b26)
CRITERIOS = b26.CRITERIOS

COMPARACOES = [
    ("tfidf_alem_da_estrutura", "tfidf|texto|unico|meta_estrutura", "baseline|-|-|meta_estrutura"),
    ("estrutura_peso_1", "baseline|-|-|meta_estrutura", "baseline|-|-|meta"),
    ("tfidf_contra_estrutura_tema", "tfidf|texto|unico|meta", "estrutura|texto|unico|meta_tema"),
    ("tema_alem_da_estrutura", "estrutura|texto|unico|meta_tema", "estrutura|texto|unico|meta"),
]
CORRELACOES = ["tfidf|texto|unico|meta", "estrutura|texto|unico|meta"]


def bloco_base(B, tr, pr):
    """Metadados (one-hot do treino) + estrutura (padronizada no treino)."""
    ma, mb = b26.bloco_meta(B.d, tr, pr, [], False, B.mt)
    ea, eb = b26.bloco_texto("estrutura", "texto", B.d, B.e5, B.ft, tr, pr)
    return b26.juntar([ma, ea]), b26.juntar([mb, eb])


def grade(B, com_tfidf):
    """{(v, C, w): p}: w = 0 é metadados + estrutura; w > 0 soma o TF-IDF com peso w."""
    out = {}
    for v in b26.ANOS:
        tr, pr = B.anos_idx(v)
        xa, xb = bloco_base(B, tr, pr)
        configs = [(0.0, xa, xb)]
        if com_tfidf:
            ta, tb = b26.bloco_texto("tfidf", "texto", B.d, B.e5, B.ft, tr, pr)
            configs += [(w, b26.juntar([xa, w * ta]), b26.juntar([xb, w * tb])) for w in b26.PESOS if w > 0]
        for w, a, b in configs:
            ps = Parallel(n_jobs=-1)(delayed(b26.ajustar_prever)(a, B.y[tr], b, c) for c in b26.GRADE_C)
            out.update({(v, c, w): p for c, p in zip(b26.GRADE_C, ps)})
    return out


def correlacoes(prev: pd.DataFrame, d: pd.DataFrame) -> pd.DataFrame:
    """Spearman entre a previsão e cada medida de estrutura, dentro de cada ano de teste; média dos anos."""
    est = d[["id"] + ESTRUTURA]
    linhas = []
    for (v, c), g in prev[prev["variante"].isin(CORRELACOES)].groupby(["variante", "criterio"]):
        g = g.merge(est, on="id")
        for m in ESTRUTURA:
            rs = [spearmanr(a["p"], a[m]).statistic for _, a in g.groupby("ano_teste")]
            linhas.append({"variante": v, "criterio": c, "medida": m, "spearman_media_anos": float(np.nanmean(rs))})
    return pd.DataFrame(linhas)


def main() -> None:
    b26.CACHE.mkdir(parents=True, exist_ok=True)
    B = b26.Base(*b26.carregar())
    novas, val = [], []
    for nome, com_tfidf in [("baseline|-|-|meta_estrutura", False), ("tfidf|texto|unico|meta_estrutura", True)]:
        g = b26.com_cache(nome, lambda: grade(B, com_tfidf))
        for c in CRITERIOS:
            p, v = b26.teste(B, g, c, nome)
            novas.append(p), val.extend(v)
    novas = pd.concat(novas, ignore_index=True).merge(B.d[["id", "nominal", "proposicao_id"]], on="id")
    novas["nominal"] = novas["nominal"].astype(int)
    novas.to_parquet(PROC / "p1_conteudo_previsoes.parquet", index=False)

    antigas = pd.read_parquet(PROC / "p1_texto_previsoes.parquet")
    usadas = {x for _, a, b in COMPARACOES for x in (a, b)} | set(CORRELACOES)
    prev = pd.concat([antigas[antigas["variante"].isin(usadas)], novas], ignore_index=True)
    larga = prev.pivot_table(index=["id", "ano_teste", "nominal", "proposicao_id"], columns=["variante", "criterio"],
                             values="p").reset_index()
    y, ano, grupo = larga["nominal"].to_numpy(int), larga["ano_teste"].to_numpy(), larga["proposicao_id"].astype(str)
    previsoes = {f"{v}#{c}": larga[(v, c)].to_numpy(float) for v, c in larga.columns if c in CRITERIOS}
    print(f"\nBootstrap: {len(previsoes)} previsões, {len(y)} votações de teste")
    reps = reamostrar(y, previsoes, ano, grupo)
    ponto = medir(y, previsoes, ano)

    vval = pd.concat([pd.read_csv(PROC / "p1_texto_validacao.csv"), pd.DataFrame(val)])
    vmed = vval.groupby(["variante", "criterio"])["auroc_validacao"].mean()
    linhas = []
    for nome, a, b in COMPARACOES:
        for c in CRITERIOS:
            ka, kb = f"{a}#{c}", f"{b}#{c}"
            dif = reps[(ka, "auroc_media_ano")] - reps[(kb, "auroc_media_ano")]
            linhas.append({"comparacao": nome, "criterio": c, "variante": a, "contra": b,
                           "auroc_variante": ponto[(ka, "auroc_media_ano")], "auroc_contra": ponto[(kb, "auroc_media_ano")],
                           "validacao_variante": vmed.loc[(a, c)], "validacao_contra": vmed.loc[(b, c)],
                           "diferenca": ponto[(ka, "auroc_media_ano")] - ponto[(kb, "auroc_media_ano")],
                           "ic_inf": intervalo(dif)[0], "ic_sup": intervalo(dif)[1],
                           "frac_positiva": float(np.mean(dif > 0))})
    comp = pd.DataFrame(linhas)
    comp.to_csv(PROC / "p1_conteudo_comparacoes.csv", index=False)
    corr = correlacoes(prev, B.d)
    corr.to_csv(PROC / "p1_conteudo_correlacoes.csv", index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.float_format", "{:.3f}".format)
    print("\n== Comparações (AUROC média por ano no teste; IC 95% do bootstrap pareado)")
    print(comp.drop(columns=["variante", "contra"]).to_string(index=False))
    print("\n== Correlação de Spearman entre a previsão e as medidas de estrutura (média dos anos de teste)")
    print(corr.pivot_table(index=["variante", "criterio"], columns="medida", values="spearman_media_anos")[ESTRUTURA].to_string())
    print("\nSalvo em dados/processados/p1_conteudo_previsoes.parquet, p1_conteudo_comparacoes.csv e p1_conteudo_correlacoes.csv")


if __name__ == "__main__":
    main()
