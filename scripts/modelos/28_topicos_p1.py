"""Passo 5.7: o assunto do texto acrescenta algo além da estrutura? (P1, D40)

O passo 5.6 mostrou que o TF-IDF não acrescenta nada distinguível de zero
além da estrutura, e que a previsão dele acompanha o número de palavras.
Este passo testa duas representações de conteúdo que carregam pouco ou nada
do tamanho do texto, com o mesmo desenho do 5.6 (D33, D37, D39): janela
crescente, C, pesos e número de tópicos escolhidos na validação interna, nos
dois critérios (Brier e AUROC), e bootstrap pareado por proposição.

Tópicos (LDA; Blei, Ng e Jordan, 2003), ajustados para cada ano previsto v só
nos textos dos anos de treino (2015 a v − 1), sem o rótulo:
- documentos: os textos distintos (texto_tfidf do 5.1) das votações de
  treino; contagens de palavras isoladas, sem radical;
- vocabulário: termo em pelo menos 2 proposições do treino (como no TF-IDF)
  e em no máximo 80% delas, para tirar os termos que todo texto de lei tem;
- LDA do scikit-learn, variacional em lote, priors no padrão 1/K, até 100
  iterações (para quando a perplexidade estabiliza), semente 0;
- K (número de tópicos) em {10, 20, 30, 50}, escolhido na validação;
- cada votação vira as K proporções de tópicos do seu texto (zero se não
  tem texto), padronizadas no treino.
e5: os vetores do 5.3, como no 5.5.

Variantes novas (texto integral, baseline de metadados):
- topicos|texto|so_texto|-: só os tópicos (C e K pela validação).
- topicos|texto|unico|meta: metadados + tópicos × w (C, K e w).
- topicos+estrutura|texto|unico|meta: metadados + estrutura × w_e + tópicos
  × w_t (C, K, w_e e w_t), como o TF-IDF + estrutura do 5.6.
- e5+estrutura|texto|unico|meta: metadados + estrutura × w_e + e5 × w_t.
Pesos em {0; 0,01; 0,1; 1; 10; 100}.

Comparações (diferença de AUROC média por ano no teste, IC 95%):
1. tópicos (modelo único) contra metadados;
2. só tópicos contra metadados;
3. tópicos + estrutura contra estrutura: o assunto acrescenta algo além da
   estrutura? (a pergunta deste passo)
4. tópicos + estrutura contra tópicos (modelo único);
5. e5 + estrutura contra estrutura;
6. e5 + estrutura contra e5 (modelo único, do 5.5).
Correlação de Spearman entre as previsões dos tópicos e do e5 (modelo único)
e as seis medidas de estrutura, como no 5.6. Para ler os tópicos: no modelo
do último ano previsto (2025, treino 2015–2024) com o K escolhido para o teste
de 2025, as 15 palavras de maior peso de cada tópico e o coeficiente do
tópico no modelo só de tópicos (positivo puxa para nominal).

Os tópicos de cada (ano, K) ficam em dados/processados/texto_cache/lda/ assim
que ficam prontos; as variantes, no cache do 5.5. Se for interrompido, rodar
de novo pula o que já existe.

Entradas: as do passo 5.5 e dados/processados/p1_texto_previsoes.parquet.
Saídas: dados/processados/p1_topicos_previsoes.parquet (variantes novas),
        p1_topicos_comparacoes.csv, p1_topicos_correlacoes.csv,
        p1_topicos_validacao.csv e p1_topicos_palavras.csv.

Uso:
    uv run python scripts/modelos/28_topicos_p1.py
"""

import importlib.util

import numpy as np
import pandas as pd
import scipy.sparse as sp
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from tcc.bootstrap import intervalo, medir, reamostrar
from tcc.camara import RAIZ
from tcc.texto import ESTRUTURA

PROC = RAIZ / "dados" / "processados"
_spec = importlib.util.spec_from_file_location("b26", RAIZ / "scripts" / "modelos" / "26_texto_p1.py")
b26 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(b26)
CRITERIOS, PESOS, GRADE_C, ANOS = b26.CRITERIOS, b26.PESOS, b26.GRADE_C, b26.ANOS
LDA_CACHE = b26.CACHE / "lda"
KS = [10, 20, 30, 50]
MAX_PROP = 0.8          # termo em no máximo 80% das proposições do treino
N_PALAVRAS = 15

COMPARACOES = [
    ("topicos_sobre_metadados", "topicos|texto|unico|meta", "baseline|-|-|meta"),
    ("so_topicos_contra_metadados", "topicos|texto|so_texto|-", "baseline|-|-|meta"),
    ("topicos_alem_da_estrutura", "topicos+estrutura|texto|unico|meta", "estrutura|texto|unico|meta"),
    ("estrutura_alem_dos_topicos", "topicos+estrutura|texto|unico|meta", "topicos|texto|unico|meta"),
    ("e5_alem_da_estrutura", "e5+estrutura|texto|unico|meta", "estrutura|texto|unico|meta"),
    ("estrutura_alem_do_e5", "e5+estrutura|texto|unico|meta", "e5|texto|unico|meta"),
]
CORRELACOES = ["topicos|texto|unico|meta", "e5|texto|unico|meta", "estrutura|texto|unico|meta"]


# ---------------------------------------------------------------- tópicos

def vocabulario(textos, props, tr):
    """Termos em pelo menos 2 e no máximo 80% das proposições com texto do treino."""
    cv = CountVectorizer(token_pattern=r"\S+", lowercase=False, binary=True)
    xb = cv.fit_transform(textos[tr])
    grupo = pd.factorize(props[tr])[0]
    agrupa = sp.csr_matrix((np.ones(len(tr)), (grupo, np.arange(len(tr)))))
    n_prop = np.asarray(((agrupa @ xb) > 0).sum(axis=0)).ravel()
    total = grupo.max() + 1
    return cv.get_feature_names_out()[(n_prop >= 2) & (n_prop <= MAX_PROP * total)]


def topicos(B, v, k):
    """Proporções de k tópicos de todas as votações, com o LDA ajustado nos textos de treino do ano previsto v."""
    arq = LDA_CACHE / f"v{v}_k{k}.npz"
    if arq.exists():
        z = np.load(arq, allow_pickle=True)
        return z["theta"]
    textos = B.d["texto_tfidf"].to_numpy()
    props = B.d["proposicao_id"].astype(str).to_numpy()
    tem = textos != ""
    tr, _ = B.anos_idx(v)
    tr = tr[tem[tr]]
    voc = vocabulario(textos, props, tr)
    cv = CountVectorizer(token_pattern=r"\S+", lowercase=False, vocabulary=voc)
    docs = cv.transform(pd.unique(textos[tr]))
    lda = LatentDirichletAllocation(n_components=k, learning_method="batch", max_iter=100, evaluate_every=5,
                                    random_state=0, n_jobs=-1).fit(docs)
    theta = np.zeros((len(textos), k))
    theta[tem] = lda.transform(cv.transform(textos[tem]))
    np.savez(arq, theta=theta, palavras=voc, componentes=lda.components_, n_iter=lda.n_iter_)
    print(f"    LDA ano {v}, K = {k}: {docs.shape[0]} textos, {len(voc)} termos, {lda.n_iter_} iterações")
    return theta


def bloco_topicos(B, v, k, tr, pr):
    x = topicos(B, v, k)
    sc = StandardScaler().fit(x[tr])
    return sc.transform(x[tr]), sc.transform(x[pr])


# ---------------------------------------------------------------- grades {(v, C, cfg): p}

def ajustar(xa, y, xb):
    return Parallel(n_jobs=-1)(delayed(b26.ajustar_prever)(xa, y, xb, c) for c in GRADE_C)


def grade_so_topicos(B):
    out = {}
    for v in ANOS:
        tr, pr = B.anos_idx(v)
        for k in KS:
            ta, tb = bloco_topicos(B, v, k, tr, pr)
            out.update({(v, c, (k,)): p for c, p in zip(GRADE_C, ajustar(ta, B.y[tr], tb))})
    return out


def grade_topicos_unico(B):
    out = {}
    for v in ANOS:
        tr, pr = B.anos_idx(v)
        ma, mb = b26.bloco_meta(B.d, tr, pr, [], False, B.mt)
        so_meta = ajustar(ma, B.y[tr], mb)
        for k in KS:
            ta, tb = bloco_topicos(B, v, k, tr, pr)
            for w in PESOS:
                ps = so_meta if w == 0 else ajustar(b26.juntar([ma, w * ta]), B.y[tr], b26.juntar([mb, w * tb]))
                out.update({(v, c, (k, w)): p for c, p in zip(GRADE_C, ps)})
    return out


def grade_com_estrutura(B, rep):
    """Metadados + estrutura × w_e + (tópicos ou e5) × w_t. cfg = (K, w_e, w_t) para tópicos, (w_e, w_t) para e5."""
    out = {}
    for v in ANOS:
        tr, pr = B.anos_idx(v)
        ma, mb = b26.bloco_meta(B.d, tr, pr, [], False, B.mt)
        ea, eb = b26.bloco_texto("estrutura", "texto", B.d, B.e5, B.ft, tr, pr)
        sem_texto = {}   # w_t = 0 não depende de K
        for k in (KS if rep == "topicos" else [None]):
            if rep == "topicos":
                ta, tb = bloco_topicos(B, v, k, tr, pr)
            else:
                ta, tb = b26.bloco_texto("e5", "texto", B.d, B.e5, B.ft, tr, pr)
            for we in PESOS:
                for wt in PESOS:
                    if wt == 0 and we in sem_texto:
                        ps = sem_texto[we]
                    else:
                        ps = ajustar(b26.juntar([ma, we * ea, wt * ta]), B.y[tr], b26.juntar([mb, we * eb, wt * tb]))
                        if wt == 0:
                            sem_texto[we] = ps
                    cfg = (k, we, wt) if rep == "topicos" else (we, wt)
                    out.update({(v, c, cfg): p for c, p in zip(GRADE_C, ps)})
        print(f"    {rep} + estrutura: ano {v} pronto")
    return out


# ---------------------------------------------------------------- leitura dos tópicos

def palavras_topicos(B, val):
    """Palavras e coeficiente de cada tópico no modelo de 2025 com o K escolhido para o teste de 2025."""
    linhas = []
    for c in CRITERIOS:
        esc = val[(val["variante"] == "topicos|texto|so_texto|-") & (val["criterio"] == c) & (val["ano_teste"] == 2025)].iloc[0]
        k, C = int(esc["w"][0]), float(esc["C"])
        z = np.load(LDA_CACHE / f"v2025_k{k}.npz", allow_pickle=True)
        tr, _ = B.anos_idx(2025)
        sc = StandardScaler().fit(z["theta"][tr])
        coef = LogisticRegression(C=C, max_iter=5000).fit(sc.transform(z["theta"][tr]), B.y[tr]).coef_[0]
        for t in range(k):
            top = np.argsort(z["componentes"][t])[::-1][:N_PALAVRAS]
            linhas.append({"criterio": c, "K": k, "C": C, "topico": t, "coeficiente": coef[t],
                           "proporcao_media_treino": float(z["theta"][tr][:, t].mean()),
                           "palavras": " ".join(z["palavras"][top])})
    return pd.DataFrame(linhas).sort_values(["criterio", "coeficiente"], ascending=[True, False])


def correlacoes(prev, d):
    est = d[["id"] + ESTRUTURA]
    linhas = []
    for (v, c), g in prev[prev["variante"].isin(CORRELACOES)].groupby(["variante", "criterio"]):
        g = g.merge(est, on="id")
        for m in ESTRUTURA:
            rs = [spearmanr(a["p"], a[m]).statistic for _, a in g.groupby("ano_teste")]
            linhas.append({"variante": v, "criterio": c, "medida": m, "spearman_media_anos": float(np.nanmean(rs))})
    return pd.DataFrame(linhas)


# ---------------------------------------------------------------- principal

def main() -> None:
    LDA_CACHE.mkdir(parents=True, exist_ok=True)
    B = b26.Base(*b26.carregar())
    print("Tópicos (LDA) por ano previsto e K")
    for v in ANOS:
        for k in KS:
            topicos(B, v, k)
    variantes = [("topicos|texto|so_texto|-", lambda: grade_so_topicos(B)),
                 ("topicos|texto|unico|meta", lambda: grade_topicos_unico(B)),
                 ("topicos+estrutura|texto|unico|meta", lambda: grade_com_estrutura(B, "topicos")),
                 ("e5+estrutura|texto|unico|meta", lambda: grade_com_estrutura(B, "e5"))]
    novas, val = [], []
    print("\nModelos")
    for nome, f in variantes:
        g = b26.com_cache(nome, f)
        for c in CRITERIOS:
            p, v = b26.teste(B, g, c, nome)
            novas.append(p), val.extend(v)
    novas = pd.concat(novas, ignore_index=True).merge(B.d[["id", "nominal", "proposicao_id"]], on="id")
    novas["nominal"] = novas["nominal"].astype(int)
    novas.to_parquet(PROC / "p1_topicos_previsoes.parquet", index=False)
    val = pd.DataFrame(val)

    print("\n== Hiperparâmetros escolhidos na validação (por ano de teste)")
    pd.set_option("display.width", 250)
    pd.set_option("display.float_format", "{:.3f}".format)
    nomes_cfg = {"topicos|texto|so_texto|-": ["K"], "topicos|texto|unico|meta": ["K", "w"],
                 "topicos+estrutura|texto|unico|meta": ["K", "w_estrutura", "w_texto"],
                 "e5+estrutura|texto|unico|meta": ["w_estrutura", "w_texto"]}
    for nome, cols in nomes_cfg.items():
        t = val[val["variante"] == nome].copy()
        t[cols] = t["w"].tolist()
        print(f"\n{nome}")
        print(t[["criterio", "ano_teste", "C"] + cols].to_string(index=False))
    val_csv = val.assign(cfg=val["w"].astype(str)).drop(columns="w")
    val_csv.to_csv(PROC / "p1_topicos_validacao.csv", index=False)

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

    vval = pd.concat([pd.read_csv(PROC / "p1_texto_validacao.csv"), val.drop(columns="w")])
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
    comp.to_csv(PROC / "p1_topicos_comparacoes.csv", index=False)
    corr = correlacoes(prev, B.d)
    corr.to_csv(PROC / "p1_topicos_correlacoes.csv", index=False)
    pal = palavras_topicos(B, val)
    pal.to_csv(PROC / "p1_topicos_palavras.csv", index=False)

    print("\n== Comparações (AUROC média por ano no teste; IC 95% do bootstrap pareado)")
    print(comp.drop(columns=["variante", "contra"]).to_string(index=False))
    print("\n== Correlação de Spearman entre a previsão e as medidas de estrutura (média dos anos de teste)")
    print(corr.pivot_table(index=["variante", "criterio"], columns="medida", values="spearman_media_anos")[ESTRUTURA].to_string())
    pd.set_option("display.max_colwidth", 120)
    for c in CRITERIOS:
        t = pal[pal["criterio"] == c]
        print(f"\n== Tópicos do modelo de 2025 ({c}: K = {t['K'].iloc[0]}), do que mais puxa para nominal ao que menos")
        print(t[["topico", "coeficiente", "proporcao_media_treino", "palavras"]].to_string(index=False))
    print("\nSalvo em dados/processados/p1_topicos_*.parquet/.csv")


if __name__ == "__main__":
    main()
