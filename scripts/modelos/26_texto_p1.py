"""Passo 5.5: o texto sobre o baseline da P1 (D37, D38).

Mede quanto cada representação do texto acrescenta ao baseline sem texto, com
a divisão da etapa 4 (D33), a AUROC média por ano como métrica principal e
intervalos por bootstrap pareado por proposição (D37).

Representações (passos 5.2 a 5.4): estrutura do texto, TF-IDF, e5 congelado
e fine-tuning do RoBERTaLexPT. Formas de usar o texto:
- só o texto: regressão logística só com o bloco de texto (o fine-tuning
  já é um classificador: usa a probabilidade dele direto). Secundário.
- modelo único: metadados + bloco de texto multiplicado por um peso w, numa
  regressão logística; C e w escolhidos juntos na validação interna, com
  w em {0; 0,01; 0,1; 1; 10; 100}. w = 0 é o baseline puro.
- empilhamento temporal: a probabilidade do modelo "só o texto" de cada ano,
  sempre prevista por um modelo que só viu os anos anteriores, entra como
  logit, padronizado dentro de cada ano, na regressão dos metadados (camada
  final). Como 2015 não tem previsão anterior, a camada final treina a partir
  de 2016.
Eixos: entrada (texto integral ou ementa), baseline (metadados; + relator;
+ temas da Câmara, o degrau "+ tema") e o critério da validação interna (menor
Brier ou maior AUROC média por ano), salvos em separado.

Como a validação é feita (D33): para cada ano previsto v de 2016 a 2025 e
cada combinação de hiperparâmetros, um modelo ajustado nas votações de 2015 a
v − 1 prevê o ano v. Esse modelo é o mesmo em qualquer dobra, então é ajustado
uma vez: para o ano de teste T (2019 a 2025), os hiperparâmetros são escolhidos
pelas previsões dos anos 2016 a T − 1 (validação interna), e a previsão de
teste é a do ano T com os hiperparâmetros escolhidos (modelo de 2015 a T − 1),
exatamente como no passo 4.3. Limiar pelo maior F1 da classe nominal na
validação. Todo tratamento que depende dos dados (one-hot, vocabulário e IDF,
padronização) é ajustado só nas votações de treino de cada ajuste.

Blocos de texto:
- estrutura: log(1 + contagem) das seis medidas do 5.2, padronizadas.
- TF-IDF: sobre o texto_tfidf (5.1) ou a ementa tratada do mesmo jeito;
  unigramas e bigramas, termo presente em pelo menos 2 proposições do treino,
  TF sublinear, norma L2.
- e5: os 1.024 valores do 5.3, padronizados.
- fine-tuning: média das 3 sementes (5.4), como logit, padronizado.
Votações sem texto: vetor de texto zero (TF-IDF, e5), contagens zero
(estrutura); no empilhamento, o logit faltante vira a média do treino.

Variante principal (D38): entre as 7 combinações com texto integral, baseline
de metadados e sem tema (estrutura, TF-IDF e e5 em modelo único e em
empilhamento; fine-tuning em empilhamento), a de maior AUROC média por ano na
validação interna (média, entre os anos de teste, da validação usada em cada
um). Escolhida em cada critério; o resultado do trabalho é o ganho dela no
teste, com intervalo de 95% do bootstrap. As outras variantes são descrição.

Leva de uma a algumas horas (TF-IDF é o mais lento). Guarda as previsões de
cada variante em dados/processados/texto_cache/ assim que termina; se for
interrompido, ao rodar de novo pula o que já existe. Apague a pasta para
refazer do zero.

Entradas: as do passo 4.3 (p1_votacoes, p1_objeto, p1_autoria, p1_relator,
          p1_divisao), texto_tratado (5.1), texto_estrutura (5.2),
          e5_texto e e5_ementa (5.3), p1_finetune_previsoes_texto e _ementa
          (5.4) e dados/brutos/proposicoes/proposicoesTemas-*.csv (1.1b).
Saídas: dados/processados/p1_texto_previsoes.parquet (id, ano_teste,
        variante, criterio, p, limiar), p1_texto_validacao.csv (escolha de
        hiperparâmetros por ano de teste) e p1_texto_metricas.csv (métricas de
        teste, ganho sobre o baseline com intervalo, validação).

Rótulo de robustez (D26, etapa 6): com --rotulo merito, o rótulo passa a ser
merito_nominal_mesmo_dia (a proposição teve votação nominal de mérito no mesmo
dia: o texto, um destaque ou uma emenda) no treino, na validação e no teste.
Roda só as variantes priorizadas para ele, com o C pela AUROC: baselines de
metadados e metadados + tema; estrutura, TF-IDF e e5 do texto integral em
modelo único (sobre metadados e sobre metadados + tema) e em "só o texto"; e a
ementa como no rótulo principal (TF-IDF e e5 em modelo único sobre metadados e
em "só o texto"). Ficam de fora o relator e o empilhamento. O fine-tuning (texto
e ementa) entra no "só o texto" se o 25 já tiver rodado com --rotulo merito para
aquela entrada (as previsões do 5.4 com o rótulo principal não servem aqui). Cache em dados/processados/texto_cache_merito/
e saídas com o sufixo _merito.

Uso:
    uv run python scripts/modelos/26_texto_p1.py
    uv run python scripts/modelos/26_texto_p1.py --rotulo merito
"""

import argparse

import importlib.util
import pickle
import time
import warnings
from collections import Counter

import numpy as np
import pandas as pd
import scipy.sparse as sp
from joblib import Parallel, delayed
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from tcc.bootstrap import intervalo, medir, reamostrar
from tcc.camara import RAIZ
from tcc.divisao import ANOS_TESTE, INICIO
from tcc.metricas import melhor_limiar, metricas
from tcc.texto import ESTRUTURA, ler_stopwords, texto_limpo, texto_tfidf

PROC = RAIZ / "dados" / "processados"
CACHE = PROC / "texto_cache"
_spec = importlib.util.spec_from_file_location("b21", RAIZ / "scripts" / "modelos" / "21_baseline_p1.py")
b21 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(b21)

GRADE_C = b21.GRADE_C          # grade padrão do LogisticRegressionCV (D34)
PESOS = [0.0, 0.01, 0.1, 1.0, 10.0, 100.0]
ANOS = list(range(INICIO + 1, 2026))   # anos previstos: 2016 a 2025
C_PRIMEIRO_ANO = GRADE_C[4]    # 2016 no empilhamento: sem ano anterior para validar, usa o meio da grade
CRITERIOS = ["brier", "auroc"]
BASES = {"meta": ([], False), "meta_relator": (["campo_relator"], False), "meta_tema": ([], True)}
ROTULO = "principal"   # trocado por configurar("merito")
SUFIXO = ""
PRINCIPAIS = ["estrutura|texto|unico|meta", "tfidf|texto|unico|meta", "e5|texto|unico|meta",
              "estrutura|texto|empilhado|meta", "tfidf|texto|empilhado|meta", "e5|texto|empilhado|meta",
              "ft|texto|empilhado|meta"]


def configurar(rotulo: str) -> None:
    """Rótulo usado em tudo (treino, validação, teste), com cache e saídas separados para o de robustez."""
    global ROTULO, SUFIXO, CACHE
    assert rotulo in ("principal", "merito")
    ROTULO = rotulo
    if rotulo == "merito":
        SUFIXO, CACHE = "_merito", PROC / "texto_cache_merito"
        CRITERIOS[:] = ["auroc"]   # em lugar (o 27 guarda a mesma lista); o C por Brier foi deixado de lado


def ler_argumentos() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rotulo", choices=["principal", "merito"], default="principal",
                    help="principal = texto principal nominal; merito = nominal de mérito no mesmo dia (D26)")
    configurar(ap.parse_args().rotulo)


# ---------------------------------------------------------------- dados

def temas(d: pd.DataFrame) -> np.ndarray:
    """Indicadores dos temas da Câmara de cada proposição (uma coluna por tema)."""
    arqs = sorted((RAIZ / "dados" / "brutos" / "proposicoes").glob("proposicoesTemas-*.csv"))
    t = pd.concat([pd.read_csv(f, sep=";", dtype=str, usecols=["uriProposicao", "tema"], encoding="utf-8-sig")
                   for f in arqs])
    t["proposicao_id"] = t["uriProposicao"].str.rsplit("/", n=1).str[-1]
    t = t.dropna(subset=["tema"]).drop_duplicates(["proposicao_id", "tema"]).reset_index(drop=True)
    m = pd.crosstab(t["proposicao_id"], t["tema"]).clip(upper=1)
    return m.reindex(d["proposicao_id"].astype(str)).fillna(0).to_numpy(np.float32)


def carregar():
    d = b21.carregar()
    if ROTULO == "merito":
        alt = pd.read_parquet(PROC / "p1_votacoes.parquet").set_index("id")["merito_nominal_mesmo_dia"]
        novo = d["id"].map(alt)
        assert novo.notna().all() and (novo.astype(int) >= d["nominal"]).all(), "o alternativo deveria conter o principal"
        d["nominal"] = novo.astype(int)
    d = d[d["ano_grupo"] >= INICIO].reset_index(drop=True)
    trat = pd.read_parquet(PROC / "texto_tratado.parquet")[["id", "tem_texto", "texto_tfidf"]]
    est = pd.read_parquet(PROC / "texto_estrutura.parquet")
    ementa = pd.read_parquet(PROC / "p1_votacoes.parquet")[["id", "ementa"]]
    d = d.merge(trat, on="id", how="left").merge(est, on="id", how="left").merge(ementa, on="id", how="left")
    assert d["id"].is_unique
    d["tem_texto"] = d["tem_texto"].fillna(False).astype(bool)
    d["texto_tfidf"] = d["texto_tfidf"].fillna("")
    d[ESTRUTURA] = d[ESTRUTURA].fillna(0)
    stop = ler_stopwords(RAIZ / "dados" / "manuais" / "stopwords_pt.txt")
    d["ementa_tfidf"] = [texto_tfidf(texto_limpo(e, Counter())[0], stop)[0] if e else ""
                         for e in d["ementa"].fillna("").str.strip()]
    e5 = {}
    for ent in ["texto", "ementa"]:
        z = np.load(PROC / f"e5_{ent}.npz", allow_pickle=True)
        e5[ent] = pd.DataFrame(z["vetores"], index=z["ids"]).reindex(d["id"]).fillna(0).to_numpy(np.float32)
    ft = {}
    for ent in ["texto", "ementa"]:
        arq = PROC / f"p1_finetune_previsoes_{ent}{SUFIXO}.parquet"   # no rótulo mérito, o fine-tuning treinado nele
        if not arq.exists():
            ft[ent] = np.full(len(d), np.nan)
            continue
        f = pd.read_parquet(arq)
        ft[ent] = d["id"].map(f[f["semente"] >= 0].groupby("id")["p"].mean()).to_numpy(float)
    return d, e5, ft, temas(d)


# ---------------------------------------------------------------- blocos (ajustados só no treino)

def bloco_meta(d, tr, pr, extra, com_tema, mat_temas):
    cats = b21.CATEGORICAS + extra
    enc = OneHotEncoder(handle_unknown="ignore").fit(d.loc[tr, cats])
    a, b = enc.transform(d.loc[tr, cats]), enc.transform(d.loc[pr, cats])
    if com_tema:
        a, b = sp.hstack([a, sp.csr_matrix(mat_temas[tr])]), sp.hstack([b, sp.csr_matrix(mat_temas[pr])])
    return sp.csr_matrix(a), sp.csr_matrix(b)


def tfidf(textos, props, tr, pr):
    """TF-IDF com termo em pelo menos 2 proposições do treino; vocabulário e IDF só do treino."""
    cv = CountVectorizer(token_pattern=r"\S+", lowercase=False, ngram_range=(1, 2), binary=True)
    xb = cv.fit_transform(textos[tr])
    grupo = pd.factorize(props[tr])[0]
    agrupa = sp.csr_matrix((np.ones(len(tr)), (grupo, np.arange(len(tr)))))
    n_prop = np.asarray(((agrupa @ xb) > 0).sum(axis=0)).ravel()
    vocab = cv.get_feature_names_out()[n_prop >= 2]
    tv = TfidfVectorizer(token_pattern=r"\S+", lowercase=False, ngram_range=(1, 2), sublinear_tf=True,
                         vocabulary=vocab).fit(textos[tr])
    return tv.transform(textos[tr]), tv.transform(textos[pr])


def bloco_texto(rep, ent, d, e5, ft, tr, pr):
    if rep == "estrutura":
        x = np.log1p(d[ESTRUTURA].to_numpy(float))
    elif rep == "e5":
        x = e5[ent]
    elif rep == "ft":
        x = logit(ft[ent])[:, None]
        x = np.where(np.isnan(x), np.nanmean(x[tr]), x)
    else:
        col = "texto_tfidf" if ent == "texto" else "ementa_tfidf"
        return tfidf(d[col].to_numpy(), d["proposicao_id"].astype(str).to_numpy(), tr, pr)
    sc = StandardScaler().fit(x[tr])
    return sc.transform(x[tr]), sc.transform(x[pr])


def juntar(blocos):
    """Junta blocos (esparsos ou densos); denso se algum bloco denso for grande."""
    if any(not sp.issparse(b) and b.shape[1] > 50 for b in blocos):
        return np.hstack([b.toarray() if sp.issparse(b) else b for b in blocos])
    return sp.hstack([b if sp.issparse(b) else sp.csr_matrix(b) for b in blocos]).tocsr()


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def ajustar_prever(xtr, ytr, xpr, c):
    warnings.filterwarnings("ignore", category=ConvergenceWarning)  # C muito alto em poucos dados; a validação descarta
    return LogisticRegression(C=c, max_iter=5000).fit(xtr, ytr).predict_proba(xpr)[:, 1]


# ---------------------------------------------------------------- previsões por ano previsto

class Base:
    def __init__(self, d, e5, ft, mat_temas):
        self.d, self.e5, self.ft, self.mt = d, e5, ft, mat_temas
        self.y = d["nominal"].to_numpy(int)
        self.ano = d["ano_grupo"].to_numpy()

    def anos_idx(self, v, inicio=INICIO):
        return np.where((self.ano >= inicio) & (self.ano < v))[0], np.where(self.ano == v)[0]


def com_cache(nome, f):
    arq = CACHE / f"{nome.replace('|', '__')}.pkl"
    if arq.exists():
        return pickle.loads(arq.read_bytes())
    t0 = time.time()
    out = f()
    arq.write_bytes(pickle.dumps(out))
    print(f"  {nome}: {round(time.time() - t0)} s")
    return out


def grade_unico(B, rep, ent, base):
    """{(v, C, w): p} do modelo único (w = 0: só metadados) para cada ano previsto v."""
    extra, com_tema = BASES[base]
    out = {}
    for v in ANOS:
        tr, pr = B.anos_idx(v)
        ma, mb = bloco_meta(B.d, tr, pr, extra, com_tema, B.mt)
        configs = [(0.0, ma, mb)]
        if rep is not None:
            ta, tb = bloco_texto(rep, ent, B.d, B.e5, B.ft, tr, pr)
            configs += [(w, juntar([ma, w * ta]), juntar([mb, w * tb])) for w in PESOS if w > 0]
        for w, xa, xb in configs:
            ps = Parallel(n_jobs=-1)(delayed(ajustar_prever)(xa, B.y[tr], xb, c) for c in GRADE_C)
            out.update({(v, c, w): p for c, p in zip(GRADE_C, ps)})
    return out


def grade_so_texto(B, rep, ent):
    """{(v, C, 0): p} do modelo só com o bloco de texto."""
    out = {}
    for v in ANOS:
        tr, pr = B.anos_idx(v)
        ta, tb = bloco_texto(rep, ent, B.d, B.e5, B.ft, tr, pr)
        ps = Parallel(n_jobs=-1)(delayed(ajustar_prever)(ta, B.y[tr], tb, c) for c in GRADE_C)
        out.update({(v, c, 0.0): p for c, p in zip(GRADE_C, ps)})
    return out


def pontuacao(B, preds, cfg, anos_val, criterio):
    ps, ys, aurocs = [], [], []
    for v in anos_val:
        _, pr = B.anos_idx(v)
        p, y = preds[(v,) + cfg], B.y[pr]
        ps.append(p), ys.append(y)
        if len(set(y)) == 2:
            aurocs.append(roc_auc_score(y, p))
    p, y = np.concatenate(ps), np.concatenate(ys)
    brier = float(np.mean((p - y) ** 2))
    return {"brier": brier, "auroc": float(np.mean(aurocs)), "p": p, "y": y}


def escolher(B, preds, anos_val, criterio):
    cfgs = sorted({k[1:] for k in preds})
    def chave(cfg):
        s = pontuacao(B, preds, cfg, anos_val, criterio)
        return (s["brier"],) if criterio == "brier" else (-round(s["auroc"], 6), s["brier"])
    return min(cfgs, key=chave)


def camada1(B, preds, criterio):
    """Probabilidade fora do tempo de cada ano previsto (2016 a 2025) do modelo só com o texto."""
    p = np.full(len(B.y), np.nan)
    for v in ANOS:
        _, pr = B.anos_idx(v)
        anos_val = [a for a in ANOS if a < v]
        cfg = escolher(B, preds, anos_val, criterio) if anos_val else (C_PRIMEIRO_ANO, 0.0)
        p[pr] = preds[(v,) + cfg]
    return p


def padronizar_por_ano(z, ano):
    """Padroniza z dentro de cada ano (média 0, desvio 1); NaN continua NaN; ano sem variação vira 0."""
    out = np.full(len(z), np.nan)
    for a in np.unique(ano):
        m = (ano == a) & ~np.isnan(z)
        if m.any():
            dp = z[m].std()
            out[m] = (z[m] - z[m].mean()) / dp if dp > 0 else 0.0
    return out


def grade_empilhado(B, p_texto, base):
    """{(v, C, 0): p} da camada final: metadados + logit da camada 1, treino a partir de 2016.

    O logit é padronizado dentro de cada ano previsto. A previsão de cada ano vem de um modelo
    diferente: com C pequeno ela quase não varia dentro do ano (desvio do logit de 0,002 a 0,008 no
    TF-IDF), mas o nível muda de um ano para outro com a taxa de nominais do treino. Sem padronizar
    por ano, a camada final, que junta os anos, recebia um número que dizia o ano da votação e não a
    posição dela dentro do ano (AUROC do logit com os anos juntos perto de 0,5, contra 0,7 dentro do
    ano), e o empilhamento ficava no nível dos metadados. A padronização usa só as previsões do ano
    (nenhum rótulo), inclusive no ano de teste; foi corrigida depois de ver o teste, e o trabalho
    declara isso.
    """
    extra, com_tema = BASES[base]
    z = padronizar_por_ano(logit(p_texto), B.ano)
    zt = np.where(np.isnan(z), 0.0, z)[:, None]
    out = {}
    for v in ANOS[1:]:
        tr, pr = B.anos_idx(v, inicio=INICIO + 1)
        ma, mb = bloco_meta(B.d, tr, pr, extra, com_tema, B.mt)
        xa, xb = juntar([ma, zt[tr]]), juntar([mb, zt[pr]])
        ps = Parallel(n_jobs=-1)(delayed(ajustar_prever)(xa, B.y[tr], xb, c) for c in GRADE_C)
        out.update({(v, c, 0.0): p for c, p in zip(GRADE_C, ps)})
    return out


def teste(B, preds, criterio, nome, primeiro_val=INICIO + 1):
    """Previsões de teste (2019 a 2025) com hiperparâmetros e limiar escolhidos na validação interna."""
    linhas, val = [], []
    for t in ANOS_TESTE:
        anos_val = list(range(primeiro_val, t))
        cfg = escolher(B, preds, anos_val, criterio)
        s = pontuacao(B, preds, cfg, anos_val, criterio)
        _, pr = B.anos_idx(t)
        linhas.append(pd.DataFrame({"id": B.d["id"].to_numpy()[pr], "ano_teste": t, "variante": nome,
                                    "criterio": criterio, "p": preds[(t,) + cfg],
                                    "limiar": melhor_limiar(s["y"], s["p"])}))
        val.append({"variante": nome, "criterio": criterio, "ano_teste": t, "C": cfg[0], "w": cfg[1],
                    "auroc_validacao": s["auroc"], "brier_validacao": s["brier"]})
    return pd.concat(linhas), val


# ---------------------------------------------------------------- principal

def main() -> None:
    ler_argumentos()
    CACHE.mkdir(parents=True, exist_ok=True)
    B = Base(*carregar())
    print(f"Rótulo: {ROTULO}. Votações desde {INICIO}: {len(B.y)} ({B.y.sum()} positivas); "
          f"teste {ANOS_TESTE.start}–{ANOS_TESTE.stop - 1}: {int(np.isin(B.ano, list(ANOS_TESTE)).sum())}")
    principal = ROTULO == "principal"
    bases = BASES if principal else {k: BASES[k] for k in ["meta", "meta_tema"]}
    prev, val = [], []

    def registrar(nome, preds, criterio, primeiro_val=INICIO + 1):
        p, v = teste(B, preds, criterio, nome, primeiro_val)
        prev.append(p), val.extend(v)

    print("\nBaselines e modelos únicos")
    for base in bases:
        g = com_cache(f"baseline|-|-|{base}", lambda: grade_unico(B, None, None, base))
        for c in CRITERIOS:
            registrar(f"baseline|-|-|{base}", g, c)
    unicos = [(r, "texto", b) for r in ["estrutura", "tfidf", "e5"] for b in bases]
    unicos += [(r, "ementa", "meta") for r in ["tfidf", "e5"]]   # nos dois rótulos
    for rep, ent, base in unicos:
        nome = f"{rep}|{ent}|unico|{base}"
        g = com_cache(nome, lambda: grade_unico(B, rep, ent, base))
        for c in CRITERIOS:
            registrar(nome, g, c)

    print("\nSó o texto e empilhamento")
    so = [("estrutura", "texto"), ("tfidf", "texto"), ("e5", "texto"), ("tfidf", "ementa"), ("e5", "ementa")]
    if principal:
        so += [("ft", "texto"), ("ft", "ementa")]
    else:   # fine-tuning treinado no rótulo mérito (25 <entrada> --rotulo merito), se já rodou
        so += [("ft", ent) for ent in ["texto", "ementa"]
               if (PROC / f"p1_finetune_previsoes_{ent}_merito.parquet").exists()]
    for rep, ent in so:
        nome = f"{rep}|{ent}|so_texto|-"
        if rep == "ft":   # já é um classificador: a probabilidade dele, sem ajuste; sem texto = taxa do treino
            g = {}
            for v in ANOS:
                tr, pr = B.anos_idx(v)
                g[(v, C_PRIMEIRO_ANO, 0.0)] = np.where(np.isnan(B.ft[ent][pr]), B.y[tr].mean(), B.ft[ent][pr])
        else:
            g = com_cache(nome, lambda: grade_so_texto(B, rep, ent))
        for c in CRITERIOS:
            registrar(nome, g, c)
            if not principal:
                continue   # sem empilhamento no rótulo de robustez
            bases_emp = ["meta", "meta_relator"] if ent == "texto" else ["meta"]
            p1 = camada1(B, g, c)
            for base in bases_emp:
                nome_e = f"{rep}|{ent}|empilhado|{base}"
                ge = com_cache(f"{nome_e}|{c}", lambda: grade_empilhado(B, p1, base))
                registrar(nome_e, ge, c, primeiro_val=INICIO + 2)

    prev = pd.concat(prev, ignore_index=True).merge(B.d[["id", "nominal", "proposicao_id"]], on="id")
    prev["nominal"] = prev["nominal"].astype(int)
    prev.to_parquet(PROC / f"p1_texto_previsoes{SUFIXO}.parquet", index=False)
    val = pd.DataFrame(val)
    val.to_csv(PROC / f"p1_texto_validacao{SUFIXO}.csv", index=False)
    metr = resumir(prev, val)
    metr.to_csv(PROC / f"p1_texto_metricas{SUFIXO}.csv", index=False)
    imprimir(metr)


def base_de(variante: str) -> str:
    rep, ent, junc, base = variante.split("|")
    return f"baseline|-|-|{'meta' if base == '-' else base}"


def resumir(prev: pd.DataFrame, val: pd.DataFrame) -> pd.DataFrame:
    """Métricas de teste de cada variante e critério, e ganho sobre o seu baseline com intervalo (bootstrap pareado)."""
    larga = prev.pivot_table(index=["id", "ano_teste", "nominal", "proposicao_id"], columns=["variante", "criterio"],
                             values="p").reset_index()
    cols = [c for c in larga.columns if c[1] in CRITERIOS]
    y, ano, grupo = larga["nominal"].to_numpy(int), larga["ano_teste"].to_numpy(), larga["proposicao_id"].astype(str)
    previsoes = {f"{v}#{c}": larga[(v, c)].to_numpy(float) for v, c in cols}
    print(f"\nBootstrap: {len(previsoes)} previsões, {len(y)} votações de teste")
    reps = reamostrar(y, previsoes, ano, grupo)
    ponto = medir(y, previsoes, ano)
    vmed = val.groupby(["variante", "criterio"])[["auroc_validacao", "brier_validacao"]].mean()
    linhas = []
    for v, c in cols:
        k, kb = f"{v}#{c}", f"{base_de(v)}#{c}"
        g = prev[(prev["variante"] == v) & (prev["criterio"] == c)]
        m = metricas(g["nominal"], g["p"], g["limiar"])
        lin = {"variante": v, "criterio": c, "auroc_media_ano": ponto[(k, "auroc_media_ano")],
               "brier": ponto[(k, "brier")], "auroc_somada": m["auroc"], "f1": m["f1"], "f1_macro": m["f1_macro"],
               "acuracia": m["acuracia"], "log_loss": m["log_loss"],
               "auroc_validacao": vmed.loc[(v, c), "auroc_validacao"],
               "principal_candidata": v in PRINCIPAIS}
        if not v.startswith("baseline") or v != base_de(v):
            dif = reps[(k, "auroc_media_ano")] - reps[(kb, "auroc_media_ano")]
            ganho_brier = 1 - reps[(k, "brier")] / reps[(kb, "brier")]
            lin |= {"baseline": base_de(v),
                    "ganho_auroc": ponto[(k, "auroc_media_ano")] - ponto[(kb, "auroc_media_ano")],
                    "ganho_auroc_ic_inf": intervalo(dif)[0], "ganho_auroc_ic_sup": intervalo(dif)[1],
                    "ganho_auroc_frac_positiva": float(np.mean(dif > 0)),
                    "ganho_brier": 1 - ponto[(k, "brier")] / ponto[(kb, "brier")],
                    "ganho_brier_ic_inf": intervalo(ganho_brier)[0], "ganho_brier_ic_sup": intervalo(ganho_brier)[1]}
        linhas.append(lin)
    metr = pd.DataFrame(linhas)
    metr["principal"] = False
    for c in CRITERIOS:
        cand = metr[(metr["criterio"] == c) & metr["principal_candidata"]]
        metr.loc[cand["auroc_validacao"].idxmax(), "principal"] = True
    # degrau do tema: o tema sozinho sobre os metadados
    for c in CRITERIOS:
        dif = reps[(f"baseline|-|-|meta_tema#{c}", "auroc_media_ano")] - reps[(f"baseline|-|-|meta#{c}", "auroc_media_ano")]
        i = metr.index[(metr["variante"] == "baseline|-|-|meta_tema") & (metr["criterio"] == c)][0]
        ganho = ponto[(f"baseline|-|-|meta_tema#{c}", "auroc_media_ano")] - ponto[(f"baseline|-|-|meta#{c}", "auroc_media_ano")]
        metr.loc[i, ["baseline", "ganho_auroc", "ganho_auroc_ic_inf", "ganho_auroc_ic_sup"]] = [
            "baseline|-|-|meta", ganho, *intervalo(dif)]
    return metr


def imprimir(metr: pd.DataFrame) -> None:
    pd.set_option("display.width", 250)
    pd.set_option("display.float_format", "{:.3f}".format)
    cols = ["variante", "auroc_validacao", "auroc_media_ano", "ganho_auroc", "ganho_auroc_ic_inf", "ganho_auroc_ic_sup",
            "ganho_brier", "f1", "f1_macro", "acuracia", "principal"]
    for c in CRITERIOS:
        t = metr[metr["criterio"] == c].sort_values("variante")
        print(f"\n######## critério da validação interna: {c}")
        print("\n== Candidatas à principal (texto integral, metadados, sem tema)")
        print(t[t["principal_candidata"]][cols].to_string(index=False))
        p = t[t["principal"]].iloc[0]
        print(f"\nPRINCIPAL ({c}): {p['variante']} — validação {p['auroc_validacao']:.3f}; "
              f"ganho no teste {p['ganho_auroc']:+.3f} (IC 95% {p['ganho_auroc_ic_inf']:+.3f} a {p['ganho_auroc_ic_sup']:+.3f})")
        print("\n== Todas as variantes")
        print(t[cols].to_string(index=False))
    print(f"\nSalvo em dados/processados/p1_texto_previsoes{SUFIXO}.parquet, p1_texto_validacao{SUFIXO}.csv "
          f"e p1_texto_metricas{SUFIXO}.csv")


if __name__ == "__main__":
    main()
