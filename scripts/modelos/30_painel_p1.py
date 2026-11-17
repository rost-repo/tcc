"""Painel interativo dos resultados da P1 (um HTML para ler e apresentar).

Lê as previsões de teste já salvas (scripts 21, 26, 27 e 28) e monta um
arquivo HTML único com quatro páginas:
- Comparar: as variantes agrupadas como nas abas dos resultados (só texto,
  modelo único, empilhamento, ementa, sobre o tema, sobre o relator,
  combinações), em qualquer recorte (teste somado, governo, ano) e métrica.
- Por modelo: todas as variantes de uma representação lado a lado, ano a ano,
  os hiperparâmetros escolhidos e o que dá para ver dentro do modelo
  (coeficientes dos metadados, palavras dos tópicos, correlações com a
  estrutura, concordância das sementes do fine-tuning, e as palavras do TF-IDF
  e os pesos da estrutura se o script 31 já rodou).
- Subgrupos: AUROC/ano e ganho do texto dentro de cada categoria (objeto
  votado, PL × MPV, tipo e campo do autor, tamanho do texto, tema oficial), a
  taxa de nominais de cada categoria por ano e a AUROC ano a ano dentro dela.
- Comparar também traz as métricas de classificação de cada variante (F1,
  F1 macro, MCC, precisão, revocação, especificidade, acurácia, acurácia
  balanceada), em três regras de limiar (as mesmas do script 36): fração do
  treino (limiar por posição na proporção de disputadas dos anos de treino),
  fração real do ano (referência) e o limiar de probabilidade da validação.
  Sem intervalo. A AUPRC por ano entra com as outras métricas de ordenação,
  com intervalo do bootstrap.
- Votações: cada votação do teste com a previsão de cada modelo, a posição dela
  no ano e se o modelo acertou (entre as k mais prováveis do ano, k = nominais
  do ano); filtra onde um modelo acerta e o outro erra.
- Rótulos: o rótulo principal (texto principal nominal) lado a lado com o
  rótulo de robustez da D26 (nominal de mérito no mesmo dia), nas variantes
  rodadas com ele: métricas, ano a ano e subgrupos. Lê as saídas do 26 e do
  27 com --rotulo merito; se não existirem, as do script 34.

A modelagem de tópicos (passo 5.7, LDA) saiu do trabalho em 09/11/2026: é
redundante com os temas oficiais e rende menos que eles. As variantes de
tópicos ficam fora do painel (o e5 + estrutura, do mesmo script 28, continua).

Rótulos: "texto principal" (o texto principal foi a voto nominal) e "mérito"
(alguma votação nominal de mérito no mesmo dia: texto, destaque ou emenda;
D26, nos arquivos com sufixo _merito), apresentados no mesmo nível
desde 09/11/2026.

Não treina nem escolhe nada. As métricas saem das previsões salvas, com o
mesmo bootstrap pareado por proposição do script 26 (src/tcc/bootstrap.py:
2.000 reamostras estratificadas por ano, semente 0). Só o critério AUROC do C
(as variantes com C por Brier ficam fora).

Entradas (dados/processados/): p1_texto_previsoes.parquet,
p1_conteudo_previsoes.parquet, p1_topicos_previsoes.parquet,
p1_baseline_previsoes_auroc.parquet, p1_texto_validacao.csv,
p1_topicos_validacao.csv, p1_conteudo_correlacoes.csv,
p1_topicos_correlacoes.csv, p1_topicos_palavras.csv e, se existirem,
p1_baseline_coeficientes.csv (script 22), p1_tema_coeficientes.csv (script 37), p1_texto_pesos.csv (script 31) e
p1_finetune_previsoes_*.parquet e p1_merito_previsoes.parquet (script 34); para os subgrupos, p1_votacoes, p1_divisao,
p1_objeto, p1_autoria, texto_estrutura e dados/brutos/proposicoes/proposicoesTemas-*.csv.
Saída: analises/painel_p1.html (abre no navegador; o Plotly vem de CDN).

Uso:
    uv run python scripts/modelos/30_painel_p1.py
"""

import json
import warnings

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from tcc.bootstrap import N_REPETICOES, SEMENTE, amostrar, blocos_por_ano
from tcc.camara import RAIZ
from tcc.metricas import marcar_topk, metricas, metricas_classe, precisao_media

PROC = RAIZ / "dados" / "processados"
SAIDA = RAIZ / "analises" / "painel_p1.html"
CRITERIO = "auroc"
ANOS = list(range(2019, 2026))
RECORTES = {"Teste 2019–2025": ANOS, "Bolsonaro": [2019, 2020, 2021, 2022], "Lula III": [2023, 2024, 2025]}
RECORTES |= {str(a): [a] for a in ANOS}
META = "baseline|-|-|meta"

FORA = ("topicos",)   # representações retiradas do trabalho (prefixo da variante)
REP = {"baseline": "Baseline", "tfidf": "TF-IDF", "estrutura": "Estrutura", "e5": "e5", "topicos": "Tópicos",
       "ft": "Fine-tuning", "tfidf+estrutura": "TF-IDF + estrutura", "e5+estrutura": "e5 + estrutura",
       "topicos+estrutura": "Tópicos + estrutura", "mudanca": "Mudança no texto", "novo": "Texto novo",
       "tfidf+mudanca": "TF-IDF + mudança", "tfidf+novo": "TF-IDF + texto novo",
       "ft_antigos": "Fine-tuning + 2003–14", "ft_pedacos": "Fine-tuning em pedaços",
       "ft_antigos_pedacos": "Fine-tuning + 2003–14 em pedaços"}
FORMA = {"so_texto": "só texto", "unico": "modelo único", "empilhado": "empilhamento"}
BASE_NOME = {"meta": "Metadados", "meta_relator": "Metadados + relator", "meta_tema": "Metadados + tema",
             "constante": "Constante", "taxa_recente": "Taxa recente"}


# ---------------------------------------------------------------- previsões

def carregar_previsoes() -> pd.DataFrame:
    """Tabela larga: uma linha por votação de teste, uma coluna por variante (critério AUROC).

    As linhas seguem a mesma ordem do script 26 (pivot das previsões de texto), para o
    bootstrap sortear as mesmas reamostras que ele.
    """
    texto = pd.read_parquet(PROC / "p1_texto_previsoes.parquet")
    larga = texto.pivot_table(index=["id", "ano_teste", "nominal", "proposicao_id"], columns=["variante", "criterio"],
                              values="p").reset_index()
    base = larga[["id", "ano_teste", "nominal", "proposicao_id"]].copy()
    base.columns = ["id", "ano_teste", "nominal", "proposicao_id"]
    cols = {v: larga[(v, CRITERIO)].to_numpy(float) for v, c in larga.columns if c == CRITERIO}
    out = base.assign(**{v: p for v, p in cols.items()})
    extras = ["p1_conteudo_previsoes.parquet", "p1_topicos_previsoes.parquet"]
    # fine-tuning com mais dados (33_finetune_mais_p1.py): entra se já rodou
    extras += [a for a in ["p1_finetune_mais_previsoes.parquet"] if (PROC / a).exists()]
    for arq in extras:
        d = pd.read_parquet(PROC / arq)
        d = d[d["criterio"] == CRITERIO].pivot(index="id", columns="variante", values="p")
        out = out.merge(d, left_on="id", right_index=True, how="left")
    b = pd.read_parquet(PROC / "p1_baseline_previsoes_auroc.parquet")
    b = b[b["modelo"].isin(["constante", "taxa_recente"])].pivot(index="id", columns="modelo", values="p")
    b.columns = [f"baseline|-|-|{m}" for m in b.columns]
    out = out.merge(b, left_on="id", right_index=True, how="left")
    out = out.drop(columns=[c for c in out.columns if "|" in c and c.split("|")[0].startswith(FORA)])
    variantes = [c for c in out.columns if "|" in c]
    falta = [v for v in variantes if out[v].isna().any()]
    if falta:
        print("AVISO: variantes sem previsão para todas as votações, fora do painel:", falta)
        out = out.drop(columns=falta)
    return out


def descrever(v: str) -> dict:
    rep, ent, forma, base = v.split("|")
    if rep == "baseline":
        grupo, rotulo = "Baselines", BASE_NOME[base]
    else:
        if base == "meta_tema":
            grupo = "Sobre o tema"
        elif base == "meta_relator":
            grupo = "Sobre o relator"
        elif ent == "ementa":
            grupo = "Ementa"
        elif "+" in rep:
            grupo = "Combinações"
        else:
            grupo = FORMA[forma].capitalize()
        rotulo = f"{REP.get(rep, rep)} · {'ementa' if ent == 'ementa' else 'texto integral'} · {FORMA[forma]}"
        if base in ("meta_tema", "meta_relator"):
            rotulo += f" · sobre {BASE_NOME[base].lower()}"
    return {"id": v, "rep": rep, "rep_nome": REP.get(rep, rep), "entrada": ent, "forma": forma, "base": base,
            "grupo": grupo, "rotulo": rotulo, "principal": v == "tfidf|texto|unico|meta",
            "ref": base_de(v)}


def base_de(v: str) -> str:
    """Baseline com que a variante se compara (o mesmo do script 26)."""
    rep, _, _, base = v.split("|")
    if rep == "baseline":
        return META
    return f"baseline|-|-|{'meta' if base == '-' else base}"


def carregar_merito(larga: pd.DataFrame) -> pd.DataFrame | None:
    """Previsões do rótulo alternativo (script 34) nas mesmas linhas e na mesma ordem da tabela larga.

    Mesma ordem = mesmas reamostras do bootstrap, então as duas versões ficam pareadas.
    """
    # 26 e 27 com --rotulo merito; se ainda não rodaram, as 4 variantes do script 34
    arqs = [PROC / a for a in ["p1_texto_previsoes_merito.parquet", "p1_conteudo_previsoes_merito.parquet"]]
    arqs = [a for a in arqs if a.exists()] or [a for a in [PROC / "p1_merito_previsoes.parquet"] if a.exists()]
    if not arqs:
        print("AVISO: sem previsões do rótulo alternativo (26/27 --rotulo merito ou 34); página Rótulos fica de fora")
        return None
    print("Rótulo mérito lido de:", ", ".join(a.name for a in arqs))
    m = pd.concat([pd.read_parquet(a) for a in arqs], ignore_index=True)
    if "criterio" in m:
        m = m[m["criterio"] == CRITERIO]
    p = m.pivot(index="id", columns="variante", values="p")
    y = m.drop_duplicates("id").set_index("id")["nominal"]
    out = larga[["id", "ano_teste", "proposicao_id"]].copy()
    out["nominal"] = out["id"].map(y)
    for v in p.columns:
        out[v] = out["id"].map(p[v])
    assert out.notna().all().all(), "o script 34 não cobre todas as votações de teste"
    out["nominal"] = out["nominal"].astype(int)
    assert (out["nominal"] >= larga["nominal"].to_numpy()).all(), "o alternativo deveria conter o principal"
    return out


def limiares(arquivos: list[str], larga: pd.DataFrame) -> pd.DataFrame:
    """Limiar escolhido na validação (maior F1 da classe positiva), por votação de teste e variante."""
    partes = []
    for arq in arquivos:
        if not (PROC / arq).exists():
            continue
        d = pd.read_parquet(PROC / arq)
        d = d[d["criterio"] == CRITERIO]
        if "modelo" in d:   # baselines ingênuos do passo 4.3
            d = d[d["modelo"].isin(["constante", "taxa_recente"])].assign(variante=lambda x: "baseline|-|-|" + x["modelo"])
        partes.append(d.pivot(index="id", columns="variante", values="limiar"))
    L = pd.concat(partes, axis=1)
    return L.loc[:, ~L.columns.duplicated()].reindex(larga["id"])


def fracao_treino(cat: pd.DataFrame) -> dict:
    """{ano de teste T: fração de disputadas nos anos de treino 2015..T−1} (cat traz o rótulo em "nominal")."""
    return {t: float(cat.loc[cat["ano_grupo"].between(2015, t - 1), "nominal"].mean()) for t in ANOS}


def classificacao(larga: pd.DataFrame, L: pd.DataFrame, variantes: list[str], frac_tr: dict,
                  prefixo: str = "") -> list[dict]:
    """Métricas de classe de cada variante em cada recorte e regra de limiar (pontuais, sem bootstrap).

    Regras (as do script 36): fracao_treino (limiar por posição: em cada ano de teste, as
    votações mais prováveis na proporção de disputadas dos anos de treino), fracao_real (a
    proporção real do ano, referência) e limiar_validacao (limiar de probabilidade de maior F1
    na validação, o dos passos 4.3 e 5.5). Também a AUROC somada, o Brier e o log loss.
    """
    y, ano = larga["nominal"].to_numpy(int), larga["ano_teste"].to_numpy()
    linhas = []
    for nome, anos in RECORTES.items():
        m = np.isin(ano, anos)
        if len(set(y[m])) < 2:
            continue
        frac_real = {a: float(y[m][ano[m] == a].mean()) for a in np.unique(ano[m])}
        for v in variantes:
            p = larga[v].to_numpy(float)[m]
            regras = {"fracao_treino": marcar_topk(p, ano[m], frac_tr), "fracao_real": marcar_topk(p, ano[m], frac_real)}
            if v in L.columns and L[v].notna().all():
                regras["limiar_validacao"] = p >= L[v].to_numpy(float)[m]
            mt = metricas(y[m], p, 0.5)
            for regra, c in regras.items():
                lin = {"v": prefixo + v, "recorte": nome, "regra": regra, "taxa": float(y[m].mean()),
                       "auroc": mt["auroc"], "brier": mt["brier"], "log_loss": mt["log_loss"], **metricas_classe(y[m], c)}
                if regra == "limiar_validacao":
                    lin["limiar_medio"] = float(L[v].to_numpy(float)[m].mean())
                linhas.append({k: (round(float(x), 4) if isinstance(x, (float, np.floating)) else x) for k, x in lin.items()})
    return linhas


# ---------------------------------------------------------------- métricas

def auroc_por_ano(y, P, ano, anos) -> np.ndarray:
    """AUROC dentro de cada ano para todas as colunas de P (anos × variantes); NaN se o ano tem uma classe só."""
    out = np.full((len(anos), P.shape[1]), np.nan)
    for i, a in enumerate(anos):
        m = ano == a
        ya, n1 = y[m], int(y[m].sum())
        n0 = len(ya) - n1
        if n1 == 0 or n0 == 0:
            continue
        r = rankdata(P[m], axis=0)
        out[i] = (r[ya == 1].sum(axis=0) - n1 * (n1 + 1) / 2) / (n1 * n0)
    return out


def ap_por_ano(y, P, ano, anos) -> np.ndarray:
    """AUPRC (precisão média) dentro de cada ano para todas as colunas de P (anos × variantes).

    Sem empates, a precisão média é a média da precisão na posição de cada disputada; as
    colunas com valores repetidos são recalculadas pela fórmula exata (tcc.metricas.precisao_media).
    """
    out = np.full((len(anos), P.shape[1]), np.nan)
    for i, a in enumerate(anos):
        m = ano == a
        ya, Pa = y[m], P[m]
        n1 = int(ya.sum())
        if n1 == 0 or n1 == len(ya):
            continue
        o = np.argsort(-Pa, axis=0, kind="mergesort")
        ys = ya[o]
        prec = np.cumsum(ys, axis=0) / np.arange(1, len(ya) + 1)[:, None]
        out[i] = (prec * ys).sum(axis=0) / n1
        empate = (np.diff(np.take_along_axis(Pa, o, axis=0), axis=0) == 0).any(axis=0)
        for j in np.nonzero(empate)[0]:
            out[i, j] = precisao_media(ya, Pa[:, j])
    return out


def sse_por_ano(y, P, ano, anos) -> tuple[np.ndarray, np.ndarray]:
    sse = np.array([((P[ano == a] - y[ano == a, None]) ** 2).sum(axis=0) for a in anos])
    n = np.array([(ano == a).sum() for a in anos])
    return sse, n


def reamostras(larga: pd.DataFrame) -> list[np.ndarray]:
    """As 2.000 reamostras do bootstrap (posições), as mesmas para todas as contas do painel."""
    rng = np.random.default_rng(SEMENTE)
    blocos = blocos_por_ano(larga["ano_teste"].to_numpy(), larga["proposicao_id"].astype(str))
    return [amostrar(blocos, rng) for _ in range(N_REPETICOES)]


def calcular(larga: pd.DataFrame, variantes: list[str], reps: list[np.ndarray]) -> list[dict]:
    y = larga["nominal"].to_numpy(int)
    ano = larga["ano_teste"].to_numpy()
    P = larga[variantes].to_numpy(float)
    A0 = auroc_por_ano(y, P, ano, ANOS)
    AP0 = ap_por_ano(y, P, ano, ANOS)
    S0, N0 = sse_por_ano(y, P, ano, ANOS)
    A = np.empty((N_REPETICOES, len(ANOS), len(variantes)))
    AP = np.empty_like(A)
    S = np.empty_like(A)
    N = np.empty((N_REPETICOES, len(ANOS)))
    for r, pos in enumerate(reps):
        A[r] = auroc_por_ano(y[pos], P[pos], ano[pos], ANOS)
        AP[r] = ap_por_ano(y[pos], P[pos], ano[pos], ANOS)
        S[r], N[r] = sse_por_ano(y[pos], P[pos], ano[pos], ANOS)
        if (r + 1) % 500 == 0:
            print(f"  bootstrap {r + 1}/{N_REPETICOES}")
    idx = {v: i for i, v in enumerate(variantes)}
    linhas = []
    for nome, anos in RECORTES.items():
        k = [ANOS.index(a) for a in anos]
        au0 = np.nanmean(A0[k], axis=0)
        au = np.nanmean(A[:, k], axis=1)
        ap0 = np.nanmean(AP0[k], axis=0)
        ap = np.nanmean(AP[:, k], axis=1)
        br0 = S0[k].sum(axis=0) / N0[k].sum()
        br = S[:, k].sum(axis=1) / N[:, k].sum(axis=1)[:, None]
        sel = np.isin(ano, anos)
        for v in variantes:
            i = idx[v]
            lin = {"v": v, "recorte": nome, "auroc": au0[i], "auprc": ap0[i], "brier": br0[i],
                   "n": int(sel.sum()), "nominais": int(y[sel].sum())}
            for chave, ref in [("meta", META), ("base", base_de(v))]:
                if ref == v or ref not in idx:
                    continue
                j = idx[ref]
                d = au[:, i] - au[:, j]
                da = ap[:, i] - ap[:, j]
                g = 1 - br[:, i] / br[:, j]
                lin |= {f"ga_{chave}": ap0[i] - ap0[j], f"ga_{chave}_lo": np.nanquantile(da, .025),
                        f"ga_{chave}_hi": np.nanquantile(da, .975), f"ga_{chave}_frac": float(np.nanmean(da > 0))}
                lin |= {f"g_{chave}": au0[i] - au0[j], f"g_{chave}_lo": np.nanquantile(d, .025),
                        f"g_{chave}_hi": np.nanquantile(d, .975), f"g_{chave}_frac": float(np.nanmean(d > 0)),
                        f"gb_{chave}": 1 - br0[i] / br0[j], f"gb_{chave}_lo": np.nanquantile(g, .025),
                        f"gb_{chave}_hi": np.nanquantile(g, .975)}
            linhas.append({k2: (round(float(x), 4) if isinstance(x, (float, np.floating)) else x)
                           for k2, x in lin.items()})
    return linhas


# ---------------------------------------------------------------- dentro dos modelos

def ler(arq: str) -> pd.DataFrame | None:
    caminho = PROC / arq
    if not caminho.exists():
        print(f"AVISO: {arq} não encontrado; a parte do painel que usa ele fica vazia")
        return None
    return pd.read_parquet(caminho) if arq.endswith(".parquet") else pd.read_csv(caminho)


def hiperparametros() -> list[dict]:
    linhas = []
    # rótulo mérito: mesmas colunas, variante com o prefixo "alt:" (como no HTML)
    for arq, pre in [("p1_texto_validacao.csv", ""), ("p1_texto_validacao_merito.csv", "alt:")]:
        val = ler(arq)
        if val is None:
            continue
        val = val[val["criterio"] == CRITERIO]
        for r in val.itertuples():
            linhas.append({"v": pre + r.variante, "ano": int(r.ano_teste), "C": r.C, "w": r.w,
                           "cfg": "", "auroc_val": r.auroc_validacao})
    top = ler("p1_topicos_validacao.csv")
    if top is not None:
        top = top[top["criterio"] == CRITERIO]
        for r in top.itertuples():
            if r.variante.startswith(FORA):
                continue
            linhas.append({"v": r.variante, "ano": int(r.ano_teste), "C": r.C, "w": None,
                           "cfg": str(r.cfg), "auroc_val": r.auroc_validacao})
    return [{k: (None if isinstance(x, float) and np.isnan(x) else x) for k, x in d.items()} for d in linhas]


def coeficientes() -> list[dict]:
    partes = [ler(a) for a in ["p1_baseline_coeficientes.csv", "p1_tema_coeficientes.csv"]]   # 22 e 37
    partes = [p for p in partes if p is not None]
    if not partes:
        return []
    t = pd.concat(partes, ignore_index=True)
    t = t[t["variavel"] != "(intercepto)"]
    return t[["ano_teste", "modelo", "variavel", "categoria", "coef", "n_treino", "taxa_treino"]].round(4).to_dict("records")


def topicos() -> list[dict]:
    return []   # tópicos fora do trabalho desde 09/11/2026


def correlacoes() -> list[dict]:
    partes = [ler(a) for a in ["p1_conteudo_correlacoes.csv", "p1_topicos_correlacoes.csv"]]
    t = pd.concat([p for p in partes if p is not None]).drop_duplicates(["variante", "criterio", "medida"])
    t = t[(t["criterio"] == CRITERIO) & ~t["variante"].str.startswith(FORA)]
    return t[["variante", "medida", "spearman_media_anos"]].round(3).to_dict("records")


def pesos() -> list[dict]:
    t = ler("p1_texto_pesos.csv")
    if t is None:
        return []
    return t[["variante", "ano_teste", "termo", "coef", "n_treino", "taxa_treino"]].round(4).to_dict("records")


def sementes() -> list[dict]:
    """Correlação média entre as previsões das sementes do fine-tuning, por ano previsto."""
    linhas = []
    for ent in ["texto", "ementa"]:
        f = ler(f"p1_finetune_previsoes_{ent}.parquet")
        if f is None:
            continue
        f = f[f["semente"] >= 0]   # semente -1: linha avulsa por ano, fora da comparação entre sementes
        for ano, g in f.groupby("ano_previsto"):
            w = g.pivot(index="id", columns="semente", values="p").corr(method="spearman").to_numpy()
            linhas.append({"entrada": ent, "ano": int(ano), "corr": round(float(w[np.triu_indices_from(w, 1)].mean()), 3),
                           "n": int(g["id"].nunique())})
    return linhas


# ---------------------------------------------------------------- subgrupos e votações

# Variantes das páginas Subgrupos e Votações: texto integral, só texto e modelo único, mais os metadados.
VARIANTES_SUB = [META, "tfidf|texto|unico|meta", "tfidf|texto|so_texto|-", "estrutura|texto|unico|meta",
                 "estrutura|texto|so_texto|-", "e5|texto|unico|meta", "e5|texto|so_texto|-",
                 "ft|texto|so_texto|-",
                 "ft_antigos|texto|so_texto|-", "ft_antigos_pedacos|texto|so_texto|-"]
RECORTES_SUB = ["Teste 2019–2025", "Bolsonaro", "Lula III"]
DIMENSOES = {"objeto_votado": "Objeto votado", "sigla": "PL × MPV", "tipo_autor": "Tipo de autor",
             "campo_autor": "Campo do autor", "tamanho": "Tamanho do texto", "tema": "Tema oficial"}
MIN_TEMA = (40, 8)   # um tema entra nos subgrupos com pelo menos 40 votações e 8 nominais no teste


def temas_por_proposicao() -> pd.Series | None:
    arqs = sorted((RAIZ / "dados" / "brutos" / "proposicoes").glob("proposicoesTemas-*.csv"))
    if not arqs:
        print("AVISO: proposicoesTemas-*.csv não encontrados; sem o recorte por tema")
        return None
    t = pd.concat([pd.read_csv(f, sep=";", dtype=str, usecols=["uriProposicao", "tema"], encoding="utf-8-sig")
                   for f in arqs])
    t["proposicao_id"] = t["uriProposicao"].str.rsplit("/", n=1).str[-1]
    t = t.dropna(subset=["tema"]).drop_duplicates(["proposicao_id", "tema"])
    return t.groupby("proposicao_id")["tema"].agg(sorted)


def categorias() -> tuple[pd.DataFrame, list[float]]:
    """Categorias de todas as votações da P1 desde 2015 (para os subgrupos e a taxa de nominais por ano)."""
    vot = pd.read_parquet(PROC / "p1_votacoes.parquet")[["id", "data", "ano", "proposicao_id", "sigla", "numero",
                                                         "ano_prop", "ementa", "nominal"]]
    div = ler("p1_divisao.parquet")
    c = vot.merge(div[["id", "ano_grupo"]], on="id", how="left") if div is not None else vot.assign(ano_grupo=vot["ano"])
    c = (c.merge(pd.read_parquet(PROC / "p1_objeto.parquet"), on="id", how="left")
          .merge(pd.read_parquet(PROC / "p1_autoria.parquet")[["id", "tipo_autor", "campo_autor", "nome_autor"]], on="id", how="left")
          .merge(pd.read_parquet(PROC / "texto_estrutura.parquet")[["id", "palavras"]], on="id", how="left"))
    c = c[c["ano_grupo"] >= 2015].copy()
    c["proposicao_id"] = c["proposicao_id"].astype(str)
    c["nominal"] = c["nominal"].astype(int)
    tem = c["palavras"].fillna(0) > 0
    teste = c["ano_grupo"].between(2019, 2025) & tem
    q = [float(x) for x in np.quantile(c.loc[teste, "palavras"], [1 / 3, 2 / 3])]
    c["tamanho"] = np.select([~tem, c["palavras"] <= q[0], c["palavras"] <= q[1]],
                             ["sem texto", f"curto (até {q[0]:.0f} palavras)", f"médio ({q[0]:.0f} a {q[1]:.0f})"],
                             f"longo (mais de {q[1]:.0f})")
    temas = temas_por_proposicao()
    c["tema"] = c["proposicao_id"].map(temas) if temas is not None else None
    c["tema"] = c["tema"].apply(lambda x: x if isinstance(x, list) else [])
    for col in ["objeto_votado", "tipo_autor", "campo_autor", "sigla"]:
        c[col] = c[col].fillna("(sem valor)").astype(str)
    return c, q


def mascaras(c: pd.DataFrame) -> list[tuple[str, str, np.ndarray]]:
    """(dimensão, categoria, máscara) de cada subgrupo, sobre as linhas de c."""
    out = []
    for dim in DIMENSOES:
        if dim == "tema":
            n = c.explode("tema").groupby("tema")["nominal"].agg(["size", "sum"])
            for tema in n[(n["size"] >= MIN_TEMA[0]) & (n["sum"] >= MIN_TEMA[1])].sort_values("size", ascending=False).index:
                out.append((dim, tema, c["tema"].apply(lambda l, t=tema: t in l).to_numpy()))
        else:
            for cat in c[dim].value_counts().index:
                out.append((dim, cat, (c[dim] == cat).to_numpy()))
    return out


def ranks_ano(y, P, ano, anos) -> list:
    """Por ano: posições, quem é positiva, ranks no ano inteiro e dentro da própria classe (base da AUROC no contexto)."""
    out = []
    for a in anos:
        idx = np.where(ano == a)[0]
        ya, Pa = y[idx], P[idx]
        pos = ya == 1
        R = rankdata(Pa, axis=0)
        Rc = np.full_like(R, np.nan)
        if pos.any():
            Rc[pos] = rankdata(Pa[pos], axis=0)
        if (~pos).any():
            Rc[~pos] = rankdata(Pa[~pos], axis=0)
        out.append((idx, pos, R, Rc, int(pos.sum()), int((~pos).sum())))
    return out


def auroc_contexto(rk: list, m: np.ndarray, a_dentro: np.ndarray):
    """AUROC no contexto do ano: pares (disputada, simbólica) do mesmo ano com pelo menos uma votação do subgrupo.

    Devolve (anos × variantes) a AUROC e as duas metades: disputadas do subgrupo contra todas as
    simbólicas do ano, e simbólicas do subgrupo contra todas as disputadas do ano. Os pares com as
    duas votações no subgrupo entram nas duas metades e são descontados uma vez, com a AUROC
    dentro do subgrupo (`a_dentro`, anos × variantes).
    """
    nv = rk[0][2].shape[1]
    ctx = np.full((len(rk), nv), np.nan)
    dis, sim = ctx.copy(), ctx.copy()
    for i, (idx, pos, R, Rc, npos, nneg) in enumerate(rk):
        ma = m[idx]
        pm, nm = pos & ma, ~pos & ma
        npm, nnm = int(pm.sum()), int(nm.sum())
        if npos == 0 or nneg == 0 or npm + nnm == 0:
            continue
        u1 = (R[pm] - Rc[pm]).sum(axis=0)              # simbólicas do ano abaixo de cada disputada do subgrupo
        u2 = (npos - (R[nm] - Rc[nm])).sum(axis=0)     # disputadas do ano acima de cada simbólica do subgrupo
        u12 = a_dentro[i] * npm * nnm if npm and nnm else 0
        ctx[i] = (u1 + u2 - u12) / (npm * nneg + nnm * npos - npm * nnm)
        if npm:
            dis[i] = u1 / (npm * nneg)
        if nnm:
            sim[i] = u2 / (nnm * npos)
    return ctx, dis, sim


def subgrupos(larga: pd.DataFrame, cat: pd.DataFrame, reps: list[np.ndarray]) -> tuple[list, list, list]:
    """AUROC/ano e ganho sobre os metadados em cada subgrupo, com o mesmo bootstrap pareado.

    Duas medidas: dentro do subgrupo (só as votações da categoria) e no contexto do ano (as
    votações da categoria comparadas com todas as do ano, ver auroc_contexto).
    """
    vs = [v for v in VARIANTES_SUB if v in larga.columns]
    t = larga[["id"]].merge(cat, on="id", how="left")
    assert len(t) == len(larga)
    # subgrupo com menos de 10 votações ou 5 nominais no teste não dá AUROC estável: fica fora
    ynom = larga["nominal"].to_numpy(int)
    subs = [(d, k, m) for d, k, m in mascaras(t) if m.sum() >= 10 and ynom[m].sum() >= 5]
    y, ano, P = larga["nominal"].to_numpy(int), larga["ano_teste"].to_numpy(), larga[vs].to_numpy(float)
    A0 = np.array([auroc_por_ano(y[m], P[m], ano[m], ANOS) for _, _, m in subs])            # sub × ano × var
    rk0 = ranks_ano(y, P, ano, ANOS)
    ctx0 = [auroc_contexto(rk0, m, A0[s]) for s, (_, _, m) in enumerate(subs)]
    C0 = np.array([c[0] for c in ctx0])
    A = np.empty((len(reps), len(subs), len(ANOS), len(vs)))
    C = np.empty_like(A)
    for r, pos in enumerate(reps):
        yr, ar, Pr = y[pos], ano[pos], P[pos]
        rkr = ranks_ano(yr, Pr, ar, ANOS)
        for s, (_, _, m) in enumerate(subs):
            mr = m[pos]
            A[r, s] = auroc_por_ano(yr[mr], Pr[mr], ar[mr], ANOS)
            C[r, s] = auroc_contexto(rkr, mr, A[r, s])[0]
        if (r + 1) % 500 == 0:
            print(f"  subgrupos {r + 1}/{len(reps)}")
    linhas, por_ano = [], []
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # média de anos todos sem AUROC num subgrupo pequeno
        for s, (dim, k, m) in enumerate(subs):
            for nome in RECORTES_SUB:
                ks = [ANOS.index(a) for a in RECORTES[nome]]
                sel = m & np.isin(ano, RECORTES[nome])
                au0 = np.nanmean(A0[s][ks], axis=0)
                au = np.nanmean(A[:, s][:, ks], axis=1)
                cx0 = np.nanmean(C0[s][ks], axis=0)
                cx = np.nanmean(C[:, s][:, ks], axis=1)
                dis0, sim0 = np.nanmean(ctx0[s][1][ks], axis=0), np.nanmean(ctx0[s][2][ks], axis=0)
                validos = int(np.isfinite(A0[s][ks, 0]).sum())
                for i, v in enumerate(vs):
                    lin = {"dim": dim, "cat": k, "recorte": nome, "v": v, "auroc": au0[i], "anos": validos,
                           "n": int(sel.sum()), "nominais": int(y[sel].sum()),
                           "auroc_ctx": cx0[i], "ctx_disp": dis0[i], "ctx_simb": sim0[i]}
                    if v != META:
                        d = au[:, i] - au[:, 0]
                        lin |= {"g_meta": au0[i] - au0[0], "g_meta_lo": np.nanquantile(d, .025),
                                "g_meta_hi": np.nanquantile(d, .975), "g_meta_frac": float(np.nanmean(d > 0))}
                        dc = cx[:, i] - cx[:, 0]
                        lin |= {"g_ctx": cx0[i] - cx0[0], "g_ctx_lo": np.nanquantile(dc, .025),
                                "g_ctx_hi": np.nanquantile(dc, .975), "g_ctx_frac": float(np.nanmean(dc > 0))}
                    linhas.append(lin)
            for j, a in enumerate(ANOS):
                sel = m & (ano == a)
                por_ano.append({"dim": dim, "cat": k, "ano": a, "n": int(sel.sum()), "nominais": int(y[sel].sum()),
                                **{v: A0[s, j, i] for i, v in enumerate(vs)},
                                "ctx": {v: round(float(C0[s, j, i]), 4) for i, v in enumerate(vs) if np.isfinite(C0[s, j, i])}})
    taxa = []
    for dim in DIMENSOES:
        t2 = cat.explode("tema") if dim == "tema" else cat
        cats = {k for d, k, _ in subs if d == dim}
        g = t2[t2[dim].isin(cats)].groupby([dim, "ano_grupo"])["nominal"].agg(["size", "sum"]).reset_index()
        taxa += [{"dim": dim, "cat": r[dim], "ano": int(r["ano_grupo"]), "n": int(r["size"]), "nominais": int(r["sum"])}
                 for _, r in g.iterrows()]
    arred = lambda l: [{k: (round(float(x), 4) if isinstance(x, (float, np.floating)) else x) for k, x in d.items()} for d in l]
    return arred(linhas), arred(por_ano), taxa


def votacoes(larga: pd.DataFrame, cat: pd.DataFrame) -> dict:
    """Uma linha por votação de teste: dados da proposição e, por variante, p, posição no ano e acerto.

    Acerto sem limiar, coerente com a AUROC: em cada ano, as k votações de maior previsão
    contam como "prevista nominal", com k = número de nominais que o ano teve. O limiar
    da validação (maior F1) não serve aqui: ele mede a calibração de cada modelo (o do
    TF-IDF fica em 0,02 em vários anos e marca quase tudo como nominal).
    """
    vs = [v for v in VARIANTES_SUB if v in larga.columns]
    t = larga[["id", "ano_teste", "nominal"] + vs].merge(cat.drop(columns=["nominal"]), on="id", how="left")
    cols = ["id", "ano", "data", "prop", "ementa", "nominal", "objeto_votado", "tipo_autor", "campo_autor",
            "nome_autor", "tamanho", "tema"]
    base = pd.DataFrame({"id": t["id"], "ano": t["ano_teste"], "data": pd.to_datetime(t["data"]).dt.strftime("%d/%m/%Y"),
                         "prop": t["sigla"] + " " + t["numero"].astype(str) + "/" + t["ano_prop"].astype(str),
                         "ementa": t["ementa"].fillna("").str.slice(0, 600), "nominal": t["nominal"],
                         "objeto_votado": t["objeto_votado"], "tipo_autor": t["tipo_autor"],
                         "campo_autor": t["campo_autor"], "nome_autor": t["nome_autor"].fillna(""),
                         "tamanho": t["tamanho"], "tema": t["tema"].apply(lambda l: "; ".join(l))})
    linhas = base.to_dict("split")["data"]
    return {"cols": cols, "linhas": linhas, "prev": posicoes(t, vs)}


def posicoes(t: pd.DataFrame, vs: list[str]) -> dict:
    """{variante: [[p, percentil no ano, acerto]]} na ordem das linhas de t (rótulo em t["nominal"])."""
    prev = {}
    for v in vs:
        p = t[v].to_numpy(float)
        pct = t.groupby("ano_teste")[v].rank(pct=True).to_numpy()
        posicao = t.groupby("ano_teste")[v].rank(ascending=False, method="first").to_numpy()
        k = t.groupby("ano_teste")["nominal"].transform("sum").to_numpy()
        acerto = ((posicao <= k).astype(int) == t["nominal"].to_numpy()).astype(int)
        prev[v] = [[round(float(a), 4), round(float(b), 3), int(c)] for a, b, c in zip(p, pct, acerto)]
    return prev


# ---------------------------------------------------------------- HTML

def sem_nan(x):
    """NaN e infinito viram null no JSON."""
    if isinstance(x, dict):
        return {k: sem_nan(v) for k, v in x.items()}
    if isinstance(x, list):
        return [sem_nan(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, np.integer):
        return int(x)
    return x


def main() -> None:
    larga = carregar_previsoes()
    variantes = [c for c in larga.columns if "|" in c]
    print(f"{len(variantes)} variantes, {len(larga)} votações de teste; bootstrap com {N_REPETICOES} reamostras")
    reps = reamostras(larga)
    cat, cortes = categorias()
    sub, sub_ano, taxa = subgrupos(larga, cat, reps)
    dados = {"variantes": [descrever(v) for v in variantes], "metricas": calcular(larga, variantes, reps),
             "recortes": list(RECORTES), "hiper": hiperparametros(), "coef": coeficientes(),
             "topicos": topicos(), "correl": correlacoes(), "sementes": sementes(), "pesos": pesos(),
             "dimensoes": DIMENSOES, "sub": sub, "sub_ano": sub_ano, "taxa": taxa,
             "variantes_sub": [v for v in VARIANTES_SUB if v in variantes], "votacoes": votacoes(larga, cat)}
    Lp = limiares(["p1_texto_previsoes.parquet", "p1_conteudo_previsoes.parquet", "p1_topicos_previsoes.parquet",
                   "p1_finetune_mais_previsoes.parquet", "p1_baseline_previsoes_auroc.parquet"], larga)
    dados["classif"] = classificacao(larga, Lp, variantes, fracao_treino(cat))
    merito = carregar_merito(larga)
    if merito is not None:
        vm = [c for c in merito.columns if "|" in c]
        cat_m = cat.copy()
        alt = pd.read_parquet(PROC / "p1_votacoes.parquet").set_index("id")["merito_nominal_mesmo_dia"]
        cat_m["nominal"] = cat_m["id"].map(alt).astype(int)
        print("Rótulo mérito: métricas e subgrupos")
        sub_m, sub_ano_m, taxa_m = subgrupos(merito, cat_m, reps)
        La = limiares(["p1_texto_previsoes_merito.parquet", "p1_conteudo_previsoes_merito.parquet"], merito)
        dados["classif"] += classificacao(merito, La, vm, fracao_treino(cat_m), "alt:")
        # aba Votações: as mesmas linhas, com o rótulo mérito e as previsões treinadas nele
        assert merito["id"].tolist() == [l[0] for l in dados["votacoes"]["linhas"]]
        dados["votacoes"]["prev_alt"] = posicoes(merito, [v for v in VARIANTES_SUB if v in merito.columns])
        dados["votacoes"]["nominal_alt"] = merito["nominal"].astype(int).tolist()
        dados["rotulo_alt"] = {"variantes": vm, "metricas": calcular(merito, vm, reps),
                               "sub": sub_m, "sub_ano": sub_ano_m, "taxa": taxa_m}
        t = next(m for m in dados["rotulo_alt"]["metricas"]
                 if m["v"] == "tfidf|texto|unico|meta" and m["recorte"] == "Teste 2019–2025")
        print(f"Conferência (rótulo mérito): TF-IDF modelo único, AUROC/ano {t['auroc']:.3f}, "
              f"ganho {t['g_meta']:+.3f} ({t['g_meta_lo']:+.3f} a {t['g_meta_hi']:+.3f})")
    else:
        dados["rotulo_alt"] = None
    modelo = (RAIZ / "scripts" / "modelos" / "30_painel_p1.html").read_text(encoding="utf-8")
    html = modelo.replace("/*__DADOS__*/null", json.dumps(sem_nan(dados), ensure_ascii=False, allow_nan=False, default=str))
    SAIDA.parent.mkdir(exist_ok=True)
    SAIDA.write_text(html, encoding="utf-8")
    principal = next(m for m in dados["metricas"] if m["v"] == "tfidf|texto|unico|meta" and m["recorte"] == "Teste 2019–2025")
    print(f"Conferência: TF-IDF modelo único, AUROC/ano {principal['auroc']:.3f}, "
          f"ganho {principal['g_meta']:+.3f} ({principal['g_meta_lo']:+.3f} a {principal['g_meta_hi']:+.3f})")
    print(f"Salvo em {SAIDA.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
