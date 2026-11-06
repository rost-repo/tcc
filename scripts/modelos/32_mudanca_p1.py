"""Passo 5.7: o que a negociação mudou no texto ajuda a prever a votação nominal? (P1)

Nos resultados do 5.5, o ganho do texto se concentra nos substitutivos e nas
subemendas, justamente onde o relator reescreveu a proposta. Este passo mede
a diferença entre o texto votado e o original (scripts/dados/25_texto_original.py)
e testa se ela acrescenta algo, com o mesmo desenho do 5.5 e do 5.6 (D33,
D37): janela crescente, C e pesos escolhidos na validação interna e bootstrap
pareado por proposição. Só o critério AUROC do C.

Original de cada votação: em projeto e MP, o próprio texto votado (nada
mudou); nos outros objetos, o texto da proposição como apresentada. Votação
com texto reescrito cujo original não foi achado fica com a marca
sem_original e as medidas zeradas; votação sem texto votado também.

Medidas da mudança (sobre o texto_tfidf: minúsculas, sem acento, sem números
nem stopwords), cinco colunas, log1p quando é contagem, padronizadas no treino:
- quanto_mudou: 1 − Jaccard entre os conjuntos de palavras do original e do
  votado (0 = mesmas palavras, 1 = nenhuma em comum);
- razao_tamanho: log((palavras do votado + 1) / (palavras do original + 1));
- parte_nova: fração das palavras distintas do votado que não estão no original;
- parte_removida: fração das palavras distintas do original que saíram;
- sem_original: 1 se o texto foi reescrito e o original não foi achado.
Texto novo: as palavras do votado que não estão no original, na ordem em que
aparecem, como um texto à parte (vazio quando nada mudou), com o mesmo TF-IDF
do 5.5 (vocabulário e IDF só do treino).

Variantes novas (modelo único sobre os metadados; pesos em
{0; 0,01; 0,1; 1; 10; 100}, escolhidos com o C):
- mudanca|texto|unico|meta: metadados + medidas × w;
- novo|texto|unico|meta: metadados + TF-IDF do texto novo × w;
- tfidf+mudanca|texto|unico|meta: metadados + TF-IDF do votado × w_t +
  medidas × w_m (w_m = 0 é o TF-IDF do 5.5);
- tfidf+novo|texto|unico|meta: metadados + TF-IDF do votado × w_t + TF-IDF do
  texto novo × w_n.

Comparações (AUROC média por ano no teste, IC 95%): cada variante nova contra
os metadados; as duas combinadas contra o TF-IDF do 5.5 (a mudança acrescenta
algo ao texto votado?); e, só nas votações com texto reescrito, o mesmo,
porque é ali que a mudança pode aparecer.

Reusa o cache do 5.5 (dados/processados/texto_cache/) e guarda as variantes
novas lá (mudanca__texto__unico__meta.pkl etc.). Se o texto_original mudar,
apague esses quatro arquivos do cache antes de rodar de novo. As duas combinadas têm 36 combinações de peso: devem levar algo como
o 27.

Entradas: as do passo 5.5, texto_original.parquet e p1_texto_previsoes.parquet.
Saídas: dados/processados/p1_mudanca_previsoes.parquet (as variantes novas, no
        formato do 5.5), p1_mudanca_comparacoes.csv e p1_mudanca_medidas.csv
        (as medidas de cada votação, para conferir).

Uso:
    uv run python scripts/modelos/32_mudanca_p1.py
"""

import importlib.util

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.preprocessing import StandardScaler

from tcc.bootstrap import intervalo, medir, reamostrar
from tcc.camara import RAIZ

PROC = RAIZ / "dados" / "processados"
_spec = importlib.util.spec_from_file_location("b26", RAIZ / "scripts" / "modelos" / "26_texto_p1.py")
b26 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(b26)
CRITERIO = "auroc"
ORIGINAL = {"projeto", "mpv"}
MEDIDAS = ["quanto_mudou", "razao_tamanho", "parte_nova", "parte_removida", "sem_original"]
META, TFIDF = "baseline|-|-|meta", "tfidf|texto|unico|meta"
NOVAS = ["mudanca|texto|unico|meta", "novo|texto|unico|meta", "tfidf+mudanca|texto|unico|meta",
         "tfidf+novo|texto|unico|meta"]
COMPARACOES = [(v, META) for v in NOVAS] + [("tfidf+mudanca|texto|unico|meta", TFIDF),
                                             ("tfidf+novo|texto|unico|meta", TFIDF), (TFIDF, META)]


def medidas(d: pd.DataFrame) -> pd.DataFrame:
    """Medidas da mudança e texto novo de cada votação (alinhado com d)."""
    orig = pd.read_parquet(PROC / "texto_original.parquet")
    orig = orig[orig["motivo_sem_texto"].fillna("").eq("")].set_index("proposicao_id")["texto_tfidf"]
    linhas = []
    for r in d[["objeto_votado", "proposicao_id", "tem_texto", "texto_tfidf"]].itertuples():
        votado = r.texto_tfidf.split() if r.tem_texto else []
        reescrito = r.objeto_votado not in ORIGINAL
        original = orig.get(str(r.proposicao_id)) if reescrito else " ".join(votado)
        if not votado or original is None:
            linhas.append({"quanto_mudou": 0.0, "razao_tamanho": 0.0, "parte_nova": 0.0, "parte_removida": 0.0,
                           "sem_original": float(bool(votado) and reescrito), "texto_novo": ""})
            continue
        o = original.split()
        sv, so = set(votado), set(o)
        uniao = sv | so
        linhas.append({"quanto_mudou": 1 - len(sv & so) / len(uniao) if uniao else 0.0,
                       "razao_tamanho": float(np.log((len(votado) + 1) / (len(o) + 1))),
                       "parte_nova": len(sv - so) / len(sv), "parte_removida": len(so - sv) / len(so) if so else 0.0,
                       "sem_original": 0.0, "texto_novo": " ".join(w for w in votado if w not in so)})
    return pd.DataFrame(linhas, index=d.index)


def bloco_medidas(m: pd.DataFrame, tr, pr):
    x = m[MEDIDAS].to_numpy(float)
    sc = StandardScaler().fit(x[tr])
    return sc.transform(x[tr]), sc.transform(x[pr])


def bloco_novo(d: pd.DataFrame, tr, pr):
    return b26.tfidf(d["texto_novo"].to_numpy(), d["proposicao_id"].astype(str).to_numpy(), tr, pr)


def grade(B, nome: str):
    """{(v, C, pesos): p} da variante, para cada ano previsto v (o mesmo laço do 26 e do 27)."""
    out = {}
    for v in b26.ANOS:
        tr, pr = B.anos_idx(v)
        ma, mb = b26.bloco_meta(B.d, tr, pr, [], False, B.mt)
        blocos = []
        if "tfidf" in nome:
            blocos.append(b26.bloco_texto("tfidf", "texto", B.d, B.e5, B.ft, tr, pr))
        if "mudanca" in nome:
            blocos.append(bloco_medidas(B.d, tr, pr))
        if "novo" in nome:
            blocos.append(bloco_novo(B.d, tr, pr))
        grades = [[(w,) for w in b26.PESOS]] if len(blocos) == 1 else [[(a, b) for a in b26.PESOS for b in b26.PESOS]]
        for ws in grades[0]:
            a = b26.juntar([ma] + [w * x[0] for w, x in zip(ws, blocos)])
            b = b26.juntar([mb] + [w * x[1] for w, x in zip(ws, blocos)])
            ps = Parallel(n_jobs=-1)(delayed(b26.ajustar_prever)(a, B.y[tr], b, c) for c in b26.GRADE_C)
            chave = ws[0] if len(ws) == 1 else ws
            out.update({(v, c, chave): p for c, p in zip(b26.GRADE_C, ps)})
        print(f"    {nome}: ano {v} pronto", flush=True)
    return out


def main() -> None:
    b26.CACHE.mkdir(parents=True, exist_ok=True)
    B = b26.Base(*b26.carregar())
    m = medidas(B.d)
    for col in MEDIDAS + ["texto_novo"]:
        B.d[col] = m[col]
    reescrito = ~B.d["objeto_votado"].isin(ORIGINAL)
    teste = B.d["ano_grupo"].between(2019, 2025)
    print(f"Votações desde 2015: {len(B.d)}; com texto reescrito: {int(reescrito.sum())}, "
          f"das quais sem original: {int(B.d['sem_original'].sum())}")
    print("\nMédia das medidas por objeto votado e resultado (votações com texto reescrito e original):")
    ok = reescrito & B.d["sem_original"].eq(0) & B.d["tem_texto"]
    print(B.d[ok].groupby(["objeto_votado", "nominal"])[MEDIDAS[:4]].mean().round(3).to_string())
    B.d.loc[:, ["id", "objeto_votado", "nominal"] + MEDIDAS].assign(
        palavras_novas=B.d["texto_novo"].str.split().str.len()).to_csv(PROC / "p1_mudanca_medidas.csv", index=False)

    novas, val = [], []
    for nome in NOVAS:
        print(f"\n{nome}", flush=True)
        g = b26.com_cache(nome, lambda: grade(B, nome))
        p, v = b26.teste(B, g, CRITERIO, nome)
        novas.append(p), val.extend(v)
    novas = pd.concat(novas, ignore_index=True).merge(B.d[["id", "nominal", "proposicao_id"]], on="id")
    novas["nominal"] = novas["nominal"].astype(int)
    novas.to_parquet(PROC / "p1_mudanca_previsoes.parquet", index=False)

    antigas = pd.read_parquet(PROC / "p1_texto_previsoes.parquet")
    antigas = antigas[(antigas["criterio"] == CRITERIO) & antigas["variante"].isin([META, TFIDF])]
    prev = pd.concat([antigas, novas], ignore_index=True)
    larga = prev.pivot_table(index=["id", "ano_teste", "nominal", "proposicao_id"], columns="variante",
                             values="p").reset_index()
    larga = larga.merge(B.d[["id", "objeto_votado"]], on="id")
    linhas = []
    for recorte, sel in [("todas", np.ones(len(larga), bool)),
                         ("texto reescrito", ~larga["objeto_votado"].isin(ORIGINAL).to_numpy())]:
        sub = larga[sel]
        y, ano, grupo = sub["nominal"].to_numpy(int), sub["ano_teste"].to_numpy(), sub["proposicao_id"].astype(str)
        previsoes = {v: sub[v].to_numpy(float) for v in [META, TFIDF] + NOVAS}
        reps = reamostrar(y, previsoes, ano, grupo)
        ponto = medir(y, previsoes, ano)
        for a, b in COMPARACOES:
            dif = reps[(a, "auroc_media_ano")] - reps[(b, "auroc_media_ano")]
            linhas.append({"recorte": recorte, "variante": a, "contra": b, "votacoes": len(sub),
                           "nominais": int(y.sum()), "auroc_variante": ponto[(a, "auroc_media_ano")],
                           "auroc_contra": ponto[(b, "auroc_media_ano")],
                           "diferenca": ponto[(a, "auroc_media_ano")] - ponto[(b, "auroc_media_ano")],
                           "ic_inf": intervalo(dif)[0], "ic_sup": intervalo(dif)[1],
                           "frac_positiva": float(np.mean(dif > 0))})
    comp = pd.DataFrame(linhas)
    comp.to_csv(PROC / "p1_mudanca_comparacoes.csv", index=False)

    val = pd.DataFrame(val)
    pd.set_option("display.width", 250)
    pd.set_option("display.float_format", "{:.3f}".format)
    print("\n== Pesos escolhidos na validação (por ano de teste)")
    print(val[["variante", "ano_teste", "C", "w", "auroc_validacao"]].to_string(index=False))
    print("\n== Comparações (AUROC média por ano no teste; IC 95% do bootstrap pareado)")
    print(comp.to_string(index=False))
    print("\nSalvo em dados/processados/p1_mudanca_previsoes.parquet, p1_mudanca_comparacoes.csv e p1_mudanca_medidas.csv")


if __name__ == "__main__":
    main()
