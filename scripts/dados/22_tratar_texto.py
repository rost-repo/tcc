"""Passo 5.1: tratamento do texto normativo para os modelos da etapa 5 (D36).

Gera duas versões do texto normativo de cada votação da P1 (regras e motivos
em src/tcc/texto.py, seção "Etapa 5, passo 5.1"):
- texto_limpo, para os embeddings e as medidas de estrutura: desfaz a
  hifenização de fim de linha (junta "contri-/buição" só se "contribuição"
  for mais frequente no corpus que "contri-buição"; mantém o hífen de
  compostos, ênclises e incisos) e troca quebras de linha por espaço;
- texto_tfidf, para o TF-IDF: o texto_limpo em minúsculas, sem acentos, sem
  números e sem stopwords (dados/manuais/stopwords_pt.txt: NLTK/Snowball
  menos "não", "nem" e "sem"), só palavras de 2 letras ou mais.

Votações sem texto (tem_texto falso no corpus, 2.6) ficam com as duas
versões vazias: na etapa 5 elas entram com o vetor de texto zerado, para o
teste ser o mesmo da etapa 4.

Imprime quanto cada regra mudou e salva, para conferência manual, uma
amostra de hífens de fim de linha (até 30 juntados e 30 mantidos, no máximo
um por votação, sorteados com semente 0).

Entradas: dados/processados/corpus_p1.parquet (2.6),
          dados/manuais/stopwords_pt.txt.
Saídas: dados/processados/texto_tratado.parquet (id, tem_texto, texto_limpo,
        texto_tfidf, hifens_juntados, quebras_trocadas, numeros_tirados,
        letras_soltas_tiradas, stopwords_tiradas, palavras_tfidf) e
        dados/processados/analises/tratamento_hifens_amostra.csv (id, decisao,
        antes, depois, f_junta e f_hifen = frequências das duas formas no corpus).

Uso:
    uv run python scripts/dados/22_tratar_texto.py
"""

import re
from collections import Counter

import pandas as pd

from tcc.camara import RAIZ
from tcc.texto import (RE_HIFEN_QUEBRA, decidir_hifen, ler_stopwords, sem_acento, texto_limpo, texto_tfidf,
                       vocabulario_hifen)

PROC = RAIZ / "dados" / "processados"
SAIDA = PROC / "texto_tratado.parquet"
SAIDA_AMOSTRA = PROC / "analises" / "tratamento_hifens_amostra.csv"
STOPWORDS = RAIZ / "dados" / "manuais" / "stopwords_pt.txt"
CONTAGENS = ["hifens_juntados", "hifens_mantidos", "quebras_trocadas", "numeros_tirados", "letras_soltas_tiradas",
             "stopwords_tiradas", "palavras_tfidf"]


def amostra_hifens(corpus: pd.DataFrame, voc, n: int = 30) -> pd.DataFrame:
    """Hífens de fim de linha com a decisão, 30 caracteres de contexto de cada lado, antes e depois.

    Até n juntados e n mantidos, no máximo um por votação (para um documento com
    muitos hífens não dominar a amostra), sorteados com semente 0.
    """
    casos = []
    for vid, texto in zip(corpus["id"], corpus["texto_normativo"]):
        for m in RE_HIFEN_QUEBRA.finditer(texto):
            esq, dir_ = m.group(1), m.group(2)
            junta = decidir_hifen(esq, dir_, voc)
            trecho = texto[max(0, m.start() - 30):m.end() + 30]
            casos.append({"id": vid, "decisao": "junta" if junta else "mantem",
                          "antes": trecho.replace("\n", "⏎"),
                          "depois": (esq + dir_ if junta else f"{esq}-{dir_}"),
                          "f_junta": voc[(esq + dir_).lower()], "f_hifen": voc[f"{esq}-{dir_}".lower()]})
    casos = pd.DataFrame(casos)
    um = casos.groupby(["decisao", "id"]).sample(1, random_state=0)  # um por votação em cada decisão
    partes = [g.sample(min(n, len(g)), random_state=0) for _, g in um.groupby("decisao")]
    return pd.concat(partes).sort_values(["decisao", "id"])


def main() -> None:
    corpus = pd.read_parquet(PROC / "corpus_p1.parquet")[["id", "tem_texto", "texto_normativo"]]
    stop = ler_stopwords(STOPWORDS)
    com = corpus[corpus["tem_texto"]].copy()
    voc = vocabulario_hifen(com["texto_normativo"])

    linhas = []
    for vid, bruto in zip(com["id"], com["texto_normativo"]):
        limpo, c1 = texto_limpo(bruto, voc)
        tfidf, c2 = texto_tfidf(limpo, stop)
        linhas.append({"id": vid, "texto_limpo": limpo, "texto_tfidf": tfidf} | c1 | c2)
    trat = corpus[["id", "tem_texto"]].merge(pd.DataFrame(linhas), on="id", how="left")
    trat[["texto_limpo", "texto_tfidf"]] = trat[["texto_limpo", "texto_tfidf"]].fillna("")
    trat[CONTAGENS] = trat[CONTAGENS].fillna(0).astype(int)
    trat.to_parquet(SAIDA, index=False)

    amostra = amostra_hifens(com, voc)
    SAIDA_AMOSTRA.parent.mkdir(parents=True, exist_ok=True)
    amostra.to_csv(SAIDA_AMOSTRA, index=False)

    t = trat[trat["tem_texto"]]
    n = len(t)
    print(f"Votações da P1: {len(trat)}; com texto normativo: {n}; sem texto (versões vazias): {len(trat) - n}")
    print(f"Stopwords na lista: {len(stop)}")
    print("\n== Quanto cada regra mudou (votações com texto)")
    resumo = pd.DataFrame({
        "votacoes_afetadas": [(t[c] > 0).sum() for c in CONTAGENS],
        "pct_votacoes": [100 * (t[c] > 0).mean() for c in CONTAGENS],
        "total": [t[c].sum() for c in CONTAGENS],
        "mediana_por_votacao": [t[c].median() for c in CONTAGENS]}, index=CONTAGENS)
    print(resumo.round(1).to_string())

    # Vocabulário antes e depois: "antes" = palavras do texto normativo só em minúsculas
    # (o que um TF-IDF sem tratamento veria); "depois" = palavras do texto_tfidf.
    antes = Counter(w for x in com["texto_normativo"] for w in re.findall(r"\w+", x.lower()))
    depois = Counter(w for x in t["texto_tfidf"] for w in x.split())
    print(f"\n== Vocabulário: {len(antes):,} termos distintos antes, {len(depois):,} depois "
          f"({sum(antes.values()):,} e {sum(depois.values()):,} ocorrências)")
    tiradas = Counter(w for x in com["texto_normativo"] for w in re.findall(r"[a-z]+", sem_acento(x.lower()))
                      if len(w) >= 2 and w in stop)
    print("Stopwords mais tiradas:", ", ".join(f"{w} ({c:,})" for w, c in tiradas.most_common(10)))
    print("Palavras mais frequentes depois:", ", ".join(f"{w} ({c:,})" for w, c in depois.most_common(15)))

    exemplo = t.sort_values("hifens_juntados", ascending=False).iloc[0]  # o documento com mais hífens juntados
    bruto = com.loc[com["id"] == exemplo["id"], "texto_normativo"].iloc[0]
    print(f"\n== Exemplo ({exemplo['id']}, {exemplo['hifens_juntados']} hífens juntados): primeiros 300 caracteres")
    print("normativo:", repr(bruto[:300]))
    print("limpo:    ", repr(exemplo["texto_limpo"][:300]))
    print("tfidf:    ", repr(exemplo["texto_tfidf"][:300]))

    print(f"\n== Amostra de hífens de fim de linha para conferir (de {int(t['hifens_juntados'].sum())} juntados "
          f"e {int(t['hifens_mantidos'].sum())} mantidos; no máximo um por votação)")
    print("Votação com mais hífens juntados:", t.loc[t["hifens_juntados"].idxmax(), "id"],
          f"({t['hifens_juntados'].max()})")
    print(amostra.to_string(index=False))
    print(f"\nSalvo em {SAIDA.relative_to(RAIZ)} e {SAIDA_AMOSTRA.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
