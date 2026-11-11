"""Pesos dos modelos de texto da P1: palavras do TF-IDF e contagens da estrutura (complemento do passo 5.5).

Reajusta, para cada ano de teste, os mesmos modelos do 26_texto_p1.py, com o mesmo
treino (2015 até o ano anterior) e os hiperparâmetros já escolhidos pelo critério
AUROC (lidos de p1_texto_validacao.csv). Não escolhe nada de novo e não muda nenhuma
previsão: só guarda os coeficientes que o 26 descarta. Antes de salvar, confere que
o reajuste reproduz as previsões salvas em p1_texto_previsoes.parquet.

Variantes: TF-IDF e estrutura, texto integral, só texto e modelo único.
- TF-IDF: o vocabulário (unigramas e bigramas em 2+ proposições do treino) e o IDF
  saem só do treino, como no 26. Guarda os 60 termos de maior e os 60 de menor
  coeficiente de cada modelo, com quantas votações do treino têm o termo e a taxa
  de nominais entre elas.
- Estrutura: as seis contagens (log1p, padronizadas no treino), todas.
No modelo único o coeficiente salvo é o do bloco de texto vezes o peso w, isto é, o
efeito de uma unidade da variável padronizada/TF-IDF no log-odds; positivo empurra
para nominal.

Com --rotulo merito, faz o mesmo no rótulo mérito (nominal de mérito no mesmo dia),
lendo as saídas _merito do 26 (rodado com --rotulo merito) e salvando com o mesmo
sufixo; a taxa_treino passa a ser a de mérito.

Saída: dados/processados/p1_texto_pesos.csv (ou p1_texto_pesos_merito.csv)
       (variante, ano_teste, C, w, termo, coef, n_treino, taxa_treino)

Uso:
    uv run python scripts/modelos/31_pesos_texto_p1.py
    uv run python scripts/modelos/31_pesos_texto_p1.py --rotulo merito
"""

import importlib.util
import warnings

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from tcc.camara import RAIZ
from tcc.divisao import ANOS_TESTE
from tcc.texto import ESTRUTURA

_spec = importlib.util.spec_from_file_location("m26", RAIZ / "scripts" / "modelos" / "26_texto_p1.py")
m26 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m26)

PROC = RAIZ / "dados" / "processados"
CRITERIO = "auroc"
VARIANTES = ["tfidf|texto|unico|meta", "tfidf|texto|so_texto|-",
             "estrutura|texto|unico|meta", "estrutura|texto|so_texto|-"]
N_TERMOS = 60


def bloco_tfidf(d, tr, pr):
    """O mesmo bloco do m26.tfidf, devolvendo também os nomes dos termos."""
    textos, props = d["texto_tfidf"].to_numpy(), d["proposicao_id"].astype(str).to_numpy()
    cv = CountVectorizer(token_pattern=r"\S+", lowercase=False, ngram_range=(1, 2), binary=True)
    xb = cv.fit_transform(textos[tr])
    grupo = pd.factorize(props[tr])[0]
    agrupa = sp.csr_matrix((np.ones(len(tr)), (grupo, np.arange(len(tr)))))
    n_prop = np.asarray(((agrupa @ xb) > 0).sum(axis=0)).ravel()
    vocab = cv.get_feature_names_out()[n_prop >= 2]
    tv = TfidfVectorizer(token_pattern=r"\S+", lowercase=False, ngram_range=(1, 2), sublinear_tf=True,
                         vocabulary=vocab).fit(textos[tr])
    return tv.transform(textos[tr]), tv.transform(textos[pr]), list(tv.get_feature_names_out())


def bloco_estrutura(d, tr, pr):
    x = np.log1p(d[ESTRUTURA].to_numpy(float))
    sc = StandardScaler().fit(x[tr])
    return sc.transform(x[tr]), sc.transform(x[pr]), list(ESTRUTURA)


def main() -> None:
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    m26.ler_argumentos()   # --rotulo: troca o rótulo no carregar e define o sufixo das saídas do 26
    suf = m26.SUFIXO
    saida = PROC / f"p1_texto_pesos{suf}.csv"
    print(f"Rótulo: {m26.ROTULO}")
    d, e5, ft, mt = m26.carregar()
    B = m26.Base(d, e5, ft, mt)
    val = pd.read_csv(PROC / f"p1_texto_validacao{suf}.csv")
    val = val[val["criterio"] == CRITERIO].set_index(["variante", "ano_teste"])
    prev = pd.read_parquet(PROC / f"p1_texto_previsoes{suf}.parquet")
    prev = prev[prev["criterio"] == CRITERIO].set_index(["variante", "id"])["p"]
    linhas = []
    for v in VARIANTES:
        rep, _, forma, _ = v.split("|")
        for t in ANOS_TESTE:
            c, w = float(val.loc[(v, t), "C"]), float(val.loc[(v, t), "w"])
            tr, pr = B.anos_idx(t)
            ta, tb, nomes = (bloco_tfidf if rep == "tfidf" else bloco_estrutura)(d, tr, pr)
            if forma == "unico":
                if w == 0:
                    print(f"{v}, {t}: w = 0 (só metadados), sem pesos de texto")
                    continue
                ma, mb = m26.bloco_meta(d, tr, pr, [], False, mt)
                xa, xb, desloc, escala = m26.juntar([ma, w * ta]), m26.juntar([mb, w * tb]), ma.shape[1], w
            else:
                xa, xb, desloc, escala = ta, tb, 0, 1.0
            lr = LogisticRegression(C=c, max_iter=5000).fit(xa, B.y[tr])
            ids = d["id"].to_numpy()[pr]
            dif = np.abs(lr.predict_proba(xb)[:, 1] - prev.loc[v].reindex(ids).to_numpy()).max()
            assert dif < 1e-4, f"{v}, {t}: o reajuste não reproduz as previsões salvas (diferença {dif:.2g})"
            coef = lr.coef_[0][desloc:] * escala
            if rep == "tfidf":
                tem = (ta > 0).astype(np.float64)
                n = np.asarray(tem.sum(axis=0)).ravel()
                nom = np.asarray(tem.T @ B.y[tr]).ravel()
                ordem = np.argsort(coef)
                escolhidos = np.r_[ordem[-N_TERMOS:], ordem[:N_TERMOS]]
            else:
                x = np.log1p(d[ESTRUTURA].to_numpy(float))[tr]
                n = (x > 0).sum(axis=0).astype(float)
                nom = ((x > 0) * B.y[tr][:, None]).sum(axis=0)
                escolhidos = np.arange(len(nomes))
            for i in escolhidos:
                linhas.append({"variante": v, "ano_teste": t, "C": c, "w": w, "termo": nomes[i], "coef": coef[i],
                               "n_treino": int(n[i]), "taxa_treino": nom[i] / n[i] if n[i] else np.nan})
            print(f"{v}, teste {t}: C = {c:.4g}, w = {w:g}, {len(nomes)} variáveis; previsões conferem (dif {dif:.1e})")
    t = pd.DataFrame(linhas)
    t.to_csv(saida, index=False)

    pd.set_option("display.width", 200)
    pd.set_option("display.float_format", "{:.3f}".format)
    ult = t[(t["variante"] == "tfidf|texto|unico|meta") & (t["ano_teste"] == max(ANOS_TESTE))].sort_values("coef")
    print("\n== TF-IDF modelo único, teste 2025: termos que mais puxam para nominal")
    print(ult.tail(20)[::-1][["termo", "coef", "n_treino", "taxa_treino"]].to_string(index=False))
    print("\n== ... e para simbólica")
    print(ult.head(20)[["termo", "coef", "n_treino", "taxa_treino"]].to_string(index=False))
    print(f"\nSalvo em {saida.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
