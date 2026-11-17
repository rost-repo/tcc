"""Coeficientes do modelo de referência + tema da P1, nos dois rótulos, e do modelo de referência
no rótulo mérito (complemento do passo 5.5).

Reajusta, para cada ano de teste, a mesma logística do degrau "+ tema" do
26_texto_p1.py (baseline|-|-|meta_tema): metadados em one-hot mais um indicador
por tema oficial da Câmara, com o mesmo treino (2015 até o ano anterior ao
teste) e o C já escolhido pelo critério AUROC (lido de p1_texto_validacao.csv e
p1_texto_validacao_merito.csv). Não escolhe nada de novo e não muda nenhuma
previsão: só guarda os coeficientes. Antes de salvar, confere que o reajuste
reproduz as previsões de teste salvas pelo 26.

Coeficiente positivo empurra para nominal. Nos metadados, é relativo às outras
categorias da mesma variável; no tema, é o efeito de ter o tema (uma proposição
pode ter vários). Com C pequeno a regularização encolhe tudo; compare dentro do
mesmo ano. Temas aparecem juntos com frequência e dividem o efeito entre si.

No rótulo mérito, guarda também os coeficientes do modelo de referência sem tema
(baseline|-|-|meta do 26 --rotulo merito), como modelo meta_merito. No rótulo
texto principal eles já saem do 22_coeficientes_baseline_p1.py (meta_sem_taxa).

Saída: dados/processados/p1_tema_coeficientes.csv
       (rotulo, ano_teste, modelo, C, variavel, categoria, coef, n_treino,
        nominais_treino, taxa_treino); modelo = meta_tema, meta_tema_merito ou meta_merito,
       no formato do p1_baseline_coeficientes.csv, para o painel (script 30).

Uso:
    uv run python scripts/modelos/37_coeficientes_tema_p1.py
"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder

_spec = importlib.util.spec_from_file_location("b26", Path(__file__).resolve().parent / "26_texto_p1.py")
b26 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(b26)

SAIDA = b26.PROC / "p1_tema_coeficientes.csv"
# rótulo: (sufixo dos arquivos, [(variante do 26, com tema?, nome do modelo na saída)])
ROTULOS = {"principal": ("", [("baseline|-|-|meta_tema", True, "meta_tema")]),
           "merito": ("_merito", [("baseline|-|-|meta_tema", True, "meta_tema_merito"),
                                  ("baseline|-|-|meta", False, "meta_merito")])}


def nomes_temas(d: pd.DataFrame) -> list[str]:
    """Os nomes das colunas que b26.temas(d) devolve, na mesma ordem (mesma leitura e crosstab)."""
    arqs = sorted((b26.RAIZ / "dados" / "brutos" / "proposicoes").glob("proposicoesTemas-*.csv"))
    t = pd.concat([pd.read_csv(f, sep=";", dtype=str, usecols=["uriProposicao", "tema"], encoding="utf-8-sig")
                   for f in arqs])
    t["proposicao_id"] = t["uriProposicao"].str.rsplit("/", n=1).str[-1]
    t = t.dropna(subset=["tema"]).drop_duplicates(["proposicao_id", "tema"]).reset_index(drop=True)
    return list(pd.crosstab(t["proposicao_id"], t["tema"]).columns)


def main() -> None:
    linhas = []
    for rotulo, (sufixo, modelos) in ROTULOS.items():
        b26.configurar(rotulo)
        d, _, _, mt = b26.carregar()
        temas = nomes_temas(d)
        assert len(temas) == mt.shape[1], "colunas de tema não batem"
        val_tudo = pd.read_csv(b26.PROC / f"p1_texto_validacao{sufixo}.csv")
        prev_tudo = pd.read_parquet(b26.PROC / f"p1_texto_previsoes{sufixo}.parquet")
        for variante, com_tema, modelo in modelos:
            val = val_tudo[(val_tudo["variante"] == variante) & (val_tudo["criterio"] == "auroc")].set_index("ano_teste")["C"]
            prev = prev_tudo[(prev_tudo["variante"] == variante) & (prev_tudo["criterio"] == "auroc")].set_index("id")["p"]
            maior_dif = 0.0
            for ano in b26.ANOS_TESTE:
                tr = d["ano_grupo"].between(b26.INICIO, ano - 1).to_numpy()
                te = (d["ano_grupo"] == ano).to_numpy()
                c = float(val.loc[ano])
                cats = b26.b21.CATEGORICAS
                enc = OneHotEncoder(handle_unknown="ignore").fit(d.loc[tr, cats])
                xa, xb = b26.bloco_meta(d, tr, te, [], com_tema, mt)
                y = d.loc[tr, "nominal"].to_numpy()
                lr = LogisticRegression(C=c, max_iter=5000).fit(xa, y)
                p = lr.predict_proba(xb)[:, 1]
                maior_dif = max(maior_dif, float(np.abs(p - d.loc[te, "id"].map(prev).to_numpy()).max()))
                nomes = [(var, v) for var, valores in zip(cats, enc.categories_) for v in valores]
                n_meta = len(nomes)
                if com_tema:
                    nomes += [("tema", t) for t in temas]
                assert len(nomes) == lr.coef_.shape[1], "colunas não batem com os coeficientes"
                ajuste = d[tr]
                for j, ((var, v), coef) in enumerate(zip(nomes, lr.coef_[0])):
                    if var == "tema":
                        sel = mt[tr][:, j - n_meta] > 0
                    else:
                        sel = (ajuste[var].isna() if pd.isna(v) else (ajuste[var] == v)).to_numpy()
                    linhas.append({"rotulo": rotulo, "ano_teste": ano, "modelo": modelo, "C": c, "variavel": var,
                                   "categoria": "(sem valor)" if pd.isna(v) else str(v), "coef": coef,
                                   "n_treino": int(sel.sum()), "nominais_treino": int(y[sel].sum()),
                                   "taxa_treino": float(y[sel].mean()) if sel.any() else np.nan})
            print(f"{rotulo}, {modelo}: maior diferença para as previsões salvas do 26 = {maior_dif:.2e}")
            assert maior_dif < 1e-6, "o reajuste não reproduz as previsões do 26"
    t = pd.DataFrame(linhas)
    t.to_csv(SAIDA, index=False)

    pd.set_option("display.width", 200)
    pd.set_option("display.float_format", "{:.3f}".format)
    for modelo in t["modelo"].unique():
        u = t[(t["modelo"] == modelo) & (t["ano_teste"] == 2025) & (t["variavel"] == "tema")]
        if u.empty:
            continue
        print(f"\n== {modelo}, modelo de 2025 (treino 2015–2024): temas pelo coeficiente")
        print(u.sort_values("coef", ascending=False)[["categoria", "coef", "n_treino", "taxa_treino"]].to_string(index=False))
    print(f"\nSalvo em {SAIDA.relative_to(b26.RAIZ)}")


if __name__ == "__main__":
    main()
