"""Coeficientes do baseline de metadados da P1 (complemento do passo 4.3, D34).

Reajusta, para cada ano de teste, a mesma logística do 21_baseline_p1.py, com o
mesmo treino (todos os anos antes do teste, desde 2015) e o C já escolhido pelo
critério AUROC (lido de p1_baseline_previsoes_auroc.parquet). Não escolhe nada
de novo e não muda nenhuma previsão: só guarda os coeficientes que o 21 descarta.

Cada variável categórica entra em one-hot, então o coeficiente de uma categoria
é o quanto ela empurra o log-odds de nominal em relação às outras categorias da
mesma variável. exp(coef) = razão de chances. Com C pequeno a regularização
encolhe tudo para perto de zero; compare categorias dentro do mesmo ano.

Saída: dados/processados/p1_baseline_coeficientes.csv
       (ano_teste, modelo, C, variavel, categoria, coef, razao_chances,
        n_treino, nominais_treino, taxa_treino)

Uso:
    uv run python scripts/modelos/22_coeficientes_baseline_p1.py
"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from tcc.divisao import dobras

_spec = importlib.util.spec_from_file_location("b21", Path(__file__).resolve().parent / "21_baseline_p1.py")
b21 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(b21)

SAIDA = b21.PROC / "p1_baseline_coeficientes.csv"


def mascara(col: pd.Series, valor) -> pd.Series:
    return col.isna() if pd.isna(valor) else (col == valor)


def main() -> None:
    p1 = b21.carregar()
    prev = pd.read_parquet(b21.PROC / "p1_baseline_previsoes_auroc.parquet")
    cs = prev.drop_duplicates(["ano_teste", "modelo"]).set_index(["ano_teste", "modelo"])["C"]
    linhas = []
    for ano, aj, _ in dobras(p1["ano_grupo"]):
        ajuste = p1[aj]
        for nome, (cats, nums) in b21.REGRESSOES.items():
            c = float(cs.loc[(ano, nome)])
            m = b21.logistica(c, cats, nums).fit(ajuste, ajuste["nominal"])
            enc, lr = m[0].named_transformers_["cat"], m[-1]
            nomes = [(var, v) for var, valores in zip(cats, enc.categories_) for v in valores]
            assert len(nomes) == lr.coef_.shape[1], "colunas do one-hot não batem com os coeficientes"
            for (var, v), coef in zip(nomes, lr.coef_[0]):
                sel = mascara(ajuste[var], v)
                linhas.append({"ano_teste": ano, "modelo": nome, "C": c, "variavel": var,
                               "categoria": "(sem valor)" if pd.isna(v) else str(v), "coef": coef,
                               "razao_chances": np.exp(coef), "n_treino": int(sel.sum()),
                               "nominais_treino": int(ajuste.loc[sel, "nominal"].sum()),
                               "taxa_treino": float(ajuste.loc[sel, "nominal"].mean()) if sel.any() else np.nan})
            linhas.append({"ano_teste": ano, "modelo": nome, "C": c, "variavel": "(intercepto)",
                           "categoria": "", "coef": lr.intercept_[0], "razao_chances": np.exp(lr.intercept_[0]),
                           "n_treino": len(ajuste), "nominais_treino": int(ajuste["nominal"].sum()),
                           "taxa_treino": float(ajuste["nominal"].mean())})
    t = pd.DataFrame(linhas)
    t.to_csv(SAIDA, index=False)

    pd.set_option("display.width", 200)
    pd.set_option("display.float_format", "{:.3f}".format)
    meta = t[(t["modelo"] == "meta_sem_taxa") & (t["variavel"] != "(intercepto)")]
    print("\n== C por ano de teste (meta_sem_taxa)")
    print(meta.drop_duplicates("ano_teste").set_index("ano_teste")["C"].map(lambda c: f"{c:.4g}").to_string())
    print("\n== Coeficiente por ano de teste (meta_sem_taxa)")
    print(meta.pivot_table(index=["variavel", "categoria"], columns="ano_teste", values="coef").to_string())
    print("\n== Modelo de 2025 (treino 2015-2024), ordenado pelo coeficiente")
    print(meta[meta["ano_teste"] == 2025].sort_values("coef", ascending=False)
          [["variavel", "categoria", "coef", "razao_chances", "n_treino", "taxa_treino"]].to_string(index=False))
    print(f"\nSalvo em {SAIDA.relative_to(b21.RAIZ)}")


if __name__ == "__main__":
    main()
