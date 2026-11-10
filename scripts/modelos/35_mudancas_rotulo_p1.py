"""Etapa 6 (validade): as votações que o rótulo alternativo passa a contar como
disputadas já eram previstas como disputa pelos modelos do rótulo principal?

O rótulo alternativo da D26 (nominal de mérito no mesmo dia) contém o
principal e acrescenta textos aprovados no simbólico com destaque ou emenda
votados no nominal ("mudaram"). Se os modelos treinados no rótulo principal já
punham essas votações perto do topo, parte do ganho do alternativo vem de
trocar o rótulo de votações que o modelo antigo já via como disputa, e não de
o modelo aprender mais com o treino novo. Este script mede isso só com as
previsões de teste já salvas (não treina nada):

1. AUROC das que mudaram: entre as votações simbólicas no rótulo principal,
   AUROC média por ano das previsões dos modelos do rótulo principal, com
   "mudou" = 1 e "continuou simbólica" = 0. 0,5 = o modelo não via nada de
   diferente nelas. Diferença de cada modelo de texto para os metadados, com
   IC do bootstrap pareado por proposição.
2. Posição no ano: percentil médio da previsão (entre todas as votações de
   teste do mesmo ano) nos três grupos: disputadas no principal, mudaram e
   continuaram simbólicas.
3. Treino × teste cruzados: AUROC média por ano e ganho sobre os metadados de
   cada modelo, treinado em cada rótulo e testado em cada rótulo. Se os
   modelos do principal já vão bem no alternativo, o ganho vem da troca de
   rótulo; se só os retreinados vão bem, vem do treino.

Modelos: metadados e estrutura, TF-IDF e e5 em modelo único (C pela AUROC),
os que existem nos dois rótulos.

Entradas: dados/processados/p1_texto_previsoes.parquet (rótulo principal) e,
do alternativo, p1_texto_previsoes_merito.parquet (26 --rotulo merito) ou,
se ele ainda não existir, p1_merito_previsoes.parquet (34).
Saída: dados/processados/p1_mudancas_rotulo.csv (as três tabelas, coluna
"tabela").

Uso:
    uv run python scripts/modelos/35_mudancas_rotulo_p1.py
"""

import numpy as np
import pandas as pd

from tcc.bootstrap import auroc_media_ano, intervalo, reamostrar
from tcc.camara import RAIZ

PROC = RAIZ / "dados" / "processados"
META = "baseline|-|-|meta"
MODELOS = [META, "estrutura|texto|unico|meta", "tfidf|texto|unico|meta", "e5|texto|unico|meta"]
NOME = {META: "metadados", "estrutura|texto|unico|meta": "estrutura", "tfidf|texto|unico|meta": "TF-IDF",
        "e5|texto|unico|meta": "e5"}


def ler(arq) -> pd.DataFrame:
    d = pd.read_parquet(arq)
    if "criterio" in d:
        d = d[d["criterio"] == "auroc"]
    return d[d["variante"].isin(MODELOS)]


def carregar() -> pd.DataFrame:
    """Uma linha por votação de teste: os dois rótulos e as previsões treinadas em cada um."""
    princ = ler(PROC / "p1_texto_previsoes.parquet")
    arq_alt = PROC / "p1_texto_previsoes_merito.parquet"
    if not arq_alt.exists():
        arq_alt = PROC / "p1_merito_previsoes.parquet"
    print(f"Rótulo alternativo: {arq_alt.name}")
    alt = ler(arq_alt)
    t = (princ.drop_duplicates("id").set_index("id")[["ano_teste", "proposicao_id", "nominal"]]
         .rename(columns={"nominal": "y_principal"}))
    t["y_alternativo"] = alt.drop_duplicates("id").set_index("id")["nominal"]
    for nome, d in [("principal", princ), ("alternativo", alt)]:
        p = d.pivot(index="id", columns="variante", values="p")
        for v in MODELOS:
            t[f"{nome}#{v}"] = p[v]
    assert t.notna().all().all(), "previsões faltando para alguma votação de teste"
    t = t.sort_index()
    assert (t["y_alternativo"] >= t["y_principal"]).all()
    t["grupo"] = np.select([t["y_principal"] == 1, t["y_alternativo"] == 1], ["disputada no principal", "mudou"],
                           "continuou simbólica")
    return t


def com_ic(t: pd.DataFrame, y: np.ndarray, cols: dict, ref: str) -> list[dict]:
    """AUROC média por ano de cada previsão e diferença para `ref`, com IC 95% do bootstrap pareado por proposição."""
    ano, grupo = t["ano_teste"].to_numpy(), t["proposicao_id"].astype(str).to_numpy()
    prev = {k: t[c].to_numpy(float) for k, c in cols.items()}
    reps = reamostrar(y, prev, ano, grupo)
    linhas = []
    for k in cols:
        lin = {"previsao": k, "auroc_media_ano": auroc_media_ano(y, prev[k], ano)}
        if k != ref:
            dif = reps[(k, "auroc_media_ano")] - reps[(ref, "auroc_media_ano")]
            lin |= {"dif_metadados": lin["auroc_media_ano"] - auroc_media_ano(y, prev[ref], ano),
                    "ic_inf": intervalo(dif)[0], "ic_sup": intervalo(dif)[1], "frac_positiva": float(np.mean(dif > 0))}
        linhas.append(lin)
    return linhas


def main() -> None:
    t = carregar()
    print(t.groupby("ano_teste")["grupo"].value_counts().unstack(fill_value=0).to_string(), "\n")
    saida = []

    # 1. entre as simbólicas do principal: as que mudaram já estavam acima?
    s = t[t["y_principal"] == 0]
    y = (s["y_alternativo"] == 1).to_numpy(int)
    cols = {NOME[v]: f"principal#{v}" for v in MODELOS}
    t1 = pd.DataFrame(com_ic(s, y, cols, "metadados")).assign(tabela="1_auroc_das_que_mudaram")
    saida.append(t1)

    # 2. posição média no ano (percentil entre todas as votações de teste do ano)
    linhas = []
    for v in MODELOS:
        pct = t.groupby("ano_teste")[f"principal#{v}"].rank(pct=True)
        for g, x in pct.groupby(t["grupo"]):
            linhas.append({"previsao": NOME[v], "grupo": g, "n": len(x), "percentil_medio": x.mean()})
    t2 = pd.DataFrame(linhas).assign(tabela="2_posicao_no_ano")
    saida.append(t2)

    # 3. treino × teste cruzados
    linhas = []
    for teste in ["principal", "alternativo"]:
        y = t[f"y_{teste}"].to_numpy(int)
        for treino in ["principal", "alternativo"]:
            cols = {NOME[v]: f"{treino}#{v}" for v in MODELOS}
            for lin in com_ic(t, y, cols, "metadados"):
                linhas.append({"treino": treino, "teste": teste, **lin})
    t3 = pd.DataFrame(linhas).assign(tabela="3_treino_x_teste")
    saida.append(t3)

    pd.concat(saida, ignore_index=True).to_csv(PROC / "p1_mudancas_rotulo.csv", index=False)
    pd.set_option("display.width", 200)
    pd.set_option("display.float_format", "{:.3f}".format)
    print("== 1. Entre as simbólicas do principal: AUROC de 'mudou' × 'continuou simbólica' (modelos do principal)")
    print(t1.drop(columns="tabela").to_string(index=False))
    print("\n== 2. Percentil médio da previsão no ano (modelos do principal)")
    print(t2.pivot(index="previsao", columns="grupo", values="percentil_medio")
          [["disputada no principal", "mudou", "continuou simbólica"]].to_string())
    print("\n== 3. Treino × teste: AUROC média por ano e ganho sobre os metadados do mesmo treino")
    print(t3.drop(columns="tabela").to_string(index=False))
    print("\nSalvo em dados/processados/p1_mudancas_rotulo.csv")


if __name__ == "__main__":
    main()
