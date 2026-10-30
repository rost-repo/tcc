"""Passo 4.3: baselines sem texto da P1 (D34).

Escada de quatro degraus, todos sem ler o texto:
1. constante: a fração de nominais do treino;
2. taxa_recente: a fração de nominais da P1 nos 12 meses antes da votação,
   sem as votações da própria proposição (só o clima de disputa da época);
3. meta_sem_taxa: regressão logística com tipo da proposição (PL ou MPV),
   tipo de autor e campo do autor (passo 4.1, D32) e objeto votado (passo 2.1);
4. meta_com_taxa: o degrau 3 mais a taxa recente.
Urgência e tema ficam fora (D24, D25); o governo também, porque o ano de
teste muitas vezes é de um governo que o treino não viu (no lugar dele, a
taxa recente).

Divisão por janela crescente (D33, src/tcc/divisao.py): para cada ano de
teste, a regularização (C) e o limiar de classificação são escolhidos na
validação (menor Brier; maior F1 da classe nominal); depois o modelo é
reajustado com treino + validação e prevê o ano de teste. O degrau 2 não
tem ajuste, só o limiar.

Métricas (src/tcc/metricas.py): Brier (principal) e ganho como redução do
Brier sobre o degrau constante, AUROC, F1 da classe nominal e as demais, no
teste somado (2019–2025), por ano e por governo.

Entradas: dados/processados/p1_votacoes.parquet (1.9), p1_objeto.parquet
          (2.1), p1_autoria.parquet (4.1), p1_divisao.parquet (4.2).
Saídas: dados/processados/p1_baseline_previsoes.parquet (id, ano_teste,
        modelo, p, limiar) e dados/processados/p1_baseline_metricas.csv.

Uso:
    uv run python scripts/modelos/21_baseline_p1.py
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from tcc.camara import RAIZ
from tcc.divisao import dobras
from tcc.metricas import ganho, melhor_limiar, metricas

PROC = RAIZ / "dados" / "processados"
SAIDA_PREV = PROC / "p1_baseline_previsoes.parquet"
SAIDA_MET = PROC / "p1_baseline_metricas.csv"
CATEGORICAS = ["sigla", "tipo_autor", "campo_autor", "objeto_votado"]
GRADE_C = [0.01, 0.1, 1.0, 10.0, 100.0]
JANELA = pd.Timedelta(days=365)
MODELOS = ["constante", "taxa_recente", "meta_sem_taxa", "meta_com_taxa"]
GOVERNOS = {"Bolsonaro": range(2019, 2023), "Lula III": range(2023, 2026)}


def carregar() -> pd.DataFrame:
    p1 = pd.read_parquet(PROC / "p1_votacoes.parquet")[["id", "data", "proposicao_id", "sigla", "nominal"]]
    p1 = (p1.merge(pd.read_parquet(PROC / "p1_objeto.parquet"), on="id")
            .merge(pd.read_parquet(PROC / "p1_autoria.parquet")[["id", "tipo_autor", "campo_autor"]], on="id")
            .merge(pd.read_parquet(PROC / "p1_divisao.parquet")[["id", "ano_grupo"]], on="id"))
    p1["data"] = pd.to_datetime(p1["data"])
    p1["proposicao_id"] = p1["proposicao_id"].astype(str)
    p1["nominal"] = p1["nominal"].astype(int)
    p1["taxa_recente"] = taxa_recente(p1)
    return p1


def taxa_recente(p1: pd.DataFrame) -> pd.Series:
    """Fração de nominais nas votações da P1 de [data - 12 meses, data), sem a própria proposição."""
    d, prop, y = p1["data"].to_numpy(), p1["proposicao_id"].to_numpy(), p1["nominal"].to_numpy()
    taxa = np.full(len(p1), np.nan)
    for i in range(len(p1)):
        m = (d < d[i]) & (d >= d[i] - JANELA) & (prop != prop[i])
        if m.any():
            taxa[i] = y[m].mean()
    return pd.Series(taxa, index=p1.index)


def logistica(c: float, com_taxa: bool):
    colunas = [("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAS)]
    if com_taxa:
        colunas.append(("taxa", "passthrough", ["taxa_recente"]))
    return make_pipeline(ColumnTransformer(colunas), LogisticRegression(C=c, max_iter=5000))


def prever(nome: str, treino: pd.DataFrame, alvo: pd.DataFrame, c: float | None = None) -> np.ndarray:
    if nome == "constante":
        return np.full(len(alvo), treino["nominal"].mean())
    if nome == "taxa_recente":
        return alvo["taxa_recente"].to_numpy()
    m = logistica(c, nome == "meta_com_taxa").fit(treino, treino["nominal"])
    return m.predict_proba(alvo)[:, 1]


def main() -> None:
    p1 = carregar()
    sem_taxa = p1["taxa_recente"].isna() & (p1["ano_grupo"] >= 2015)
    assert not sem_taxa.any(), "votação do período principal sem taxa recente"

    linhas = []
    for ano, tr, va, te in dobras(p1["ano_grupo"]):
        treino, valid, teste = p1[tr], p1[va], p1[te]
        ajuste = p1[tr | va]
        for nome in MODELOS:
            c = None
            if nome.startswith("meta"):
                c = min(GRADE_C, key=lambda c: np.mean((prever(nome, treino, valid, c) - valid["nominal"]) ** 2))
            limiar = melhor_limiar(valid["nominal"], prever(nome, treino, valid, c))
            linhas.append(pd.DataFrame({"id": teste["id"].values, "ano_teste": ano, "modelo": nome,
                                        "p": prever(nome, ajuste, teste, c), "limiar": limiar, "C": c}))
    prev = pd.concat(linhas, ignore_index=True).merge(p1[["id", "nominal"]], on="id")
    prev.to_parquet(SAIDA_PREV, index=False)

    def somado(recorte: pd.DataFrame) -> pd.DataFrame:
        t = pd.DataFrame({m: metricas(g["nominal"], g["p"], g["limiar"]) for m, g in recorte.groupby("modelo")})
        t = t.T.reindex(MODELOS)
        t["ganho_sobre_constante"] = [ganho(b, t.loc["constante", "brier"]) for b in t["brier"]]
        return t

    pd.set_option("display.width", 250)
    pd.set_option("display.float_format", "{:.3f}".format)
    resumo = []
    print("== teste somado 2019–2025")
    t = somado(prev)
    print(t.to_string())
    resumo.append(t.assign(recorte="2019-2025"))
    for gov, anos in GOVERNOS.items():
        t = somado(prev[prev["ano_teste"].isin(anos)])
        print(f"\n== {gov}")
        print(t.to_string())
        resumo.append(t.assign(recorte=gov))
    print("\n== por ano de teste: Brier | AUROC | ganho sobre constante")
    for ano in sorted(prev["ano_teste"].unique()):
        t = somado(prev[prev["ano_teste"] == ano])
        resumo.append(t.assign(recorte=str(ano)))
    por_ano = pd.concat([r for r in resumo if r["recorte"].iloc[0].isdigit()])
    print(por_ano.reset_index().pivot(index="recorte", columns="index", values="brier")[MODELOS].to_string())
    print(por_ano.reset_index().pivot(index="recorte", columns="index", values="auroc")[MODELOS].to_string())
    print(por_ano.reset_index().pivot(index="recorte", columns="index", values="ganho_sobre_constante")[MODELOS].to_string())
    print("\n== C escolhido por ano")
    print(prev.drop_duplicates(["ano_teste", "modelo"]).pivot(index="ano_teste", columns="modelo", values="C")
          [["meta_sem_taxa", "meta_com_taxa"]].to_string())
    pd.concat(resumo).rename_axis("modelo").reset_index().to_csv(SAIDA_MET, index=False)
    print(f"\nSalvo em {SAIDA_PREV.relative_to(RAIZ)} e {SAIDA_MET.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
