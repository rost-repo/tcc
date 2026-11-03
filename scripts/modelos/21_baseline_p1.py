"""Passo 4.3: baselines sem texto da P1 (D34).

Escada de baselines, todos sem ler o texto:
1. constante: a fração de nominais do treino;
2. taxa_recente: a fração de nominais da P1 nos 12 meses antes da votação,
   sem as votações da própria proposição (só o clima de disputa da época);
3. meta_sem_taxa: regressão logística com tipo da proposição (PL ou MPV),
   tipo de autor e campo do autor (passo 4.1, D32) e objeto votado (passo 2.1);
4. meta_relator: o degrau 3 mais o campo do relator do texto votado (passo
   4.1c, D35).
Testados em 02/11 e retirados por não acrescentarem nada (D34): a taxa
recente como variável da regressão e a fração da Câmara na base do governo.
Urgência e tema ficam fora (D24, D25); o governo também, porque o ano de
teste muitas vezes é de um governo que o treino não viu (no lugar dele, a
taxa recente).

Divisão por janela crescente (D33, src/tcc/divisao.py): cada ano de teste
de 2019 a 2025 é previsto por um modelo ajustado em todos os anos
anteriores (desde 2015). A regularização (C) e o limiar de classificação
são escolhidos por validação interna, também em janela crescente, dentro
desses anos: cada ano v é previsto por um modelo ajustado nos anos antes
de v, e as previsões de todos os v juntas escolhem o C e o limiar (maior F1
da classe nominal). O C é escolhido por dois critérios, rodados em separado
e salvos em arquivos separados (03/11): menor Brier das previsões juntas
(`brier`) e maior AUROC média por ano validado (`auroc`; empate na AUROC,
arredondada a 6 casas, desempatado pelo menor Brier). A escolha de qual
critério vai para o trabalho fica para depois. C vem da grade padrão do
LogisticRegressionCV (10 valores de 1e-4 a 1e4), com aviso quando o
escolhido cai na ponta da grade. O degrau 2 não tem ajuste, só o limiar.

Métricas (src/tcc/metricas.py): Brier (principal) e ganho como redução do
Brier sobre o degrau constante, AUROC média por ano (a AUROC somada compara
votações de anos diferentes e mede o nível do ano, não a ordenação; fica só
como referência), F1 da classe nominal e as demais, no teste somado
(2019–2025), por governo e por ano.

Entradas: dados/processados/p1_votacoes.parquet (1.9), p1_objeto.parquet
          (2.1), p1_autoria.parquet (4.1), p1_relator.parquet (4.1c),
          p1_divisao.parquet (4.2).
Saídas, uma de cada por critério (<criterio> = brier ou auroc):
        dados/processados/p1_baseline_previsoes_<criterio>.parquet (id,
        ano_teste, modelo, p, limiar, C, criterio) e
        dados/processados/p1_baseline_metricas_<criterio>.csv.

Uso:
    uv run python scripts/modelos/21_baseline_p1.py            # os dois critérios
    uv run python scripts/modelos/21_baseline_p1.py auroc      # só um
"""

import sys

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from tcc.camara import RAIZ
from tcc.divisao import dobras, validacao_interna
from tcc.metricas import ganho, melhor_limiar, metricas

PROC = RAIZ / "dados" / "processados"
CRITERIOS = ["brier", "auroc"]
CATEGORICAS = ["sigla", "tipo_autor", "campo_autor", "objeto_votado"]
# Grade padrão do LogisticRegressionCV do scikit-learn: 10 valores de 1e-4 a 1e4 em escala log.
GRADE_C = list(np.logspace(-4, 4, 10))
JANELA = pd.Timedelta(days=365)
# Variáveis de cada regressão: (categóricas, numéricas). constante e taxa_recente não têm ajuste.
REGRESSOES = {
    "meta_sem_taxa": (CATEGORICAS, []),
    "meta_relator": (CATEGORICAS + ["campo_relator"], []),
}
MODELOS = ["constante", "taxa_recente"] + list(REGRESSOES)
GOVERNOS = {"Bolsonaro": range(2019, 2023), "Lula III": range(2023, 2026)}


def carregar() -> pd.DataFrame:
    p1 = pd.read_parquet(PROC / "p1_votacoes.parquet")[["id", "data", "proposicao_id", "sigla", "nominal"]]
    p1 = (p1.merge(pd.read_parquet(PROC / "p1_objeto.parquet"), on="id")
            .merge(pd.read_parquet(PROC / "p1_autoria.parquet")[["id", "tipo_autor", "campo_autor"]], on="id")
            .merge(pd.read_parquet(PROC / "p1_divisao.parquet")[["id", "ano_grupo"]], on="id")
            .merge(pd.read_parquet(PROC / "p1_relator.parquet")[["id", "campo_relator"]], on="id"))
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


def logistica(c: float, categoricas: list[str], numericas: list[str]):
    colunas = [("cat", OneHotEncoder(handle_unknown="ignore"), categoricas)]
    if numericas:
        colunas.append(("num", "passthrough", numericas))
    return make_pipeline(ColumnTransformer(colunas), LogisticRegression(C=c, max_iter=5000))


def prever(nome: str, treino: pd.DataFrame, alvo: pd.DataFrame, c: float | None = None) -> np.ndarray:
    if nome == "constante":
        return np.full(len(alvo), treino["nominal"].mean())
    if nome == "taxa_recente":
        return alvo["taxa_recente"].to_numpy()
    m = logistica(c, *REGRESSOES[nome]).fit(treino, treino["nominal"])
    return m.predict_proba(alvo)[:, 1]


def prever_interno(nome: str, p1: pd.DataFrame, vals, c: float | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Previsões da validação interna: cada ano validado previsto por um modelo dos anos antes dele.

    Devolve (p, y, ano_validado), com as previsões de todos os anos validados juntas.
    """
    ps, ys, anos = [], [], []
    for v, tr, va in vals:
        ps.append(prever(nome, p1[tr], p1[va], c))
        ys.append(p1.loc[va, "nominal"].to_numpy())
        anos.append(np.full(int(va.sum()), v))
    return np.concatenate(ps), np.concatenate(ys), np.concatenate(anos)


def escolher_c(nome: str, p1: pd.DataFrame, vals, criterio: str) -> float:
    """C da grade pelo critério da validação interna: menor Brier ou maior AUROC média por ano validado."""
    def pontos(c):
        p, y, anos = prever_interno(nome, p1, vals, c)
        brier = np.mean((p - y) ** 2)
        if criterio == "brier":
            return (brier,)
        aurocs = [roc_auc_score(y[anos == v], p[anos == v]) for v in np.unique(anos)
                  if len(set(y[anos == v])) == 2]
        return (-round(float(np.mean(aurocs)), 6), brier)
    return min(GRADE_C, key=pontos)


def auroc_media_ano(recorte: pd.DataFrame) -> float:
    """Média, entre os anos de teste do recorte, da AUROC dentro de cada ano."""
    return float(np.mean([roc_auc_score(g["nominal"], g["p"]) for _, g in recorte.groupby("ano_teste")]))


def main() -> None:
    criterios = sys.argv[1:] or CRITERIOS
    assert set(criterios) <= set(CRITERIOS), f"critério deve ser um de {CRITERIOS}"
    p1 = carregar()
    sem_taxa = p1["taxa_recente"].isna() & (p1["ano_grupo"] >= 2015)
    assert not sem_taxa.any(), "votação do período principal sem taxa recente"
    for criterio in criterios:
        print(f"\n######## critério do C na validação interna: {criterio}")
        rodar(p1, criterio)


def rodar(p1: pd.DataFrame, criterio: str) -> None:
    saida_prev = PROC / f"p1_baseline_previsoes_{criterio}.parquet"
    saida_met = PROC / f"p1_baseline_metricas_{criterio}.csv"
    linhas = []
    for ano, aj, te in dobras(p1["ano_grupo"]):
        ajuste, teste = p1[aj], p1[te]
        vals = validacao_interna(p1["ano_grupo"], ano)
        for nome in MODELOS:
            c = None
            if nome in REGRESSOES:
                c = escolher_c(nome, p1, vals, criterio)
                if c in (GRADE_C[0], GRADE_C[-1]):
                    print(f"AVISO: {nome}, teste {ano}: C = {c:g} na ponta da grade; o ótimo pode estar fora dela")
            p_val, y_val, _ = prever_interno(nome, p1, vals, c)
            limiar = melhor_limiar(y_val, p_val)
            linhas.append(pd.DataFrame({"id": teste["id"].values, "ano_teste": ano, "modelo": nome,
                                        "p": prever(nome, ajuste, teste, c), "limiar": limiar, "C": c,
                                        "criterio": criterio}))
    prev = pd.concat(linhas, ignore_index=True).merge(p1[["id", "nominal"]], on="id")
    prev.to_parquet(saida_prev, index=False)

    def somado(recorte: pd.DataFrame) -> pd.DataFrame:
        t = pd.DataFrame({m: metricas(g["nominal"], g["p"], g["limiar"]) | {"auroc_media_ano": auroc_media_ano(g)}
                          for m, g in recorte.groupby("modelo")})
        t = t.T.reindex(MODELOS)
        t["ganho_sobre_constante"] = [ganho(b, t.loc["constante", "brier"]) for b in t["brier"]]
        return t.rename(columns={"auroc": "auroc_somada"})

    pd.set_option("display.width", 250)
    pd.set_option("display.float_format", "{:.3f}".format)
    principais = ["n", "positivos", "brier", "ganho_sobre_constante", "auroc_media_ano", "auroc_somada", "log_loss",
                  "f1", "precisao", "revocacao", "acuracia", "acuracia_balanceada", "f1_macro"]
    resumo = []
    for rotulo, anos in [("2019-2025", range(2019, 2026))] + list(GOVERNOS.items()):
        t = somado(prev[prev["ano_teste"].isin(anos)])
        print(f"\n== {rotulo}")
        print(t[principais].to_string())
        resumo.append(t.assign(recorte=rotulo))
    por_ano = []
    for ano in sorted(prev["ano_teste"].unique()):
        t = somado(prev[prev["ano_teste"] == ano])
        por_ano.append(t.assign(recorte=str(ano)))
    por_ano = pd.concat(por_ano)
    resumo.append(por_ano)
    for col in ["brier", "ganho_sobre_constante", "auroc_media_ano"]:
        print(f"\n== por ano de teste: {col}")
        print(por_ano.reset_index().pivot(index="recorte", columns="index", values=col)[MODELOS].to_string())
    print("\n== C escolhido por ano")
    print(prev.drop_duplicates(["ano_teste", "modelo"]).pivot(index="ano_teste", columns="modelo", values="C")
          [list(REGRESSOES)].map(lambda c: f"{c:.4g}").to_string())
    pd.concat(resumo).rename_axis("modelo").reset_index().assign(criterio=criterio).to_csv(saida_met, index=False)
    print(f"\nSalvo em {saida_prev.relative_to(RAIZ)} e {saida_met.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
