"""Bootstrap por proposição da P1 (intervalos de confiança das etapas 4, 5 e 6).

Mede quanto uma métrica de teste variaria só por acaso, sem treinar nada de
novo: reamostra as votações de teste já previstas e recalcula as métricas.

- Unidade sorteada = proposição, não votação: as votações de uma mesma
  proposição não são independentes (D33 já põe a proposição inteira num ano).
- Sorteio dentro de cada ano de teste (estratificado): cada repetição tem
  o mesmo número de proposições por ano que o teste, e a AUROC média por
  ano continua definida em todos os anos.
- Todas as previsões comparadas usam a MESMA amostra em cada repetição
  (bootstrap pareado), então a diferença entre dois modelos desconta o que
  as votações sorteadas têm de fácil ou difícil para ambos.
- Intervalo = percentis 2,5% e 97,5% das repetições (95%).

N_REPETICOES = 2.000: o mínimo usual para intervalos de percentil de 95%
(Efron e Tibshirani, 1993, recomendam ao menos 1.000). SEMENTE fixa para
o resultado ser reproduzível.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score  # noqa: F401 (referência da auroc_rapida)

from tcc.metricas import ap_media_ano

N_REPETICOES = 2000
SEMENTE = 0
NIVEL = 0.95


def blocos_por_ano(ano, grupo) -> dict:
    """{ano: [posições das votações de cada proposição desse ano]}."""
    df = pd.DataFrame({"ano": np.asarray(ano), "grupo": np.asarray(grupo)})  # índice = posição
    return {a: [g.index.to_numpy()[v] for v in g.groupby("grupo").indices.values()]
            for a, g in df.groupby("ano")}


def amostrar(blocos: dict, rng: np.random.Generator) -> np.ndarray:
    """Posições de uma reamostra: em cada ano, tantas proposições quantas há, com reposição."""
    pos = []
    for props in blocos.values():
        for i in rng.integers(0, len(props), len(props)):
            pos.append(props[i])
    return np.concatenate(pos)


def auroc_rapida(y, p) -> float:
    """AUROC pela estatística de Mann-Whitney com postos médios (igual à roc_auc_score, empates contam meio).

    Usada no bootstrap, que chama a AUROC centenas de milhares de vezes; a do scikit-learn é ~15× mais lenta.
    """
    y = np.asarray(y)
    n1 = int(y.sum())
    n0 = len(y) - n1
    r = rankdata(p)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def auroc_media_ano(y, p, ano) -> float:
    """Média, entre os anos, da AUROC dentro de cada ano (anos sem as duas classes ficam fora)."""
    vals = [auroc_rapida(y[ano == a], p[ano == a]) for a in np.unique(ano) if len(np.unique(y[ano == a])) == 2]
    return float(np.mean(vals))


def brier(y, p) -> float:
    return float(np.mean((p - y) ** 2))


def medir(y, previsoes: dict, ano) -> dict:
    """{(modelo, métrica): valor} com AUROC média por ano, AUPRC média por ano e Brier de cada previsão."""
    out = {}
    for nome, p in previsoes.items():
        out[(nome, "auroc_media_ano")] = auroc_media_ano(y, p, ano)
        out[(nome, "auprc_media_ano")] = ap_media_ano(y, p, ano)
        out[(nome, "brier")] = brier(y, p)
    return out


def reamostrar(y, previsoes: dict, ano, grupo, n: int = N_REPETICOES, semente: int = SEMENTE) -> pd.DataFrame:
    """Uma linha por repetição; colunas (modelo, métrica). As previsões são arrays alinhados com y."""
    y, ano = np.asarray(y, dtype=int), np.asarray(ano)
    previsoes = {k: np.asarray(v, dtype=float) for k, v in previsoes.items()}
    rng = np.random.default_rng(semente)
    blocos = blocos_por_ano(ano, grupo)
    linhas = []
    for _ in range(n):
        pos = amostrar(blocos, rng)
        linhas.append(medir(y[pos], {k: v[pos] for k, v in previsoes.items()}, ano[pos]))
    return pd.DataFrame(linhas)


def intervalo(valores, nivel: float = NIVEL) -> tuple[float, float]:
    a = (1 - nivel) / 2
    return float(np.quantile(valores, a)), float(np.quantile(valores, 1 - a))
