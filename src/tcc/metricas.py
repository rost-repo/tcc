"""Métricas da P1 (D34), usadas nos baselines (etapa 4) e nos modelos de texto (etapa 5).

Principal: Brier (erro quadrático médio da probabilidade), com o ganho de um
modelo sobre outro como redução do Brier (skill score). Secundária: AUROC.
F1 da classe nominal, com limiar escolhido na validação, para comparar com
a literatura. As outras métricas de classificação vêm junto.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, brier_score_loss, f1_score,
                             log_loss, matthews_corrcoef, precision_score, recall_score, roc_auc_score)

LIMIARES = np.round(np.arange(0.02, 0.99, 0.01), 2)


def melhor_limiar(y, p) -> float:
    """Limiar que maximiza o F1 da classe positiva (usar só na validação)."""
    f1 = [f1_score(y, p >= t, zero_division=0) for t in LIMIARES]
    return float(LIMIARES[int(np.argmax(f1))])


def metricas(y, p, limiar) -> dict:
    """`limiar` pode ser um número ou um por linha (no teste somado, cada ano usa o da sua validação)."""
    y = np.asarray(y, dtype=int)
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    c = p >= np.asarray(limiar, dtype=float)
    duas = len(set(y)) == 2
    return {
        "n": len(y), "positivos": int(y.sum()),
        "brier": brier_score_loss(y, p),
        "log_loss": log_loss(y, p, labels=[0, 1]),
        "auroc": roc_auc_score(y, p) if duas else np.nan,
        "acuracia": accuracy_score(y, c),
        "acuracia_balanceada": balanced_accuracy_score(y, c) if duas else np.nan,
        "precisao": precision_score(y, c, zero_division=0),
        "revocacao": recall_score(y, c, zero_division=0),
        "f1": f1_score(y, c, zero_division=0),
        "f1_macro": f1_score(y, c, average="macro", zero_division=0),
    }


def ganho(brier_modelo: float, brier_referencia: float) -> float:
    """Fração do erro (Brier) da referência que o modelo remove."""
    return 1 - brier_modelo / brier_referencia


# ---------------------------------------------------------------- AUPRC e limiar por posição (09/11/2026)

def precisao_media(y, p) -> float:
    """AUPRC como precisão média (average precision), igual ao average_precision_score do scikit-learn.

    Percorre as votações da mais para a menos provável; em cada limiar distinto, soma a
    precisão ponderada pelo quanto a revocação subiu. Ao acaso, vale a taxa de positivos.
    Escrita em numpy porque o bootstrap a chama centenas de milhares de vezes.
    """
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    npos = y.sum()
    if npos == 0 or npos == len(y):
        return np.nan
    ordem = np.argsort(-p, kind="mergesort")
    ps, ys = p[ordem], y[ordem]
    fim = np.r_[np.nonzero(np.diff(ps))[0], len(ps) - 1]   # último índice de cada limiar distinto
    vp = np.cumsum(ys)[fim]
    prec = vp / (fim + 1)
    rev = vp / npos
    return float(np.sum(np.diff(np.r_[0.0, rev]) * prec))


def ap_media_ano(y, p, ano) -> float:
    """Média, entre os anos, da AUPRC dentro de cada ano (anos sem as duas classes ficam fora)."""
    y, p, ano = np.asarray(y), np.asarray(p), np.asarray(ano)
    vals = [precisao_media(y[ano == a], p[ano == a]) for a in np.unique(ano) if len(np.unique(y[ano == a])) == 2]
    return float(np.mean(vals))


def marcar_topk(p, ano, fracao: dict) -> np.ndarray:
    """Limiar por posição: em cada ano a, marca como positivas as round(fracao[a] × n) votações mais prováveis.

    Não depende do nível das probabilidades, só da ordem dentro do ano, então não degenera
    quando a taxa de positivos muda de um ano para outro. Empate na fronteira: ordem estável.
    """
    p, ano = np.asarray(p, dtype=float), np.asarray(ano)
    c = np.zeros(len(p), dtype=bool)
    for a in np.unique(ano):
        idx = np.nonzero(ano == a)[0]
        k = int(round(fracao[a] * len(idx)))
        if k > 0:
            c[idx[np.argsort(-p[idx], kind="mergesort")[:k]]] = True
    return c


def metricas_classe(y, c) -> dict:
    """Métricas com a classe já decidida (c booleano)."""
    y, c = np.asarray(y, dtype=int), np.asarray(c, dtype=int)
    return {"f1": f1_score(y, c, zero_division=0), "f1_macro": f1_score(y, c, average="macro", zero_division=0),
            "mcc": matthews_corrcoef(y, c), "precisao": precision_score(y, c, zero_division=0),
            "revocacao": recall_score(y, c, zero_division=0),
            "especificidade": recall_score(y, c, pos_label=0, zero_division=0), "acuracia": accuracy_score(y, c),
            "acuracia_balanceada": balanced_accuracy_score(y, c) if len(set(y)) == 2 else np.nan,
            "marcadas": float(c.mean())}
