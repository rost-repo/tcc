"""Métricas da P1 (D34), usadas nos baselines (etapa 4) e nos modelos de texto (etapa 5).

Principal: Brier (erro quadrático médio da probabilidade), com o ganho de um
modelo sobre outro como redução do Brier (skill score). Secundária: AUROC.
F1 da classe nominal, com limiar escolhido na validação, para comparar com
a literatura. As outras métricas de classificação vêm junto.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, brier_score_loss, f1_score,
                             log_loss, precision_score, recall_score, roc_auc_score)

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
