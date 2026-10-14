"""Leitura dos arquivos anuais de votações da Câmara baixados no passo 1."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]
PASTA_VOTACOES = RAIZ / "dados" / "brutos" / "votacoes"

TIPOS = ["votacoes", "votacoesOrientacoes", "votacoesProposicoes"]


def ler_anual(tipo: str, ano: int, pasta: Path = PASTA_VOTACOES) -> pd.DataFrame:
    """Lê um arquivo anual como texto, sem converter tipos.

    Tudo vem como string de propósito: ids como "2345501-28" e campos vazios
    não podem ser reinterpretados pelo pandas. As conversões são feitas
    explicitamente em cada passo.
    """
    caminho = pasta / f"{tipo}-{ano}.csv"
    return pd.read_csv(
        caminho,
        sep=";",
        encoding="utf-8-sig",
        dtype=str,
        keep_default_na=False,
    )
