"""Leitura dos arquivos anuais de votações da Câmara (passos 1 e 1.1c)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]
PASTA_VOTACOES = RAIZ / "dados" / "brutos" / "votacoes"
PASTA_VOTOS = RAIZ / "dados" / "brutos" / "votos"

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


def ler_votos(ano: int, colunas: list[str] | None = None) -> pd.DataFrame:
    """Votos por deputado de um ano (passo 1.1c), só com as colunas pedidas.

    Os arquivos recentes passam de 40 MB; ler só as colunas usadas poupa
    memória.
    """
    caminho = PASTA_VOTOS / f"votacoesVotos-{ano}.csv"
    return pd.read_csv(
        caminho,
        sep=";",
        encoding="utf-8-sig",
        dtype=str,
        keep_default_na=False,
        usecols=colunas,
    )
