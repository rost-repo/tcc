"""Divisão treino/validação/teste das etapas 4 e 5 (D33).

Janela crescente por ano: cada ano de ANOS_TESTE é teste uma vez; o modelo
desse ano treina com os anos de INICIO até dois anos antes e escolhe
hiperparâmetros no ano anterior (validação); depois é reajustado com treino
e validação juntos e avaliado no ano de teste. Nada do ano de teste nem dos
seguintes entra no ajuste.

Todas as votações de uma proposição ficam no ano da sua primeira votação
na P1 (ano_grupo), para que uma proposição nunca apareça dos dois lados. A
P2 herda a divisão pelo id da votação.

A divisão aleatória (agrupada por proposição) fica só como comparação, na
etapa 6: a diferença entre as duas mede quanto do sinal é contexto de época.
"""

from __future__ import annotations

import pandas as pd

INICIO = 2015
ANOS_TESTE = range(2019, 2026)


def ano_grupo(p1: pd.DataFrame) -> pd.Series:
    """Ano da primeira votação da proposição, para cada votação de `p1`."""
    datas = pd.to_datetime(p1["data"])
    primeira = datas.groupby(p1["proposicao_id"].astype(str)).transform("min")
    return primeira.dt.year


def dobras(ano: pd.Series) -> list[tuple[int, pd.Series, pd.Series, pd.Series]]:
    """(ano_teste, treino, validacao, teste) como máscaras sobre `ano` (ano_grupo)."""
    saida = []
    for t in ANOS_TESTE:
        treino = (ano >= INICIO) & (ano < t - 1)
        saida.append((t, treino, ano == t - 1, ano == t))
    return saida
