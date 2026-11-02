"""Divisão treino/validação/teste das etapas 4 e 5 (D33, revista em 02/11).

Janela crescente por ano: cada ano de ANOS_TESTE é teste uma vez, com um
modelo ajustado só nos anos anteriores (de INICIO até o ano antes do teste).
Nada do ano de teste nem dos seguintes entra no ajuste nem na escolha de
hiperparâmetros.

Hiperparâmetros (regularização, limiar) são escolhidos por validação
interna, também em janela crescente, dentro dos anos anteriores ao teste:
cada ano v de INICIO + 1 até o ano antes do teste é previsto por um modelo
ajustado nos anos de INICIO até v - 1, e a escolha usa as previsões de todos
esses anos juntas. Revisão de 02/11: antes a validação era só o ano anterior
ao teste, que tem de 6 a 62 nominais; com isso, a regularização escolhida
pulava oito ordens de grandeza entre anos vizinhos.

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


def dobras(ano: pd.Series) -> list[tuple[int, pd.Series, pd.Series]]:
    """(ano_teste, ajuste, teste) como máscaras sobre `ano` (ano_grupo).

    ajuste = todos os anos de INICIO até o ano antes do teste.
    """
    return [(t, (ano >= INICIO) & (ano < t), ano == t) for t in ANOS_TESTE]


def validacao_interna(ano: pd.Series, t: int) -> list[tuple[int, pd.Series, pd.Series]]:
    """(ano_validado, treino, validacao) dentro dos anos anteriores ao teste `t`.

    Cada ano v de INICIO + 1 a t - 1 é previsto por um modelo ajustado em
    INICIO..v - 1; as previsões de todos os v juntas escolhem os hiperparâmetros.
    """
    return [(v, (ano >= INICIO) & (ano < v), ano == v) for v in range(INICIO + 1, t)]
