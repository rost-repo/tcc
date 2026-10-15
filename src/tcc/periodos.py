"""Períodos de governo usados para agrupar as votações.

As datas são as de posse (ou de afastamento, no caso de Dilma II). Temer
começa no afastamento de Dilma pelo Senado, em 12/05/2016, quando assumiu
como presidente em exercício.
"""

from __future__ import annotations

import pandas as pd

# (nome, início inclusive). Cada governo vai até o início do seguinte.
GOVERNOS = [
    ("Lula I", "2003-01-01"),
    ("Lula II", "2007-01-01"),
    ("Dilma I", "2011-01-01"),
    ("Dilma II", "2015-01-01"),
    ("Temer", "2016-05-12"),
    ("Bolsonaro", "2019-01-01"),
    ("Lula III", "2023-01-01"),
]

ORDEM = [nome for nome, _ in GOVERNOS]


def governo(datas: pd.Series) -> pd.Series:
    """Nome do governo em cada data (série de datas ou de texto AAAA-MM-DD)."""
    datas = pd.to_datetime(datas)
    inicios = pd.to_datetime([inicio for _, inicio in GOVERNOS])
    rotulos = pd.cut(
        datas,
        bins=list(inicios) + [pd.Timestamp.max],
        labels=ORDEM,
        right=False,
    )
    return pd.Series(pd.Categorical(rotulos, categories=ORDEM, ordered=True), index=datas.index)


def partido_do_presidente(datas: pd.Series) -> pd.Series:
    """Partido do presidente da República em cada data ("" quando sem partido).

    Bolsonaro: PSL até a desfiliação (19/11/2019), sem partido até a filiação
    ao PL (30/11/2021), PL depois. Temer: PMDB, que voltou a se chamar MDB
    em 2017; as duas siglas são devolvidas para casar com os dados.
    """
    datas = pd.to_datetime(datas)
    gov = governo(datas).astype(str)
    partido = pd.Series("", index=datas.index)
    partido[gov.isin(["Lula I", "Lula II", "Dilma I", "Dilma II", "Lula III"])] = "PT"
    partido[gov == "Temer"] = "PMDB|MDB"
    bolso = gov == "Bolsonaro"
    partido[bolso & (datas < pd.Timestamp("2019-11-20"))] = "PSL"
    partido[bolso & (datas >= pd.Timestamp("2021-11-30"))] = "PL"
    return partido
