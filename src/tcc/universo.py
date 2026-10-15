"""Montagem das votações do Plenário usada pelas análises exploratórias.

Junta as votações de 2003 a 2025, a classificação de tipo (VERSÃO 0, não
validada), o critério de nominal D16, o governo e a proposição vinculada.
"""

from __future__ import annotations

import pandas as pd

from tcc.camara import RAIZ, ler_anual
from tcc.periodos import governo
from tcc.votacoes import classificar_v0, marcar_nominal

ANOS = range(2003, 2026)
PASTA_PROP = RAIZ / "dados" / "brutos" / "proposicoes"
TIPOS_PRINCIPAIS = ["PL", "PLP", "PEC", "MPV", "PLV", "PDC", "PDL", "PRC"]
# Núcleo da P1 (decisões D18 e D19): sem PEC/PLP (quórum) e sem decretos e
# resoluções. MSC fica fora: as votações ligadas a MSC são, pela descrição, de
# projetos de decreto legislativo (a vinculação aponta a mensagem, não o PDC).
NUCLEO_P1 = ["PL", "MPV"]


def carregar_plenario(anos=ANOS) -> pd.DataFrame:
    """Votações do Plenário com tipo, nominal, governo e proposição vinculada.

    Quando a votação tem várias proposições vinculadas, usa a primeira de um
    tipo principal. PDC e PDL viram "PDC/PDL" (PDL substituiu PDC em 2019).
    """
    vot = pd.concat([ler_anual("votacoes", a) for a in anos], ignore_index=True)
    vot = vot[vot["siglaOrgao"] == "PLEN"].copy()
    vot["tipo_votacao"] = classificar_v0(vot["descricao"])
    vot = marcar_nominal(vot)
    vot["data"] = pd.to_datetime(vot["data"])
    vot["governo"] = governo(vot["data"])

    prop = pd.concat([ler_anual("votacoesProposicoes", a) for a in anos], ignore_index=True)
    prop = prop[~prop["proposicao_id"].isin(["", "0"])].copy()
    prop["prioridade"] = (~prop["proposicao_siglaTipo"].isin(TIPOS_PRINCIPAIS)).astype(int)
    prop = prop.sort_values(["idVotacao", "prioridade"]).drop_duplicates("idVotacao")
    vot = vot.merge(
        prop[["idVotacao", "proposicao_id", "proposicao_siglaTipo"]],
        left_on="id", right_on="idVotacao", how="left",
    )
    vot["tipo_prop"] = vot["proposicao_siglaTipo"].replace({"PDC": "PDC/PDL", "PDL": "PDC/PDL"})
    return vot


def ler_proposicoes(tipo: str) -> pd.DataFrame:
    """Concatena os arquivos anuais de proposições baixados no passo 1.1b."""
    arquivos = sorted(PASTA_PROP.glob(f"{tipo}-*.csv"))
    return pd.concat(
        [pd.read_csv(f, sep=";", encoding="utf-8-sig", dtype=str, keep_default_na=False) for f in arquivos],
        ignore_index=True,
    )


def taxa(df: pd.DataFrame, por) -> pd.DataFrame:
    """Votações, nominais e % nominal por grupo."""
    g = df.groupby(por, observed=True)["nominal"].agg(votacoes="size", nominais="sum")
    g["pct_nominal"] = (100 * g["nominais"] / g["votacoes"]).round(1)
    return g
