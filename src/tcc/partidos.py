"""Siglas de partido.

canonica normaliza só a grafia (maiúsculas e apelidos que aparecem nos
arquivos, como PATRI para PATRIOTA). linhagem_na_data junta as renomeações e
aplica as fusões pela data (D31, etapa 3); é a unidade da P2 (passo 1.6) e o
nome usado na composição ministerial (passo 1.8).
"""

APELIDOS = {
    "REPUBLICAN": "REPUBLICANOS", "SOLIDARIED": "SOLIDARIEDADE", "SD": "SOLIDARIEDADE",
    "SDD": "SOLIDARIEDADE", "PODEMOS": "PODE", "PATRI": "PATRIOTA", "CIDADAN": "CIDADANIA",
    "UNIAO": "UNIÃO",
}
SEM_PARTIDO = "S.PART."


def canonica(sigla: str) -> str:
    s = sigla.strip().upper()
    return APELIDOS.get(s, s)


# Linhagem: um nome estável para cada partido ao longo das mudanças de nome,
# para comparar a sigla do deputado no voto com a composição ministerial
# (passo 1.8), que vem com nomes de outras épocas. Só renomeações; fusões
# entre partidos distintos (DEM + PSL = União) são tratadas por data em
# linhagem_na_data. O Prona fica com o próprio nome: até a fusão com o PL
# (PR, 2006) era outro partido e votava ao lado dele, e depois os deputados
# já aparecem como PR (incorporação, D31).
LINHAGEM = {
    "PMDB": "MDB", "PR": "PL", "PRB": "REPUBLICANOS", "PMR": "REPUBLICANOS",
    "REP": "REPUBLICANOS", "PPS": "CIDADANIA", "PTN": "PODE", "PEN": "PATRIOTA", "PTDOB": "AVANTE",
    "PT DO B": "AVANTE", "SD": "SOLIDARIEDADE", "PFL": "DEM", "UNIAO": "UNIÃO", "PSDC": "DC",
    "PPB": "PP", "NOVO": "NOVO",
}
FUSAO_UNIAO = "2022-02-08"  # DEM e PSL viram União Brasil


def linhagem(sigla: str) -> str:
    s = canonica(sigla)
    return LINHAGEM.get(s, s)


def linhagem_na_data(sigla: str, data: str) -> str:
    """Linhagem, com DEM e PSL lidos como União a partir da fusão."""
    s = linhagem(sigla)
    if s in ("DEM", "PSL") and data >= FUSAO_UNIAO:
        return "UNIÃO"
    return s
