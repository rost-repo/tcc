"""Siglas de partido.

Só a grafia é normalizada (maiúsculas e apelidos que aparecem nos arquivos,
como PATRI para PATRIOTA). Fusões e mudanças de nome (PMDB e MDB, PFL e DEM)
não são juntadas aqui: isso é escolha de método da etapa 3.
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
# (passo 1.8), que vem com nomes de outras épocas. Só renomeações e a fusão
# de PL e Prona (PR, 2006); fusões entre partidos distintos (DEM + PSL =
# União) são tratadas por data em linhagem_na_data.
LINHAGEM = {
    "PMDB": "MDB", "PR": "PL", "PRONA": "PL", "PRB": "REPUBLICANOS", "PMR": "REPUBLICANOS",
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
