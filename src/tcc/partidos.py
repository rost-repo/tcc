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
