"""Texto votado (etapa 2): qual documento foi objeto de cada votação."""

from __future__ import annotations

import pandas as pd

# Objetos possíveis de uma votação de texto principal de PL ou MPV (passo 2.1).
OBJETOS = ["projeto", "mpv", "plv", "substitutivo", "subemenda_substitutiva",
           "emenda_substitutiva", "emenda_aglutinativa", "outro"]

_INICIO = r"^(?:aprovad[oa]s?|rejeitad[oa]s?)(?:,? por unanimidade)?(?:,? em primeiro turno)?,? (?:(?:o|a|este|esta) )?"


def objeto_votado(descricao: pd.Series) -> pd.Series:
    """Documento que foi votado, pela descrição da votação (passo 2.1).

    "Na forma do/da ..." vem primeiro: em "Aprovada a Medida Provisória nº X,
    na forma do Projeto de Lei de Conversão", o texto votado é o PLV, não a
    MP; o mesmo vale para "na forma do texto consolidado do PLV". Depois vale o objeto que abre a frase. A ordem importa: "projeto de
    lei de conversão" antes de "projeto"; "subemenda substitutiva" e "emenda
    aglutinativa" antes de "emenda substitutiva"; todas antes de
    "substitutivo". A regra da subemenda aceita as grafias erradas "Submenda" e "Subemeda", e a do substitutivo aceita
    "Substittutivo" (passo 1.4).
    """
    d = descricao.str.lower().str.strip().str.replace(r"\s+", " ", regex=True)
    forma = d.str.extract(r"na forma d[oa] (.*)")[0].fillna("")
    objeto = d.str.replace(_INICIO, "", regex=True)
    obj = pd.Series("outro", index=descricao.index)
    regras = [
        ("plv", forma.str.contains(r"lei (?:de ?)?convers[aã]o")),
        ("emenda_aglutinativa", forma.str.match(r"emenda aglutinativa")),
        ("outro", forma.ne("")),  # outra forma (ex.: texto consolidado): conferir à mão
        ("plv", objeto.str.match(r"projeto de lei (?:de )?convers[aã]o")),
        ("emenda_aglutinativa", objeto.str.match(r"emenda aglutinativa")),
        ("subemenda_substitutiva", objeto.str.match(r"sube?me?n?da substitutiva")),
        ("emenda_substitutiva", objeto.str.match(r"emenda substitutiva")),
        ("substitutivo", objeto.str.match(r"substit+ut+ivo")),
        ("mpv", objeto.str.match(r"medida provis[oó]ria")),
        ("projeto", objeto.str.match(r"projeto\b|pl\b")),
    ]
    livre = pd.Series(True, index=descricao.index)
    for nome, regra in regras:
        obj[livre & regra] = nome
        livre &= ~regra
    return obj


# Sigla, na API da Câmara, do documento votado de cada objeto (passo 2.2).
# "projeto" e "mpv" ficam de fora: o texto é o da própria proposição.
# A emenda substitutiva aparece como ESP ou como EMP (emenda de Plenário).
SIGLAS_DO_OBJETO = {
    "plv": ["PLV"],
    "substitutivo": ["SBT"],
    "subemenda_substitutiva": ["SSP"],
    "emenda_substitutiva": ["ESP", "EMP"],
    "emenda_aglutinativa": ["EMA"],
}


_NUMERO_DOC = (r"(?:convers[aã]o|aglutinativa(?: substitutiva)?(?: global)?"
               r"|substitutiva(?: global)?(?: de plen[aá]rio)?)\s*,?\s*n[º°o.]*\s*(\d+)")


def numero_do_documento(descricao: pd.Series) -> pd.Series:
    """Número do documento votado quando a descrição o traz (passo 2.2c).

    Só vale o número colado ao nome do documento: "Projeto de Lei de
    Conversão nº 3", "Emenda Aglutinativa Substitutiva Global nº 1",
    "Emenda Substitutiva de Plenário nº 5". O "nº" de "Substitutivo ao Projeto
    de Lei nº 17" é o número do projeto, não do substitutivo, e não é pego.
    """
    d = descricao.str.lower().str.replace(r"\s+", " ", regex=True)
    return d.str.extract(_NUMERO_DOC)[0].astype("Int64")
