"""Texto votado (etapa 2): qual documento foi objeto de cada votação."""

from __future__ import annotations

import re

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


def normalizar(texto: str) -> str:
    """Minúsculas, sem acento e com espaços simples, para comparar nomes."""
    import unicodedata
    t = unicodedata.normalize("NFKD", texto or "").encode("ascii", "ignore").decode()
    return " ".join(t.lower().split())


def orgao_citado(descricao: str, sigla: str, nome: str) -> bool:
    """A descrição da votação cita este órgão? (passo 2.2c)

    Cita quando traz o nome inteiro do órgão ("Comissão de Segurança Pública e
    Combate ao Crime Organizado") ou a sigla como palavra ("CCJR", "CFT").
    Comissão especial: o nome oficial é longo ("Comissão Especial destinada a
    proferir parecer ao Projeto de Lei nº ..."), e a descrição diz só
    "Comissão Especial"; basta isso.
    """
    d, n = normalizar(descricao), normalizar(nome)
    if n and n in d:
        return True
    if sigla and f" {sigla.lower()} " in f" {d.replace(',', ' ').replace('.', ' ')} ":
        return True
    return n.startswith("comissao especial") and "comissao especial" in d


# Qualidade do texto extraído de uma página de PDF (passo 2.4).
_PALAVRA = re.compile(r"^[a-záéíóúâêôãõàçü]{2,}$", re.IGNORECASE)
_VOGAL = re.compile(r"[aeiouáéíóúâêôãõà]", re.IGNORECASE)
_BORDAS = ".,;:()[]\"'”“‘’-–—§º°ª/"
MIN_CARACTERES = 50   # abaixo disso a página é "vazia" (imagem sem camada de texto)
MIN_PALAVRAS = 0.4    # abaixo disso a página é "ilegivel" (OCR ruim ou fonte com codificação quebrada)


def qualidade_pagina(texto: str) -> dict:
    """Mede o texto de uma página: caracteres, palavras e parte de palavras válidas.

    Palavra válida = só letras (com acento), 2 ou mais, com pelo menos uma
    vogal, depois de tirar pontuação das bordas. Texto limpo fica em 0,65 a
    0,9 (números, datas e siglas não contam como válidas); OCR ruim e fontes
    com codificação quebrada ("ƉƌĞƐĞŶƚĂĕĆŽ") ficam perto de 0.
    """
    toks = texto.split()
    validas = sum(1 for w in toks if _PALAVRA.match(w.strip(_BORDAS)) and _VOGAL.search(w))
    chars = len(texto.strip())
    parte = validas / len(toks) if toks else 0.0
    classe = "vazia" if chars < MIN_CARACTERES else ("ilegivel" if parte < MIN_PALAVRAS else "boa")
    return dict(caracteres=chars, palavras=len(toks), parte_validas=round(parte, 3), classe=classe)
