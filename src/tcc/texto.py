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


# Parte normativa (passo 2.5) ------------------------------------------------

def _plano(texto: str) -> str:
    """Minúsculas sem acento com o MESMO comprimento do texto original.

    Cada caractere vira um só (a letra base), para que as posições achadas
    no texto plano valham no original.
    """
    import unicodedata
    return "".join((unicodedata.normalize("NFKD", c)[:1] or " ") for c in texto).lower()


INICIOS = {
    "decreta": r"congresso\s*nacional\s*decreta\s*(?:e\s+eu\s+sanciono\s+a\s+seguinte\s+lei\s*)?:?",
    "medida_provisoria": r"adota\s*a\s*seguinte\s*medida\s*provisoria[^:]{0,40}:?",
}
FINS = {
    "sala": r"sala\s+(?:d[aeo]s?\s+)?(?:comissao|comissoes|sessoes|sessao|reunioes|reuniao)",
    "justificacao": r"(?:^|\n)[^\S\n]*justifica(?:cao|tiva)[^\S\n]*(?:\n|$)",
    "brasilia": r"\bbrasilia(?:\s*-\s*df)?\s*,\s*(?:em\s*)?(?:\d|de\s+de)",
    "senado": r"\bsenado\s+federal\s*,\s*em\b",
    "assinatura_relator": r"\brelatora?\s*(?:\n|$)|deputad[oa]\s+federal\s+\S+\s*/\s*[a-z]{2}\b",
    "exposicao_motivos": r"exposicao\s+de\s+motivos|\bem\s+interministerial\s+n|\bemi\s+n",
    "plenario": r"\bplenario\s*,\s*em\b",
    "data_em_branco": r"\bem\s+de\s+de\s+\d{4}",
}
# Linhas de cabeçalho, rodapé e assinatura eletrônica que se repetem em cada
# página dos PDFs recentes e trazem o nome do deputado ("Gabinete do
# Deputado X", "Assinado eletronicamente pelo(a) Dep. X"): saem inteiras.
LINHAS_RUIDO = [
    r"apresenta.{0,3}o\s*:\s*\d",
    r"=>\s*(?:pl|plv|mpv|plp)\b",
    r"\b(?:prlp?|cvo|par|sbt|ssp)\s*n\s*[.o]*\s*\d",
    r"\*\s*cd\d{6,}",
    r"assinado\s+eletronicamente",
    r"verificar\s+a\s+assinatura",
    r"infoleg",
    r"autenticidade",
    r"gabinete\s+(?:d[oa]\s+)?deputad",
    r"este\s+texto\s+nao\s+substitui",
    r"^\s*\d{1,4}\s*$",
    r"^\s*camara\s+dos\s+deputados\s*$",
    # assinatura eletrônica com o nome ("Documento eletrônico assinado por
    # Dep. X, através do ponto SDR_..., na forma do art. 102 do RICD c/c o
    # Ato da Mesa n. 80") e rodapé do gabinete ("Câmara dos Deputados, Anexo
    # III, gabinete 512, e-mail: dep.fulano@camara.leg.br")
    r"\bdep\.\s*[a-z]",
    r"pelo\s*\(a\)",
    r"assinatura\s+eletronica|eletronico\s+assinado",
    r"ponto\s+sdr",
    r"ato\s+da\s+mesa\s+n\S*\s*80",
    r"e-?mail|@camara|camara\.leg\.br|\bfax\b|\btel\s*[.:]",
    r"camara\s+dos\s+deputados.{0,15}anexo|anexo\s+i{1,3}v?\b.{0,20}gabinete",
    # linha que começa com o nome de um parlamentar (cabeçalho do gabinete no
    # topo de cada página ou assinatura) e as linhas "Relator"/"Presidente"
    r"^\s*(?:deputad[oa]|senadora?)\s+[a-z]{3,}",
    r"^\s*(?:relatora?|presidente)\b.{0,30}$",
]


def limpar_linhas(texto: str) -> tuple[str, int]:
    """Tira as linhas de ruído (LINHAS_RUIDO); devolve (texto, linhas tiradas)."""
    import re as _re
    padroes = [_re.compile(p) for p in LINHAS_RUIDO]
    ficam, tiradas = [], 0
    for linha in texto.split("\n"):
        if any(p.search(_plano(linha)) for p in padroes):
            tiradas += 1
        else:
            ficam.append(linha)
    return "\n".join(ficam), tiradas


def parte_normativa(texto: str, ultimo: bool) -> dict:
    """Recorta o texto da lei de um documento (passo 2.5).

    Começa logo depois de "O Congresso Nacional decreta:" (projetos, PLV,
    substitutivos, emendas) ou de "adota a seguinte Medida Provisória, com
    força de lei:" (MP); sem nenhum dos dois, no primeiro "Art. 1º". Termina no primeiro marcador de fim depois disso
    (FINS: "Sala da Comissão/das Sessões", "Justificação", "Brasília, 21 de",
    "Senado Federal, em" (autógrafo do Senado), "Exposição de Motivos", data
    em branco "em de de 2011", "Plenário, em", a palavra "Relator" sozinha no fim da
    linha ou "Deputado Federal PT/MS"), que é onde começam a assinatura, a
    justificativa do autor ou a exposição de motivos. Sem marcador de fim, vai até o fim do documento.

    `ultimo`: se o início aparece mais de uma vez, usa o último (pareceres
    com mais de um substitutivo terminam no texto final) ou o primeiro
    (projeto e MP originais).
    """
    import re as _re
    plano = _plano(texto)
    achados = []
    for nome, p in INICIOS.items():
        achados += [(m.start(), m.end(), nome) for m in _re.finditer(p, plano)]
    if not achados:
        # Sem a fórmula de promulgação (OCR que a perdeu, documento sem ela):
        # começa no primeiro "Art. 1º".
        m = _re.search(r"\bart\.?\s*1\s*(?:o|º|°|\.|-)", plano)
        if not m:
            return dict(texto_normativo=None, inicio="nenhum", fim=None, n_inicios=0, linhas_tiradas=0)
        achados = [(m.start(), m.start(), "art1")]
    achados.sort()
    _, comeco, inicio = achados[-1] if ultimo else achados[0]
    resto = plano[comeco:]
    fins = [(m.start(), nome) for nome, p in FINS.items() if (m := _re.search(p, resto))]
    if fins:
        pos, fim = min(fins)
    else:
        pos, fim = len(resto), "nenhum"
    trecho, tiradas = limpar_linhas(texto[comeco:comeco + pos])
    return dict(texto_normativo=trecho.strip(), inicio=inicio, fim=fim,
                n_inicios=len(achados), linhas_tiradas=tiradas)
