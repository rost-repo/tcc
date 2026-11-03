"""Texto votado (etapa 2): qual documento foi objeto de cada votação."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from pathlib import Path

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
    # "na forma do/da" e também "na forma dos arts. 1º ao 5º e 17 do Projeto
    # de Lei de Conversão" (MPV 255/2005)
    forma = d.str.extract(r"na forma d[oa]s? (.*)")[0].fillna("")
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
    "decreta": (r"congresso\s*nacional\s*decreta\s*(?:e\s+eu\s+sanciono\s+a\s+seguinte\s+lei\s*)?:?"
                r"|congresso\s*nacional\s*(?:resolve\s*)?:"),  # OCR que perdeu o "decreta"
    "de_se_redacao": r"de-?\s*se\s+(?:a\s+)?seguinte\s+redacao\s*,?\s+(?:ao|a|aos)\s+[^:\n]{0,60}:",  # emendas
    # "..., com força de lei:"; quando o OCR troca os dois-pontos por ponto
    # ("com força de lei."), o começo não pode avançar sobre o "Art. 1º"
    "medida_provisoria": r"adota\s*a\s*seguinte\s*medida\s*provisoria(?:[^:]{0,40}?(?:forca\s*de\s*le\w*\s*[:.;]?|:))?",
}
FINS = {
    "sala": r"\bs[ai][ail]a\s+(?:d[aeo]s?\s+)?(?:comissao|comissoes|sessoes|sessao|reunioes|reuniao)|\bsala\s+das\b",
    "camara_em": r"camara\s+dos\s+deputados\s*,\s*em\s+\d{1,2}\s*(?:o\s*)?de\s+[a-z]",
    # "Brasília, 21 de", "Brasília-DF, de de 2009" e, sem a vírgula que o OCR
    # às vezes perde, "Brasília 28 de março" (MPV 360/2007 no avulso do Senado)
    # Só no começo da linha, como na assinatura: no meio de um artigo,
    # "Brasília-DF, 3 (três) Varas" (512338) ou "firmado em Brasília, em 21 de
    # outubro de 2003" (2187275) não são o fim do texto.
    "brasilia": (r"(?m)^[^\w\n]{0,5}brasilia(?:\s*-\s*df)?\s*(?:,\s*(?:em\s*)?(?:\d|de\s+de)"
                 r"|\s+(?:em\s+)?\d{1,2}\s*(?:o\s*)?de\s+[a-z])"),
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
    # rodapé dos projetos digitalizados pela Mesa ("LexEdit / Autenticado
    # Eletronicamente, após conferência com o original. / PL n.709/2021"):
    # em páginas escaneadas é o único texto digital e escondia a página do
    # OCR (documentos 2271994, 2357055, 2360675)
    r"autenticado\s+eletronicamente",
    r"^\W*lexedit\W*$",
    r"^\W*(?:pl|plp|pec|pdl|mpv|plv)\s*n\s*[.o]*\s*\d[\d.]*\s*/\s*\d{4}\W*$",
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
    r"^\s*(?:deputad[oa]|senadora?)\s+[a-z]{2,}",
    # cabeçalho de liderança no papel timbrado do gabinete ("Liderança do
    # Partido Republicano da Ordem Social - PROS", "Vice-Líder do
    # REPUBLICANOS", "LIDERANÇA DA MAIORIA"); achado na terceira validação
    r"^\W{0,5}(?:[a-z]{1,3}\s+)?(?:vice-?\s*)?lider(?:anca)?\s+d[ao]s?\s+(?:partido|maioria|minoria|governo|bloco"
    r"|oposicao|republicanos|pt|pl|psd|psdb|mdb|pmdb|uniao|pp|psb|pdt|psol|podemos|novo|avante|solidariedade"
    r"|cidadania|pros|ptb|dem|psl|patriota|rede|pv|pcdob|psc)\b",
    r"^\W*ordem\s+social\s*-\s*pros\W*$",  # continuação do cabeçalho do PROS na linha seguinte
    r"^\s*(?:relatora?|presidente)\b.{0,30}$",
    # endereço e telefone do gabinete no rodapé, e "Fulano – PFL/MS"
    r"cep\s*:?\s*70\.?1\d0|\(61\)\s*321\d|gabinete\s+\d{3}",
    r"\bricd\b|leg\.br/cd\d|\bcd\d{9,}|ara\s+verificar|\*[0-9a-f]{8}\*",
    r"\b(?:pt|psdb|pfl|dem|pmdb|mdb|pl|pp|psd|psb|pdt|psol|ptb|pps|pv|pcdob|prb|pr|psc|pros|podemos|novo"
    r"|uniao|republicanos|solidariedade|avante|patriota|rede|cidadania|ptn|phs|pmn|prp|ptc|pen|sd)\s*[-/]\s*"
    r"(?:ac|al|am|ap|ba|ce|df|es|go|ma|mg|ms|mt|pa|pb|pe|pi|pr|rj|rn|ro|rr|rs|sc|se|sp|to)\b",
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


# Começo de reserva (sem a fórmula de promulgação): o "Art. 1º" que não é
# "Art. 1.775" nem "Art. 10". Nos pareceres, o primeiro "Art. 1º" depois do
# último título de texto ("SUBSTITUTIVO AO PROJETO...", "SUBEMENDA
# SUBSTITUTIVA...", "PROJETO DE LEI DE CONVERSÃO..."), porque antes dele vêm
# o relatório e o voto, que citam artigos.
_ART1 = r"\bart[.,]?\s*1\s*(?:o|°)?(?!\s*[\d.,]\d)(?!\d)"
_TITULO = (r"\b(?:substitutivo|subemenda\s+substitutiva|emenda\s+substitutiva|emenda\s+aglutinativa"
           r"|projeto\s+de\s+lei\s+de\s+conversao)\b")
# Fim pelo conteúdo: a cláusula de vigência ("Esta Lei entra em vigor...").
# Fica valendo quando vem antes do marcador de fim (ou quando não há
# marcador), e corta anexos, tabelas e lixo de OCR que sobram no fim.
_VIGOR = r"(?:esta|a\s+presente)\s+(?:lei|medida\s+provisoria)[^.;]{0,40}?\s+entra(?:ra)?\s+em\s+vigor[^\n]*?(?:\.(?=\s)|\.$|$)"
# Artigo de revogação logo depois da cláusula de vigência: "Art. 4º Fica
# revogada...", "Art. 22, fica revogado...", "Art. 3º Revogam-se...". Procurado
# nos 250 caracteres seguintes, porque às vezes há lixo de OCR no meio.
_REVOGA = r"\bart[.,]?\s*\d+\s*(?:o|°)?\s*[-.,–]?[^\n]{0,40}?revog"
# Título "JUSTIFICAÇÃO"/"JUSTIFICATIVA" do projeto: só em maiúsculas e numa
# linha sozinha, procurado no texto original. Em minúsculas, a palavra
# sozinha numa linha pode ser só quebra de linha do PDF no meio de um artigo.
_JUSTIFICACAO = r"(?:^|\n)[^\S\n]*JUSTIFICA(?:ÇÃO|CAO|ÇAO|TIVA)[^\S\n]*(?:\n|$)"
# Desdobramento logo depois da cláusula de vigência: parágrafo, § ou inciso
# dela ("Art. 40. Esta Lei entra em vigor... Parágrafo único. O disposto...").
# Achado na segunda validação (documento 2202962).
_DESDOBRAMENTO = r"[\W\d_]{0,20}(?:paragrafo\s+unico|§|\$\s*\d|8\s*\d+\s*o\b|[ivx]{1,4}\s*[-–]\s)"
# Trechos com nome de parlamentar que o OCR espalha por mais de uma linha
# (o limpar_linhas trabalha linha a linha e não pega).
TRECHOS_RUIDO = [
    r"gabinete\s+(?:d[oa]\s+)?deputad[oa]\s+[^\n]{0,60}(?:\n[^\n]{0,40})?",
    r"(?:assinad[oa]|chancela)[^\n]{0,60}\bd[eo]p\.\s*[^\n]{0,60}",
]


def _fim_por_vigor(plano: str, limite: int) -> int | None:
    """Posição logo depois da cláusula de vigência, ou None.

    None também quando um parágrafo ou inciso da própria cláusula vem logo
    depois dela, ou quando um artigo de revogação vem logo depois:
    a lista de revogações ("Ficam revogados: I - ...; II - ...") pode ser
    longa e não tem um fim fácil de achar, então o texto vai até o marcador
    de fim.
    """
    import re as _re
    vigores = list(_re.finditer(_VIGOR, plano[:limite]))
    if not vigores:
        return None
    fim = vigores[-1].end()
    if _re.search(_REVOGA, plano[fim:min(limite, fim + 250)]):
        return None
    # a cláusula tem desdobramento ("Parágrafo único. ...", "§ 1º", "I - ...")
    if _re.match(_DESDOBRAMENTO, plano[fim:min(limite, fim + 80)]):
        return None
    return fim


def parte_normativa(texto: str, ultimo: bool, inicios: list[str] | None = None) -> dict:
    """Recorta o texto da lei de um documento (passo 2.5).

    Começo (`inicio`):
    - "decreta": logo depois de "O Congresso Nacional decreta:" (projetos,
      PLV, substitutivos, emendas);
    - "medida_provisoria": logo depois de "adota a seguinte Medida
      Provisória, com força de lei:" (MP original);
    - "art1": sem nenhum dos dois, no "Art. 1º" (ver _ART1 e _TITULO);
    - "nenhum": sem começo; o documento fica sem texto.
    Se o começo aparece mais de uma vez, `ultimo` diz qual usar: o último nos
    pareceres (o texto final vem por último), o primeiro em projeto e MP.
    `inicios` limita os marcadores de começo procurados (os nomes de
    INICIOS); sem ele, valem todos. O avulso do Senado de uma MP traz o
    texto aprovado ("decreta") antes da MP original, e para ele só vale
    "medida_provisoria".

    Fim (`fim`), o primeiro destes depois do começo:
    - um marcador de assinatura ou de fim de texto (FINS): "Sala da
      Comissão/das Sessões", "Câmara dos Deputados, em 16 de", "Brasília, 21
      de", "Senado Federal, em", título "Justificação", "Exposição de
      Motivos", "Plenário, em", data em branco "em de de 2011", "Relator" no
      fim da linha, "Deputado Federal PT/MS";
    - "vigor": se a cláusula "Esta Lei entra em vigor..." vem antes do
      marcador, o texto termina nela (a não ser que venha logo depois um
      artigo de revogação: aí vale o marcador);
    - sem marcador e sem cláusula de vigência: "nenhum", vai até o fim.
    Anexos (tabelas que vêm depois da assinatura) ficam de fora.

    Depois do recorte saem as linhas de ruído (limpar_linhas) e os trechos
    com nome de parlamentar espalhados em mais de uma linha (TRECHOS_RUIDO).
    """
    import re as _re
    plano = _plano(texto)
    achados = []
    for nome, p in INICIOS.items():
        if inicios is not None and nome not in inicios:
            continue
        achados += [(m.start(), m.end(), nome) for m in _re.finditer(p, plano)]
    if achados:
        achados.sort()
        _, comeco, inicio = achados[-1] if ultimo else achados[0]
    else:
        base = 0
        if ultimo:
            titulos = list(_re.finditer(_TITULO, plano))
            depois = [t for t in titulos if _re.search(_ART1, plano[t.end():])]
            if depois:
                base = depois[-1].end()
        m = _re.search(_ART1, plano[base:])
        if not m:
            return dict(texto_normativo=None, inicio="nenhum", fim=None, n_inicios=0, linhas_tiradas=0)
        comeco, inicio = base + m.start(), "art1"
    resto = plano[comeco:]
    fins = [(m.start(), nome) for nome, p in FINS.items() if (m := _re.search(p, resto))]
    if m := _re.search(_JUSTIFICACAO, texto[comeco:]):
        fins.append((m.start(), "justificacao"))
    pos, fim = min(fins) if fins else (len(resto), "nenhum")
    vigor = _fim_por_vigor(resto, pos)
    if vigor is not None and (fim == "nenhum" or vigor < pos):
        # a cláusula de vigência fecha o texto antes do marcador: o que
        # sobra entre os dois são anexos, tabelas ou lixo. O fim continua
        # com o nome do marcador quando a diferença é pequena (até 300
        # caracteres: só a data e a assinatura).
        pos, fim = vigor, ("vigor" if fim == "nenhum" or pos - vigor > 300 else fim)
    trecho = texto[comeco:comeco + pos]
    for p in TRECHOS_RUIDO:
        trecho = _re.sub(p, "", trecho, flags=_re.IGNORECASE)
    trecho, tiradas = limpar_linhas(trecho)
    return dict(texto_normativo=trecho.strip(), inicio=inicio, fim=fim,
                n_inicios=max(len(achados), 1), linhas_tiradas=tiradas)


# ---------------------------------------------------------------------------
# Etapa 5, passo 5.1: tratamento do texto normativo para os modelos (D36)
#
# Duas versões de cada texto, as duas a partir do `texto_normativo` (2.5):
# - texto_limpo (para os embeddings e para as medidas de estrutura): só
#   desfaz o que a conversão do PDF estragou. Desfaz a hifenização de fim de
#   linha (desfazer_hifen, abaixo) e troca quebras de linha por espaço. Mantém
#   maiúsculas, acentos, números e stopwords: os modelos de embeddings foram
#   treinados com texto natural.
# - texto_tfidf (para o TF-IDF): o texto_limpo em minúsculas, sem acentos,
#   sem números e sem stopwords (dados/manuais/stopwords_pt.txt), só com
#   palavras de 2 letras ou mais, separadas por espaço. O TF-IDF depois só
#   divide por espaço, sem tratar nada de novo.
# Sem radicalização (stemming): em português os radicalizadores juntam
# palavras de sentido diferente, e o corte de termos raros do TF-IDF já
# reduz a dispersão.
# ---------------------------------------------------------------------------


# Hífen no fim da linha: o hífen pode ser de hifenização ("contri-\nbuição") ou da
# própria palavra ("técnico-\nadministrativo", "aplica-\nse", "VI-\ncondição").
# Decisão por frequência no próprio corpus (desfazer_hifen), como no método por
# dicionário de frequências de Corraya (2018, Univ. de Freiburg): junta só se a forma
# junta for mais frequente que a forma com hífen. Grupo 1 = palavra antes do hífen
# (pode ter hífens internos: "respeitar-\nse-á"), grupo 2 = letras depois.
LETRA = "A-Za-zÀ-ÿ"
RE_HIFEN_QUEBRA = re.compile(rf"([{LETRA}]+(?:-[{LETRA}]+)*)-[ \t]*\n[ \t]*([{LETRA}]+)")
RE_PALAVRA_COM_HIFEN = re.compile(rf"[{LETRA}]+(?:-[{LETRA}]+)*")
RE_QUEBRA = re.compile(r"[ \t]*\n[ \t\n]*")
RE_ESPACOS = re.compile(r"[ \t]{2,}")
# Número para a contagem: qualquer sequência com dígito ("8.112", "1o", "R$ 2.890.000,00" conta 1).
RE_NUMERO = re.compile(r"\S*\d\S*")
RE_PALAVRA = re.compile(r"[a-z]+")


def sem_acento(texto: str) -> str:
    """Tira acentos e cedilha (NFKD sem as marcas combinantes); "º" vira "o"."""
    return "".join(c for c in unicodedata.normalize("NFKD", texto) if not unicodedata.combining(c))


def ler_stopwords(caminho: Path) -> frozenset[str]:
    """Lista de stopwords, uma por linha (# = comentário), sem acento como o texto."""
    linhas = caminho.read_text(encoding="utf-8").splitlines()
    return frozenset(sem_acento(l.strip().lower()) for l in linhas if l.strip() and not l.startswith("#"))


def vocabulario_hifen(textos) -> Counter:
    """Frequência (em minúsculas) de cada palavra do corpus, com ou sem hífen interno.

    As ocorrências partidas por hífen no fim da linha ficam fora da contagem: o que
    decide cada caso é como a palavra aparece inteira no resto do corpus.
    """
    voc = Counter()
    for texto in textos:
        voc.update(w.lower() for w in RE_PALAVRA_COM_HIFEN.findall(RE_HIFEN_QUEBRA.sub(" ", texto)))
    return voc


def decidir_hifen(esq: str, dir_: str, voc: Counter) -> bool:
    """True = juntar ("contri" + "buição"); False = manter o hífen ("técnico-administrativo").

    Só junta quando (1) a quebra é entre letras minúsculas, como na hifenização de
    uma palavra no meio (exclui "VI-", "Decreto-Lei", siglas e itens de lista), e
    (2) a forma junta aparece mais vezes no corpus que a forma com hífen. Empate ou
    nenhuma das duas no corpus = mantém o hífen: na conferência de 03/11 esses casos
    eram compostos, ênclises e lixo de OCR, não palavras partidas.
    """
    if not (esq[-1].islower() and dir_[0].islower()):
        return False
    return voc[(esq + dir_).lower()] > voc[f"{esq}-{dir_}".lower()]


def desfazer_hifen(texto: str, voc: Counter) -> tuple[str, int, int]:
    """Resolve cada hífen de fim de linha (decidir_hifen). Devolve (texto, juntados, mantidos)."""
    n = {"junta": 0, "mantem": 0}

    def troca(m: re.Match) -> str:
        esq, dir_ = m.group(1), m.group(2)
        if decidir_hifen(esq, dir_, voc):
            n["junta"] += 1
            return esq + dir_
        n["mantem"] += 1
        return f"{esq}-{dir_}"

    texto = RE_HIFEN_QUEBRA.sub(troca, texto)
    return texto, n["junta"], n["mantem"]


def texto_limpo(texto: str, voc: Counter) -> tuple[str, dict]:
    """Desfaz a hifenização de fim de linha e troca quebras de linha por espaço. Devolve (texto, contagens).

    `voc` = vocabulario_hifen() de todo o corpus da P1.
    """
    texto, juntados, mantidos = desfazer_hifen(texto, voc)
    texto, n_quebras = RE_QUEBRA.subn(" ", texto)
    texto = RE_ESPACOS.sub(" ", texto).strip()
    return texto, {"hifens_juntados": juntados, "hifens_mantidos": mantidos, "quebras_trocadas": n_quebras}


def texto_tfidf(limpo: str, stopwords: frozenset[str]) -> tuple[str, dict]:
    """Minúsculas, sem acento, sem números e sem stopwords; palavras de 2+ letras. Devolve (texto, contagens).

    As palavras são as sequências de letras a-z depois de tirar acentos; números
    e pontuação viram separadores. A ordem das palavras é mantida (bigramas).
    """
    n_numeros = len(RE_NUMERO.findall(limpo))
    palavras = RE_PALAVRA.findall(sem_acento(limpo.lower()))
    curtas = sum(len(p) < 2 for p in palavras)
    palavras = [p for p in palavras if len(p) >= 2]
    ficam = [p for p in palavras if p not in stopwords]
    return " ".join(ficam), {"numeros_tirados": n_numeros, "letras_soltas_tiradas": curtas,
                             "stopwords_tiradas": len(palavras) - len(ficam), "palavras_tfidf": len(ficam)}


# ---------------------------------------------------------------------------
# Etapa 5, passo 5.2: medidas de estrutura do texto (D38)
#
# Seis contagens sobre o texto_limpo (5.1), para o bloco "estrutura do texto":
# o quanto o texto é grande e o quanto ele mexe em leis existentes, sem olhar
# o assunto. Servem de representação própria e de controle para ler as outras:
# se TF-IDF ou e5 ganharem só o que a estrutura ganha, o texto diz "é complexo",
# não "trata de algo disputado". Entram no modelo como log(1 + contagem), porque
# as contagens são muito assimétricas (palavras: mediana 486, máximo 117 mil).
# ---------------------------------------------------------------------------

# Dispositivo: "Art." ou "Artigo" com maiúscula seguido de número, que abre um
# artigo do texto ou de uma nova redação citada. As referências no meio da frase
# vêm em minúscula ("o art. 24 da Lei...") e ficam fora (o passo 2.5 conta as duas).
RE_DISPOSITIVO = re.compile(r"\bArt(?:igo)?\.?\s*\d+")
# Norma citada: Lei, Lei Complementar, Decreto-Lei ou Medida Provisória com número;
# conta números distintos (a mesma lei citada várias vezes conta uma).
RE_NORMA_CITADA = re.compile(
    r"\b(?:Lei(?:\s+Complementar)?|Decreto-Lei|Medida\s+Provis[óo]ria)\s+n[º°o\.]*\s*(\d[\d\.]*)", re.I)
# Nova redação: o marcador "(NR)" que fecha cada dispositivo reescrito de outra lei.
RE_NOVA_REDACAO = re.compile(r"\(\s*NR\s*\)")
# Alteração de lei: "passa(m) a vigorar com a(s) seguinte(s) alteração(ões)/redação".
RE_ALTERACAO = re.compile(r"\bpassa(?:m)?\s+a\s+vigorar", re.I)
# Revogação: "revoga-se", "ficam revogados", "(REVOGADO)" etc.
RE_REVOGACAO = re.compile(r"\brevoga(?:m|-se|m-se|dos?|das?)\b", re.I)

ESTRUTURA = ["palavras", "dispositivos", "normas_citadas", "novas_redacoes", "alteracoes", "revogacoes"]


def medidas_estrutura(limpo: str) -> dict:
    """As seis contagens de estrutura de um texto_limpo (ESTRUTURA, na mesma ordem)."""
    return {
        "palavras": len(limpo.split()),
        "dispositivos": len(RE_DISPOSITIVO.findall(limpo)),
        "normas_citadas": len({re.sub(r"\D", "", n) for n in RE_NORMA_CITADA.findall(limpo)}),
        "novas_redacoes": len(RE_NOVA_REDACAO.findall(limpo)),
        "alteracoes": len(RE_ALTERACAO.findall(limpo)),
        "revogacoes": len(RE_REVOGACAO.findall(limpo)),
    }
