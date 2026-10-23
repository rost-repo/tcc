"""Classificação das votações do Plenário.

VERSÃO 0, NÃO VALIDADA: as regras de tipo abaixo são uma primeira
aproximação feita olhando os padrões mais frequentes da descrição. A versão
usada no TCC sai do passo 1.4, depois da conferência manual de uma amostra.
"""

from __future__ import annotations

import re

import pandas as pd

# Objeto principal de uma votação de texto principal.
_ALVO = (
    r"(projeto de lei|projeto de decreto legislativo|projeto de resolução"
    r"|medida provisória|proposta de emenda|substitutivo(?! do senado)"
    r"|subemenda substitutiva|emenda aglutinativa substitutiva)"
)
_TEXTO_PRINCIPAL = re.compile(
    r"^(aprovad[oa]s?|rejeitad[oa]s?)(,? em (primeiro|1º|1°) turno,?)? (a|o) " + _ALVO
)
_SEGUNDO_TURNO = re.compile(r"segundo turno|2º turno|2° turno")
_DO_SENADO = re.compile(r"do senado")
_URGENCIA = re.compile(r"^aprovad[oa].*urg[eê]ncia")
_REGIME_APENSADO = re.compile(r"^alteração do regime de tramitação desta proposição")
_PLACAR_NA_DESCRICAO = re.compile(r"sim:\s*\d", re.IGNORECASE)


def classificar_v0(descricao: pd.Series) -> pd.Series:
    """Tipo da votação pela descrição (versão 0).

    Categorias: texto_principal, pec_2turno, senado, urgencia, outro.
    """
    d = descricao.str.lower().str.strip()
    tipo = pd.Series("outro", index=descricao.index)
    principal = d.str.match(_TEXTO_PRINCIPAL)
    segundo = d.str.contains(_SEGUNDO_TURNO)
    senado = d.str.contains(_DO_SENADO)
    tipo[principal & ~segundo & ~senado] = "texto_principal"
    tipo[principal & segundo] = "pec_2turno"
    tipo[principal & senado & ~segundo] = "senado"
    tipo[d.str.match(_URGENCIA) | d.str.match(_REGIME_APENSADO)] = "urgencia"
    return tipo


def marcar_nominal(votacoes: pd.DataFrame) -> pd.DataFrame:
    """Marca votações nominais (decisão D16).

    Nominal quando há votos nos campos votosSim/votosNao ou, na falta deles,
    placar escrito na descrição. A coluna origem_nominal diz qual dos dois.
    """
    sim = pd.to_numeric(votacoes["votosSim"].replace("", "0"))
    nao = pd.to_numeric(votacoes["votosNao"].replace("", "0"))
    pelos_campos = (sim + nao) > 0
    pela_descricao = ~pelos_campos & votacoes["descricao"].str.contains(_PLACAR_NA_DESCRICAO)
    origem = pd.Series("nenhuma", index=votacoes.index)
    origem[pelos_campos] = "campos"
    origem[pela_descricao] = "descricao"
    return votacoes.assign(nominal=pelos_campos | pela_descricao, origem_nominal=origem)


def placar(votacoes: pd.DataFrame) -> pd.DataFrame:
    """Sim, Não e Outros de cada votação (precisa de origem_nominal, D16).

    Vêm dos campos votosSim, votosNao e votosOutros. Nas nominais só pela
    descrição, são lidos do texto ("Sim: 254; Não: 31; ...; Total: 288");
    quando "Não" não aparece, conta como zero, e Outros = Total - Sim - Não.
    """
    num = lambda c: pd.to_numeric(votacoes[c].replace("", "0"))
    sim, nao, outros = num("votosSim"), num("votosNao"), num("votosOutros")
    desc = votacoes["origem_nominal"] == "descricao"
    d_sim = votacoes["descricao"].str.extract(r"(?i)sim:\s*(\d+)")[0]
    d_nao = votacoes["descricao"].str.extract(r"(?i)n[ãa]o:\s*(\d+)")[0]
    d_tot = votacoes["descricao"].str.extract(r"(?i)total:\s*(\d+)")[0]
    sim = sim.where(~desc, pd.to_numeric(d_sim).fillna(0))
    nao = nao.where(~desc, pd.to_numeric(d_nao).fillna(0))
    outros = outros.where(~desc, (pd.to_numeric(d_tot) - sim - nao).fillna(0))
    return votacoes.assign(sim=sim.astype(int), nao=nao.astype(int), outros=outros.astype(int))


# --- VERSÃO 1 (passo 1.4): regras ampliadas, a validar numa amostra ---

CLASSES_V1 = [
    "texto_principal", "pec_2turno", "senado", "urgencia", "requerimento", "preliminar_mp",
    "destaque_emenda", "redacao_final", "recurso", "outro",
]
# Inclui as grafias erradas que aparecem nas descrições ("Submenda",
# "Subemeda", "Substittutivo", "Projeto de Le") e "projeto"/"PL" sozinhos.
_ALVO_V1 = (
    r"(projeto\b|pl[pv]?\b|medida provisória|proposta de emenda|substit+utivo"
    r"|sub(?:emenda|emeda|menda) substitutiva|emenda aglutinativa substitutiva|emenda substitutiva)"
)
_TEXTO_PRINCIPAL_V1 = re.compile(
    r"^(?:aprovad[oa]s?|rejeitad[oa]s?)(?:,? por unanimidade,?)?(?:,? em (?:primeiro|1º|1°) turno,?)?"
    r" (?:(?:a|o|este|esta) )?" + _ALVO_V1
)
# Subemenda substitutiva a uma emenda muda só aquela emenda, não o texto todo.
_SUBEMENDA_PARCIAL_V1 = re.compile(r"sub(?:emenda|emeda|menda) substitutiva.{0,80}? [àa] emenda")
# Também o "Projeto de Lei de Conversão nº 6, de 2004, do Senado Federal" (ou
# "adotado pelo Senado Federal"): a versão do PLV alterada pelo Senado, que
# volta à Câmara, como um substitutivo do Senado (12 votações de MP, 2003–2015).
_SENADO_V1 = re.compile(
    r"(?:substitutivo|emendas?)(?: de redação)?(?: oferecid[oa]s? pelo)? (?:do|ao) senado"
    r"|projeto de lei de convers[aã]o n[^,]{0,12},? de \d{4},? (?:do|adotado pelo) senado"
)
_REQUERIMENTO_V1 = re.compile(
    r"requerimento|\breq\b|destaques? de prefer[eê]ncia|admissibilidade dos destaques"
)
_PRELIMINAR_V1 = re.compile(r"aprecia[cç][aã]o preliminar|pressupostos constitucionais|preliminarmente")
_DESTAQUE_V1 = re.compile(
    r"emenda|destaque|destacad|dtq|destque|detaque|mantid[oa]s?|suprimid[oa]s?|subemenda|submenda"
    r"|dispositivo|express[aã]o|artigo|par[aá]grafo|inciso"
    r"|^(?:aprovad|rejeitad)[oa]s? (?:o art\.? ?\d|a (?:supress[aã]o|substitui[cç][aã]o|inclus[aã]o))"
)


def classificar_v1(descricao: pd.Series) -> pd.Series:
    """Tipo da votação pela descrição (versão 1, a validar no passo 1.4).

    A ordem das regras importa: cada regra só vale para o que as anteriores
    não pegaram. Preliminar de MP vem antes de urgência porque cita
    "relevância e urgência". "Alteração do regime de tramitação" não diz qual
    requerimento foi aprovado, então fica em requerimento, não em urgência.
    Redação final, preliminares, urgência e requerimento vêm antes porque a descrição delas pode citar o projeto ("requerimento de
    urgência para o Projeto de Lei..."); emendas e destaques vêm depois do
    texto principal porque "emenda aglutinativa substitutiva" é texto
    principal. Emenda de redação conta como redação final (só forma).
    Destaque de preferência e admissibilidade de destaques são pedidos sobre
    a ordem da votação, então ficam em requerimento.
    """
    d = descricao.str.lower().str.strip().str.replace(r"\s+", " ", regex=True)
    tipo = pd.Series("outro", index=descricao.index)
    regras = [
        ("redacao_final", d.str.contains(r"reda[cç][aã]o final|emendas? de reda[cç][aã]o")),
        ("preliminar_mp", d.str.contains(_PRELIMINAR_V1)),
        ("urgencia", d.str.match(_URGENCIA) | d.str.match(r"^rejeitad[oa].*urg[eê]ncia") | d.str.contains(r"requerimento de urg[eê]ncia")),
        ("requerimento", d.str.contains(_REQUERIMENTO_V1)),
        ("recurso", d.str.contains(r"\brecurso")),
        ("pec_2turno", d.str.contains(_SEGUNDO_TURNO)),
        ("senado", d.str.contains(_SENADO_V1)),
        ("texto_principal", d.str.match(_TEXTO_PRINCIPAL_V1) & ~d.str.contains(_SUBEMENDA_PARCIAL_V1)),
        ("destaque_emenda", d.str.contains(_DESTAQUE_V1)),
    ]
    livre = pd.Series(True, index=descricao.index)
    for nome, regra in regras:
        tipo[livre & regra] = nome
        livre &= ~regra
    return tipo


# Grupos usados na análise (passo 1.4): só importa texto principal (rótulo
# da P1), outro mérito (rótulo de robustez, D26) e não mérito.
GRUPOS = ["texto_principal", "merito_outro", "nao_merito"]
GRUPO_DA_CLASSE = {
    "texto_principal": "texto_principal",
    "pec_2turno": "merito_outro", "senado": "merito_outro", "destaque_emenda": "merito_outro",
    "urgencia": "nao_merito", "requerimento": "nao_merito", "preliminar_mp": "nao_merito",
    "redacao_final": "nao_merito", "recurso": "nao_merito", "outro": "nao_merito",
}


def agrupar(classe: pd.Series) -> pd.Series:
    """Grupo de análise de cada classe da versão 1."""
    return classe.astype(str).map(GRUPO_DA_CLASSE)
