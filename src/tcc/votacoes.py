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
