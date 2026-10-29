"""Passo 2.3b: baixa do Senado o texto das MPs cujo inteiro teor na Câmara
não é a MP.

Em 7 MPs votadas como texto original (objeto "mpv"), o "inteiro teor" da
Câmara não traz a MP: em 5 (2007) é só a Mensagem do Presidente, em uma
(MPV 323/2006) é a transcrição do parecer oral, e em outra (MPV 211/2004) é
um projeto de decreto legislativo sem relação com ela. A Câmara não tem
outra cópia digital do texto.

Quando a MP passa ao Senado, ele publica o "Avulso inicial da matéria": um
PDF (escaneado) com o texto aprovado pela Câmara, a MP original, a
Mensagem, a Exposição de Motivos, as emendas e a tramitação. Este script o
baixa pela API de dados abertos do Senado.

Quais documentos: os de objeto "mpv" cujo texto extraído (2.4b) não tem a
fórmula da MP original, "adota a seguinte Medida Provisória" (o mesmo
marcador do 2.5).

Para cada um:
1. procura a matéria no Senado pela sigla, número e ano da MP (ficha da
   Câmara, dados/brutos/api/proposicoes/):
   /dadosabertos/materia/pesquisa/lista.json?sigla=MPV&numero=N&ano=A
2. lista os documentos da matéria:
   /dadosabertos/processo/documento.json?codigoMateria=C
   e escolhe o de tipo AVULSO_INICIAL com identificação "Avulso inicial da
   matéria";
3. baixa o PDF para dados/brutos/pdf_senado/{documento_id}.pdf.

As respostas da API ficam em dados/brutos/api/senado/; tudo é registrado
com SHA-256 em dados/registro_downloads.csv. Pula o que já existe.

Entradas: p1_documento.parquet (2.2c), texto_paginas.parquet (2.4b).
Saída: dados/processados/p1_documento_senado.parquet (documento_id, sigla,
       numero, ano, codigo_materia, url_avulso).

Uso:
    uv run python scripts/dados/14b_baixar_senado.py
"""

import json
import re

import pandas as pd

from tcc.camara import RAIZ
from tcc.coleta import baixar, registrar
from tcc.texto import INICIOS, _plano

PROC = RAIZ / "dados" / "processados"
API = RAIZ / "dados" / "brutos" / "api"
PDF_SENADO = RAIZ / "dados" / "brutos" / "pdf_senado"
REGISTRO = RAIZ / "dados" / "registro_downloads.csv"
SENADO = "https://legis.senado.leg.br/dadosabertos"


def obter_json(url: str, arquivo) -> object:
    if not arquivo.exists():
        baixar(url, arquivo)
        registrar(REGISTRO, arquivo, url, RAIZ)
    return json.loads(arquivo.read_text(encoding="utf-8"))


def sem_texto_da_mp() -> list[str]:
    """Documentos de objeto mpv sem a fórmula "adota a seguinte Medida Provisória"."""
    doc = pd.read_parquet(PROC / "p1_documento.parquet")
    mpv = set(doc.loc[doc["objeto_votado"] == "mpv", "documento_id"].dropna())
    pag = pd.read_parquet(PROC / "texto_paginas.parquet")
    pag = pag[pag["documento_id"].isin(mpv)].sort_values(["documento_id", "pagina"])
    texto = pag.groupby("documento_id")["texto"].apply("\n".join)
    return sorted(i for i, t in texto.items() if not re.search(INICIOS["medida_provisoria"], _plano(t)))


def main() -> None:
    ids = sem_texto_da_mp()
    print(f"MPs (objeto mpv) cujo documento da Câmara não tem a MP: {len(ids)}", flush=True)
    linhas = []
    for i in ids:
        ficha = json.loads((API / "proposicoes" / f"{i}.json").read_text(encoding="utf-8"))
        ficha = ficha.get("dados", ficha)
        sigla, numero, ano = ficha["siglaTipo"], ficha["numero"], ficha["ano"]
        busca = obter_json(f"{SENADO}/materia/pesquisa/lista.json?sigla={sigla}&numero={numero}&ano={ano}",
                           API / "senado" / f"materia_{sigla}_{numero}_{ano}.json")
        materias = busca["PesquisaBasicaMateria"].get("Materias", {}).get("Materia", [])
        materias = materias if isinstance(materias, list) else [materias]
        if len(materias) != 1:
            print(f"  {i} {sigla} {numero}/{ano}: {len(materias)} matérias no Senado; fica sem", flush=True)
            continue
        codigo = materias[0]["Codigo"]
        docs = obter_json(f"{SENADO}/processo/documento.json?codigoMateria={codigo}",
                          API / "senado" / f"documentos_{codigo}.json")
        avulsos = [d for d in docs if d.get("siglaTipo") == "AVULSO_INICIAL"
                   and d.get("identificacao") == "Avulso inicial da matéria"]
        if len(avulsos) != 1:
            print(f"  {i} {sigla} {numero}/{ano}: {len(avulsos)} avulsos iniciais; fica sem", flush=True)
            continue
        url = avulsos[0]["urlDocumento"]
        arquivo = PDF_SENADO / f"{i}.pdf"
        if not arquivo.exists():
            baixar(url, arquivo, timeout=120)
            registrar(REGISTRO, arquivo, url, RAIZ)
        with arquivo.open("rb") as f:
            assert f.read(4) == b"%PDF", f"{arquivo} não é PDF"
        linhas.append(dict(documento_id=i, sigla=sigla, numero=numero, ano=ano,
                           codigo_materia=codigo, url_avulso=url))
        print(f"  {i} {sigla} {numero}/{ano}: matéria {codigo}, {arquivo.stat().st_size / 2**20:.1f} MB", flush=True)
    pd.DataFrame(linhas).to_parquet(PROC / "p1_documento_senado.parquet", index=False)
    print(f"Fim. Avulsos: {len(linhas)} de {len(ids)}")


if __name__ == "__main__":
    main()
