"""Passo 2.4b: extrai o texto de cada PDF, com OCR nas páginas sem texto bom.

Para cada documento votado com PDF (2.3), página por página:
- página "boa" no 2.4a: fica o texto digital do PDF (PyMuPDF);
- página "vazia" (escaneada) ou "ilegivel" (fonte com codificação quebrada,
  OCR ruim): a página é transformada em imagem a DPI pontos por polegada e
  passa pelo OCR do Tesseract em português, pelo PyMuPDF.

O modelo de português do Tesseract (tessdata_fast, versão 4.1.0) é baixado
para dados/brutos/tessdata/por.traineddata na primeira vez, com registro e
SHA-256, para que a versão do modelo que gerou o texto fique fixada.

Cada documento é gravado num arquivo próprio,
dados/processados/texto_paginas/{documento_id}.parquet (documento_id, pagina,
texto, fonte = digital ou ocr, caracteres, palavras, parte_validas, classe),
assim o script pode ser interrompido e rodado de novo: pula os documentos já
gravados. No fim, junta tudo em dados/processados/texto_paginas.parquet.

TAREFAS documentos são processados ao mesmo tempo (processos separados: o
OCR usa o processador, não espera a rede).

Entradas: p1_documento.parquet (2.2c), pdf_paginas.parquet (2.4a),
          dados/brutos/pdf/ (2.3).

Uso:
    uv run python scripts/dados/16_extrair_texto.py
"""

import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd
import pymupdf

from tcc.camara import RAIZ
from tcc.coleta import baixar, registrar
from tcc.texto import qualidade_pagina

PROC = RAIZ / "dados" / "processados"
PDF = RAIZ / "dados" / "brutos" / "pdf"
TESSDATA = RAIZ / "dados" / "brutos" / "tessdata"
URL_MODELO = "https://github.com/tesseract-ocr/tessdata_fast/raw/4.1.0/por.traineddata"
REGISTRO = RAIZ / "dados" / "registro_downloads.csv"
SAIDA = PROC / "texto_paginas"
TAREFAS = 4
DPI = 300


def extrair(documento_id: str, paginas_ocr: list[int]) -> tuple[str, int, int]:
    """Extrai um documento e grava o parquet dele; devolve (id, páginas, páginas com OCR)."""
    linhas = []
    ocr = set(paginas_ocr)
    with pymupdf.open(PDF / f"{documento_id}.pdf") as pdf:
        for p, pagina in enumerate(pdf, 1):
            if p in ocr:
                tp = pagina.get_textpage_ocr(language="por", dpi=DPI, full=True, tessdata=str(TESSDATA))
                texto, fonte = pagina.get_text(textpage=tp), "ocr"
            else:
                texto, fonte = pagina.get_text(), "digital"
            linhas.append(dict(documento_id=documento_id, pagina=p, texto=texto, fonte=fonte,
                               **qualidade_pagina(texto)))
    pd.DataFrame(linhas).to_parquet(SAIDA / f"{documento_id}.parquet", index=False)
    return documento_id, len(linhas), len(ocr)


def main() -> None:
    modelo = TESSDATA / "por.traineddata"
    if not modelo.exists():
        baixar(URL_MODELO, modelo)
        registrar(REGISTRO, modelo, URL_MODELO, RAIZ)
        print(f"modelo baixado: {modelo.relative_to(RAIZ)}", flush=True)
    SAIDA.mkdir(parents=True, exist_ok=True)

    pag = pd.read_parquet(PROC / "pdf_paginas.parquet")
    ids = set(pd.read_parquet(PROC / "p1_documento.parquet")["documento_id"].dropna())
    pag = pag[pag["documento_id"].isin(ids)]
    ocr = pag[pag["classe"] != "boa"].groupby("documento_id")["pagina"].apply(list).to_dict()
    todos = sorted(pag["documento_id"].unique())
    faltam = [i for i in todos if not (SAIDA / f"{i}.parquet").exists()]
    total_ocr = sum(len(ocr.get(i, [])) for i in faltam)
    print(f"Documentos: {len(todos)}; já extraídos: {len(todos) - len(faltam)}; "
          f"a extrair: {len(faltam)} ({total_ocr} páginas com OCR)", flush=True)

    inicio, feitos, paginas_ocr = time.time(), 0, 0
    with ProcessPoolExecutor(max_workers=TAREFAS) as ex:
        futuros = [ex.submit(extrair, i, ocr.get(i, [])) for i in faltam]
        for fut in as_completed(futuros):
            try:
                _, _, n_ocr = fut.result()
            except Exception as erro:
                print(f"  erro: {erro}", flush=True)
                continue
            feitos += 1
            paginas_ocr += n_ocr
            if feitos % 25 == 0 or feitos == len(faltam):
                seg = time.time() - inicio
                resta = seg / max(paginas_ocr, 1) * (total_ocr - paginas_ocr) / 60
                print(f"  {feitos}/{len(faltam)} documentos · {paginas_ocr}/{total_ocr} páginas com OCR · "
                      f"faltam ~{resta:.0f} min", flush=True)

    # só os documentos votados atuais: a pasta pode guardar documentos de
    # votações que saíram da P1 numa rodada anterior
    arquivos = [SAIDA / f"{i}.parquet" for i in todos if (SAIDA / f"{i}.parquet").exists()]
    tudo = pd.concat([pd.read_parquet(a) for a in arquivos], ignore_index=True)
    tudo.to_parquet(PROC / "texto_paginas.parquet", index=False)
    print(f"\nFim. {len(arquivos)} documentos, {len(tudo)} páginas em texto_paginas.parquet")
    print(pd.crosstab(tudo["fonte"], tudo["classe"], margins=True).to_string())


if __name__ == "__main__":
    main()
