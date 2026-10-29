"""Passo 2.4c: extrai o texto dos avulsos do Senado (2.3b), com OCR.

Mesma regra do 2.4a e 2.4b para cada página: o texto digital do PDF, sem as
linhas de cabeçalho e rodapé (limpar_linhas), é medido por
qualidade_pagina; se a página não é "boa", passa pelo OCR do Tesseract em
português (mesmo modelo e DPI do 2.4b). Os avulsos são escaneados, então
quase todas as páginas passam pelo OCR.

O texto fica separado do texto dos PDFs da Câmara: o 2.3b escolhe as MPs
olhando o texto da Câmara (texto_paginas.parquet), e o 2.5 decide qual dos
dois usar.

As páginas de um documento passam pelo OCR ao mesmo tempo (TAREFAS
processos). Cada documento é gravado em
dados/processados/texto_paginas_senado/{documento_id}.parquet, e o script
pula os já gravados, então pode ser interrompido e rodado de novo.

Entradas: p1_documento_senado.parquet (2.3b), dados/brutos/pdf_senado/.
Saída: dados/processados/texto_paginas_senado.parquet (mesmas colunas de
       texto_paginas.parquet).

Uso:
    uv run python scripts/dados/16b_extrair_senado.py
"""

import time
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
import pymupdf

from tcc.camara import RAIZ
from tcc.texto import limpar_linhas, qualidade_pagina

PROC = RAIZ / "dados" / "processados"
PDF_SENADO = RAIZ / "dados" / "brutos" / "pdf_senado"
TESSDATA = RAIZ / "dados" / "brutos" / "tessdata"
SAIDA = PROC / "texto_paginas_senado"
TAREFAS = 4
DPI = 300


def extrair_pagina(documento_id: str, p: int) -> dict:
    with pymupdf.open(PDF_SENADO / f"{documento_id}.pdf") as pdf:
        pagina = pdf[p - 1]
        texto, fonte = pagina.get_text(), "digital"
        if qualidade_pagina(limpar_linhas(texto)[0])["classe"] != "boa":
            tp = pagina.get_textpage_ocr(language="por", dpi=DPI, full=True, tessdata=str(TESSDATA))
            texto, fonte = pagina.get_text(textpage=tp), "ocr"
    return dict(documento_id=documento_id, pagina=p, texto=texto, fonte=fonte, **qualidade_pagina(texto))


def main() -> None:
    SAIDA.mkdir(parents=True, exist_ok=True)
    ids = list(pd.read_parquet(PROC / "p1_documento_senado.parquet")["documento_id"])
    faltam = [i for i in ids if not (SAIDA / f"{i}.parquet").exists()]
    print(f"Avulsos: {len(ids)}; a extrair: {len(faltam)}", flush=True)
    with ProcessPoolExecutor(max_workers=TAREFAS) as ex:
        for i in faltam:
            inicio = time.time()
            with pymupdf.open(PDF_SENADO / f"{i}.pdf") as pdf:
                n = len(pdf)
            linhas = list(ex.map(extrair_pagina, [i] * n, range(1, n + 1)))
            pd.DataFrame(linhas).to_parquet(SAIDA / f"{i}.parquet", index=False)
            n_ocr = sum(l["fonte"] == "ocr" for l in linhas)
            print(f"  {i}: {n} páginas, {n_ocr} com OCR, {time.time() - inicio:.0f} s", flush=True)

    tudo = pd.concat([pd.read_parquet(SAIDA / f"{i}.parquet") for i in ids], ignore_index=True)
    tudo.to_parquet(PROC / "texto_paginas_senado.parquet", index=False)
    print(f"\nFim. {len(ids)} documentos, {len(tudo)} páginas em texto_paginas_senado.parquet")
    print(pd.crosstab(tudo["fonte"], tudo["classe"], margins=True).to_string())


if __name__ == "__main__":
    main()
