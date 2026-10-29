"""Passo 2.4a: mede a qualidade do texto que sai de cada PDF, sem extrair nada
ainda para o corpus.

Para cada página dos PDFs baixados no 2.3 (só os documentos votados),
extrai o texto com PyMuPDF e classifica a página (qualidade_pagina em
src/tcc/texto.py):

    vazia     menos de 50 caracteres: imagem sem camada de texto
    ilegivel  menos de 40% de palavras válidas: OCR ruim ou fonte com
              codificação quebrada
    boa       o resto

Cada documento recebe uma classe pela parte de páginas boas: texto (80% ou
mais), sem_texto (nenhuma página boa) ou parcial (entre as duas).

A medida é feita sem as linhas de cabeçalho, rodapé e assinatura eletrônica
(limpar_linhas, passo 2.5): há PDFs escaneados em que cada página tem só o
rodapé "Assinado eletronicamente..." como texto digital, e sem isso essas
páginas passariam por "boas" e ficariam sem OCR (achado na validação do
2.5, documento 2452837).

O objetivo é decidir se o corpus precisa de OCR, e para quais documentos.

Entradas: p1_documento.parquet (2.2c), p1_votacoes.parquet (1.9),
          dados/brutos/pdf/ (2.3).
Saídas: dados/processados/pdf_paginas.parquet (documento_id, pagina,
        caracteres, palavras, parte_validas, classe) e
        dados/processados/pdf_documentos.parquet (documento_id, paginas,
        boas, vazias, ilegiveis, classe_doc).

Uso:
    uv run python scripts/dados/15_medir_pdfs.py
"""

import pandas as pd
import pymupdf

from tcc.camara import RAIZ
from tcc.texto import limpar_linhas, qualidade_pagina

PROC = RAIZ / "dados" / "processados"
PDF = RAIZ / "dados" / "brutos" / "pdf"


def classe_doc(boas: int, paginas: int) -> str:
    if boas == 0:
        return "sem_texto"
    return "texto" if boas / paginas >= 0.8 else "parcial"


def main() -> None:
    doc = pd.read_parquet(PROC / "p1_documento.parquet").merge(
        pd.read_parquet(PROC / "p1_votacoes.parquet")[["id", "periodo", "nominal"]], on="id")
    ids = sorted(i for i in doc["documento_id"].dropna().unique() if (PDF / f"{i}.pdf").exists())
    print(f"PDFs a medir: {len(ids)}", flush=True)

    linhas = []
    for n, i in enumerate(ids, 1):
        with pymupdf.open(PDF / f"{i}.pdf") as pdf:
            for p, pagina in enumerate(pdf, 1):
                # mede sem o rodapé de assinatura eletrônica e o cabeçalho:
                # há páginas escaneadas em que o único texto digital é esse
                # rodapé, e elas precisam de OCR
                texto, _ = limpar_linhas(pagina.get_text())
                linhas.append(dict(documento_id=i, pagina=p, **qualidade_pagina(texto)))
        if n % 250 == 0:
            print(f"  {n}/{len(ids)}", flush=True)
    pag = pd.DataFrame(linhas)
    pag.to_parquet(PROC / "pdf_paginas.parquet", index=False)

    docs = pag.groupby("documento_id").agg(
        paginas=("pagina", "size"),
        boas=("classe", lambda c: (c == "boa").sum()),
        vazias=("classe", lambda c: (c == "vazia").sum()),
        ilegiveis=("classe", lambda c: (c == "ilegivel").sum()),
    ).reset_index()
    docs["classe_doc"] = [classe_doc(b, p) for b, p in zip(docs["boas"], docs["paginas"])]
    docs.to_parquet(PROC / "pdf_documentos.parquet", index=False)

    pd.set_option("display.width", 200)
    print(f"\nPáginas: {len(pag)}")
    print(pag["classe"].value_counts().to_string(), "\n")
    print("Documentos por classe:")
    print(docs["classe_doc"].value_counts().to_string(), "\n")
    v = doc.merge(docs[["documento_id", "classe_doc"]], on="documento_id", how="inner")
    print("Votações por classe do documento, período × nominal:")
    print(pd.crosstab(v["classe_doc"], [v["periodo"], v["nominal"]], margins=True), "\n")
    print("Votações por classe do documento e objeto (período principal):")
    print(pd.crosstab(v.loc[v["periodo"] == "principal", "objeto_votado"],
                      v.loc[v["periodo"] == "principal", "classe_doc"], margins=True))


if __name__ == "__main__":
    main()
