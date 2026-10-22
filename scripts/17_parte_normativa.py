"""Passo 2.5: separa a parte normativa (o texto da lei) de cada documento.

Junta as páginas de cada documento (texto_paginas.parquet, 2.4b) e recorta
o texto da lei com `parte_normativa` (src/tcc/texto.py): do "O Congresso
Nacional decreta:" (ou "adota a seguinte Medida Provisória") até a
assinatura, a justificação ou a exposição de motivos. Linhas de cabeçalho e
rodapé dos PDFs (assinatura eletrônica, "Gabinete do Deputado", código de
barras) saem, porque trazem o nome do relator.

Em projeto e MP vale o primeiro início do documento; nos outros objetos
(pareceres com substitutivo, PLV, emendas), o último.

Conferência impressa: quantos documentos têm início e fim, tamanho do texto,
número de artigos e quantos textos ainda citam "deputado", "relator" ou um
partido entre parênteses, que seriam vazamento do autor ou do relator.

Entradas: texto_paginas.parquet (2.4b), p1_documento.parquet (2.2c).
Saída: dados/processados/texto_normativo.parquet (documento_id,
       objeto_votado, texto_normativo, inicio, fim, n_inicios,
       linhas_tiradas, caracteres, artigos).

Uso:
    uv run python scripts/17_parte_normativa.py
"""

import re

import pandas as pd

from tcc.camara import RAIZ
from tcc.texto import normalizar, parte_normativa

PROC = RAIZ / "dados" / "processados"
PRIMEIRO = {"projeto", "mpv"}
VAZAMENTO = {
    "deputado": r"\bdeputad[oa]s?\b|\bdep\.",
    "relator": r"\brelator[a]?\b",
    "partido": r"\((?:pt|psdb|mdb|pmdb|pl|pp|psd|psb|pdt|psol|dem|uniao|republicanos|novo|podemos|pcdob|rede|cidadania|pv|avante|solidariedade|patriota|pros|psc|ptb)\s*[-/]\s*[a-z]{2}\)",
}


def main() -> None:
    pag = pd.read_parquet(PROC / "texto_paginas.parquet").sort_values(["documento_id", "pagina"])
    docs = pag.groupby("documento_id")["texto"].apply("\n".join).reset_index()
    obj = pd.read_parquet(PROC / "p1_documento.parquet").drop_duplicates("documento_id")[["documento_id", "objeto_votado"]]
    docs = docs.merge(obj, on="documento_id")

    linhas = [dict(documento_id=d.documento_id, objeto_votado=d.objeto_votado,
                   **parte_normativa(d.texto, ultimo=d.objeto_votado not in PRIMEIRO))
              for d in docs.itertuples()]
    out = pd.DataFrame(linhas)
    out["caracteres"] = out["texto_normativo"].fillna("").str.len()
    out["artigos"] = out["texto_normativo"].fillna("").str.count(r"(?i)\bart\.?\s*\d")
    out.to_parquet(PROC / "texto_normativo.parquet", index=False)

    pd.set_option("display.width", 200)
    print(f"Documentos: {len(out)}\n")
    print("Início achado, por objeto:")
    print(pd.crosstab(out["objeto_votado"], out["inicio"], margins=True), "\n")
    print("Fim achado, por objeto (só com início):")
    com = out[out["inicio"] != "nenhum"]
    print(pd.crosstab(com["objeto_votado"], com["fim"], margins=True), "\n")
    print("Mais de um início no documento:", int((out["n_inicios"] > 1).sum()))
    print("Tamanho (caracteres) e artigos, com início:")
    print(com[["caracteres", "artigos"]].describe().round(0).to_string(), "\n")
    print("Sem nenhum artigo:", int((com["artigos"] == 0).sum()))
    plano = com["texto_normativo"].map(normalizar)
    print("\nPossível vazamento do autor/relator (documentos):")
    for nome, p in VAZAMENTO.items():
        print(f"  {nome}: {int(plano.str.contains(p, regex=True).sum())}")


if __name__ == "__main__":
    main()
