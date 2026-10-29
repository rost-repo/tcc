"""Passo 2.6: monta o corpus da P1 e mede a cobertura final da etapa 2.

Junta, para cada votação da P1 (p1_votacoes.parquet, 1.9), o objeto votado
(2.1), o documento (2.2c) e o texto normativo dele (2.5), e diz por que a
votação ficou sem texto quando ficou:

    sem_candidato   nenhum documento com a sigla do objeto (2.2c)
    sem_link        documento sem urlInteiroTeor na ficha (2.2c)
    nao_pdf         link devolve página vazia, não PDF (2.3)
    sem_inicio      PDF sem o começo do texto da lei (2.5)

Nenhuma votação sai do corpus: as sem texto ficam com `tem_texto` falso.

Votações da mesma proposição (31 proposições têm mais de uma votação de
texto principal) ficam todas; `grupo` = proposicao_id serve para que, na
modelagem, votações da mesma proposição nunca fiquem uma no treino e outra
no teste. `texto_repetido` marca as votações cujo documento também é o de
outra votação.

Entradas: p1_votacoes, p1_objeto, p1_documento, texto_normativo (parquet).
Saída: dados/processados/corpus_p1.parquet.

Uso:
    uv run python scripts/dados/18_corpus.py
"""

from pathlib import Path

import pandas as pd

from tcc.camara import RAIZ

PROC = RAIZ / "dados" / "processados"
NAO_PDF = RAIZ / "dados" / "brutos" / "pdf" / "nao_pdf"


def main() -> None:
    p1 = pd.read_parquet(PROC / "p1_votacoes.parquet")
    doc = pd.read_parquet(PROC / "p1_documento.parquet")
    norm = pd.read_parquet(PROC / "texto_normativo.parquet").drop(columns="objeto_votado")
    c = p1.merge(doc, on="id").merge(norm, on="documento_id", how="left")

    nao_pdf = {a.stem for a in NAO_PDF.glob("*.bin")}
    sem_link = c["como"].ne("sem_candidato") & c["url_inteiro_teor"].fillna("").eq("")
    c["motivo_sem_texto"] = None
    c.loc[c["inicio"].eq("nenhum"), "motivo_sem_texto"] = "sem_inicio"
    c.loc[c["documento_id"].isin(nao_pdf), "motivo_sem_texto"] = "nao_pdf"
    c.loc[sem_link, "motivo_sem_texto"] = "sem_link"
    c.loc[c["como"].eq("sem_candidato"), "motivo_sem_texto"] = "sem_candidato"
    c["tem_texto"] = c["motivo_sem_texto"].isna() & c["texto_normativo"].notna()
    c["grupo"] = c["proposicao_id"]
    rep = c["documento_id"].notna() & c.duplicated("documento_id", keep=False)
    c["texto_repetido"] = rep
    c.to_parquet(PROC / "corpus_p1.parquet", index=False)

    pd.set_option("display.width", 200)
    print(f"Votações da P1: {len(c)}; com texto: {int(c['tem_texto'].sum())} ({c['tem_texto'].mean():.1%})\n")
    print("Funil (votações):")
    etapas = [("P1", len(c)),
              ("com documento identificado (2.2)", int(c["como"].ne("sem_candidato").sum())),
              ("com link (2.2)", int((c["como"].ne("sem_candidato") & ~sem_link).sum())),
              ("com PDF (2.3)", int((c["motivo_sem_texto"].isna() | c["motivo_sem_texto"].eq("sem_inicio")).sum())),
              ("com texto normativo (2.5)", int(c["tem_texto"].sum()))]
    for nome, n in etapas:
        print(f"  {nome:36s} {n:5d}")
    print("\nSem texto, por motivo e período:")
    print(pd.crosstab(c["motivo_sem_texto"], c["periodo"], margins=True), "\n")
    print("Cobertura por período × nominal (%):")
    print((pd.crosstab(c["periodo"], c["nominal"], values=c["tem_texto"], aggfunc="mean") * 100).round(1), "\n")
    print("Cobertura por objeto e período (%):")
    print((pd.crosstab(c["objeto_votado"], c["periodo"], values=c["tem_texto"], aggfunc="mean") * 100).round(1), "\n")
    print("Cobertura por ano (%):")
    print((c.groupby("ano")["tem_texto"].mean() * 100).round(1).to_string(), "\n")
    multi = c.groupby("grupo").filter(lambda g: len(g) > 1)
    print(f"Proposições com mais de uma votação: {multi['grupo'].nunique()} ({len(multi)} votações); "
          f"votações com documento repetido: {int(c['texto_repetido'].sum())}")


if __name__ == "__main__":
    main()
