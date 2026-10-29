"""Passo 4.2: divisão treino/validação/teste por janela crescente (D33).

Grava o ano_grupo de cada votação da P1 (ano da primeira votação da
proposição) e mostra, para cada ano de teste, quantas votações, nominais e
pares da P2 caem em treino, validação e teste. A regra está em
src/tcc/divisao.py.

Entrada: dados/processados/p1_votacoes.parquet, p2_pares.parquet (1.9).
Saída: dados/processados/p1_divisao.parquet (id, proposicao_id, ano, ano_grupo).

Uso:
    uv run python scripts/modelos/20_divisao.py
"""

import pandas as pd

from tcc.camara import RAIZ
from tcc.divisao import ano_grupo, dobras

P1 = RAIZ / "dados" / "processados" / "p1_votacoes.parquet"
P2 = RAIZ / "dados" / "processados" / "p2_pares.parquet"
SAIDA = RAIZ / "dados" / "processados" / "p1_divisao.parquet"


def main() -> None:
    p1 = pd.read_parquet(P1)
    p1["ano_grupo"] = ano_grupo(p1)
    p1[["id", "proposicao_id", "ano", "ano_grupo"]].to_parquet(SAIDA, index=False)

    mudou = p1["ano_grupo"] != p1["ano"]
    print(f"Votações da P1: {len(p1)}; em ano_grupo diferente do ano da votação: {mudou.sum()}")
    print(pd.crosstab(p1.loc[mudou, "ano"], p1.loc[mudou, "ano_grupo"]).to_string())

    pares = pd.read_parquet(P2)[["id"]].merge(p1[["id", "ano_grupo"]], on="id")
    linhas = []
    for t, tr, va, te in dobras(p1["ano_grupo"]):
        linha = {"ano_teste": t}
        for nome, m in [("treino", tr), ("validacao", va), ("teste", te)]:
            anos = set(p1.loc[m, "ano_grupo"])
            linha[f"{nome}_votacoes"] = int(m.sum())
            linha[f"{nome}_nominais"] = int(p1.loc[m, "nominal"].sum())
            linha[f"{nome}_pares"] = int(pares["ano_grupo"].isin(anos).sum())
        linhas.append(linha)
    pd.set_option("display.width", 200)
    print("\n== dobras (treino = 2015 até dois anos antes; validação = ano anterior)")
    print(pd.DataFrame(linhas).to_string(index=False))
    teste = p1["ano_grupo"].between(2019, 2025)
    print(f"\nTeste somado: {teste.sum()} votações, {int(p1.loc[teste, 'nominal'].sum())} nominais")
    print(f"Salvo em {SAIDA.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
