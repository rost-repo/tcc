"""Passo 4.2: divisão treino/validação/teste por janela crescente (D33, revista em 02/11).

Grava o ano_grupo de cada votação da P1 (ano da primeira votação da
proposição) e mostra, para cada ano de teste, quantas votações, nominais e
pares da P2 caem no ajuste (anos anteriores) e no teste, e quantas entram
na validação interna que escolhe os hiperparâmetros. A regra está em
src/tcc/divisao.py.

Entrada: dados/processados/p1_votacoes.parquet, p2_pares.parquet (1.9).
Saída: dados/processados/p1_divisao.parquet (id, proposicao_id, ano, ano_grupo).

Uso:
    uv run python scripts/modelos/20_divisao.py
"""

import pandas as pd

from tcc.camara import RAIZ
from tcc.divisao import ano_grupo, dobras, validacao_interna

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
    for t, aj, te in dobras(p1["ano_grupo"]):
        linha = {"ano_teste": t}
        for nome, m in [("ajuste", aj), ("teste", te)]:
            linha[f"{nome}_votacoes"] = int(m.sum())
            linha[f"{nome}_nominais"] = int(p1.loc[m, "nominal"].sum())
            linha[f"{nome}_pares"] = int(pares["ano_grupo"].isin(set(p1.loc[m, "ano_grupo"])).sum())
        vals = validacao_interna(p1["ano_grupo"], t)
        validados = pd.concat([va for _, _, va in vals], axis=1).any(axis=1)
        linha["validacao_anos"] = f"{vals[0][0]}-{vals[-1][0]}"
        linha["validacao_votacoes"] = int(validados.sum())
        linha["validacao_nominais"] = int(p1.loc[validados, "nominal"].sum())
        linhas.append(linha)
    pd.set_option("display.width", 250)
    print("\n== dobras (ajuste = 2015 até o ano antes do teste; validação interna em janela crescente nesses anos)")
    print(pd.DataFrame(linhas).to_string(index=False))
    teste = p1["ano_grupo"].between(2019, 2025)
    print(f"\nTeste somado: {teste.sum()} votações, {int(p1.loc[teste, 'nominal'].sum())} nominais")
    print(f"Salvo em {SAIDA.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
