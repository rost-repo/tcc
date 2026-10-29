"""Passo 2.1: qual documento foi votado em cada votação da P1.

Aplica a regra `objeto_votado` (src/tcc/texto.py) à descrição de cada
votação de texto principal do núcleo (PL e MPV) e grava o objeto votado.
Nada é baixado: só a descrição, que já está em p1_votacoes.parquet.

O objeto diz onde procurar o texto no passo 2.2: o próprio projeto ou a MP
(inteiro teor da proposição), o PLV, o substitutivo de comissão ou de
relator, ou uma emenda/subemenda de Plenário.

Impressos: contagem por objeto, por objeto × período × nominal, objeto por
sigla (PL/MPV) e as descrições que caíram em "outro", para conferência.

Entrada: dados/processados/p1_votacoes.parquet (1.9).
Saída: dados/processados/p1_objeto.parquet (id, objeto_votado).

Uso:
    uv run python scripts/dados/10_objeto_votado.py
"""

import pandas as pd

from tcc.camara import RAIZ
from tcc.texto import OBJETOS, objeto_votado

P1 = RAIZ / "dados" / "processados" / "p1_votacoes.parquet"
SAIDA = RAIZ / "dados" / "processados" / "p1_objeto.parquet"


def main() -> None:
    p1 = pd.read_parquet(P1)
    p1["objeto_votado"] = pd.Categorical(objeto_votado(p1["descricao"]), categories=OBJETOS)
    p1[["id", "objeto_votado"]].to_parquet(SAIDA, index=False)

    pd.set_option("display.width", 200, "display.max_rows", 200, "display.max_colwidth", 160)
    print(f"Votações da P1: {len(p1)}\n")
    print("Objeto votado:")
    print(p1["objeto_votado"].value_counts().reindex(OBJETOS).to_string(), "\n")
    print("Objeto × sigla:")
    print(pd.crosstab(p1["objeto_votado"], p1["sigla"], margins=True), "\n")
    print("Objeto × período × nominal:")
    print(pd.crosstab(p1["objeto_votado"], [p1["periodo"], p1["nominal"]], margins=True), "\n")
    outros = p1.loc[p1["objeto_votado"] == "outro", ["id", "descricao"]]
    print(f"Descrições em 'outro' ({len(outros)}):")
    print(outros.to_string(index=False))


if __name__ == "__main__":
    main()
