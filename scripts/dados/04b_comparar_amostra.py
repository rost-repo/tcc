"""Passo 1.4b: compara a classificação manual da amostra com a das regras.

Lê a planilha preenchida pelo Rafael (dados/manuais/amostra_tipo.csv,
coluna classe_manual) e os estratos do sorteio, e mede o erro da regra de
tipo VERSÃO 1 (D21).

- Por classe da regra: em quantas a classe manual é a mesma (precisão).
- Para o texto principal, que define o universo da P1 e da P2: precisão
  (das que a regra chama de texto principal, quantas são) e sensibilidade
  estimada (dos textos principais de verdade, quantos a regra pega). A
  sensibilidade usa os pesos do sorteio, porque a amostra tem mais texto
  principal do que a base.

A classe da regra é recalculada com a versão atual (a regra pode ter sido
corrigida depois do sorteio); o estrato do sorteio só entra nos pesos.
Também compara por grupo (texto_principal, merito_outro, nao_merito).

Classes válidas em classe_manual: as mesmas da regra (CLASSES_V1 em
src/tcc/votacoes.py). Linhas sem classe_manual são ignoradas.

Uso:
    uv run python scripts/dados/04b_comparar_amostra.py
"""

import pandas as pd

from tcc.camara import RAIZ
from tcc.votacoes import CLASSES_V1, agrupar, classificar_v1

AMOSTRA = RAIZ / "dados" / "manuais" / "amostra_tipo.csv"
ESTRATOS = RAIZ / "dados" / "manuais" / "amostra_tipo_estratos.csv"
ALVO = "texto_principal"


def main() -> None:
    a = pd.read_csv(AMOSTRA, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    e = pd.read_csv(ESTRATOS, dtype={"id": str})
    a = a.merge(e, on="id")
    a["classe_manual"] = a["classe_manual"].str.strip().str.lower()
    a = a[a["classe_manual"] != ""]
    invalidas = sorted(set(a["classe_manual"]) - set(CLASSES_V1))
    if invalidas:
        raise SystemExit(f"Classes manuais inválidas: {invalidas}. Válidas: {CLASSES_V1}")

    a["regra"] = classificar_v1(a["descricao"])
    a["acerto"] = a["classe_manual"] == a["regra"]
    pd.set_option("display.width", 200)
    print(f"Conferidas: {len(a)}")
    print("\n== precisão por classe da regra")
    print(a.groupby("regra").agg(conferidas=("acerto", "size"), acertos=("acerto", "sum")).to_string())
    print("\n== regra (linhas) × manual (colunas)")
    print(pd.crosstab(a["regra"], a["classe_manual"]).to_string())

    print("\n== por grupo: regra (linhas) × manual (colunas)")
    print(pd.crosstab(agrupar(a["regra"]), agrupar(a["classe_manual"])).to_string())

    regra_tp = a["regra"] == ALVO
    manual_tp = a["classe_manual"] == ALVO
    precisao = (regra_tp & manual_tp).sum() / regra_tp.sum()
    vp = (a["peso"] * (regra_tp & manual_tp)).sum()
    fn = (a["peso"] * (~regra_tp & manual_tp)).sum()
    print(f"\n== texto principal")
    print(f"Precisão: {precisao:.1%} ({(regra_tp & manual_tp).sum()} de {regra_tp.sum()})")
    print(f"Sensibilidade estimada: {vp / (vp + fn):.1%} "
          f"(textos principais fora da classe da regra na amostra: {(~regra_tp & manual_tp).sum()})")
    erros = a[~a["acerto"]][["id", "regra", "classe_manual", "descricao", "observacao"]]
    if len(erros):
        print("\n== discordâncias")
        print(erros.to_string(index=False, max_colwidth=90))


if __name__ == "__main__":
    main()
