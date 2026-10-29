"""Passo 1.2: inventário dos arquivos de votações, sem filtrar nada.

Para cada ano de 2003 a 2025, mede:
- total de votações e ids repetidos;
- votações do Plenário (siglaOrgao == "PLEN");
- votações do Plenário com orientação de bancada, com proposição vinculada
  e com votos nominais (votosSim + votosNao > 0);
- votações do Plenário com orientação mas sem votos nominais;
- orientações do Plenário por valor (Sim, Não, Obstrução, Liberado, vazio...).

Também confere se as colunas de cada tipo de arquivo são iguais em todos os anos.

Saídas:
    dados/processados/inventario_por_ano.csv
    dados/processados/inventario_orientacoes.csv

Uso:
    uv run python scripts/dados/02_inventario.py
"""

import pandas as pd

from tcc.camara import RAIZ, TIPOS, ler_anual

ANOS = range(2003, 2026)
SAIDA = RAIZ / "dados" / "processados"


def numero(serie: pd.Series) -> pd.Series:
    """Converte uma coluna de texto em número; vazio vira 0."""
    return pd.to_numeric(serie.replace("", "0"), errors="raise")


def main() -> None:
    colunas_ref: dict[str, list[str]] = {}
    divergencias = []
    linhas = []
    orientacoes_por_ano = []

    for ano in ANOS:
        dados = {tipo: ler_anual(tipo, ano) for tipo in TIPOS}

        for tipo, df in dados.items():
            cols = list(df.columns)
            if tipo not in colunas_ref:
                colunas_ref[tipo] = cols
            elif cols != colunas_ref[tipo]:
                divergencias.append((tipo, ano, cols))

        vot = dados["votacoes"]
        ori = dados["votacoesOrientacoes"]
        prop = dados["votacoesProposicoes"]

        plen = vot[vot["siglaOrgao"] == "PLEN"]
        ids_plen = set(plen["id"])
        ids_com_orientacao = set(ori["idVotacao"])
        ids_com_proposicao = set(
            prop.loc[~prop["proposicao_id"].isin(["", "0"]), "idVotacao"]
        )
        nominal = (numero(plen["votosSim"]) + numero(plen["votosNao"])) > 0
        ids_nominais = set(plen.loc[nominal, "id"])

        linhas.append(
            {
                "ano": ano,
                "votacoes": len(vot),
                "ids_repetidos": int(vot["id"].duplicated().sum()),
                "plenario": len(ids_plen),
                "plen_com_orientacao": len(ids_plen & ids_com_orientacao),
                "plen_com_proposicao": len(ids_plen & ids_com_proposicao),
                "plen_nominais": len(ids_nominais),
                "plen_nominais_com_orientacao": len(ids_nominais & ids_com_orientacao),
                "plen_orientacao_sem_votos_nominais": len(
                    (ids_plen - ids_nominais) & ids_com_orientacao
                ),
            }
        )

        ori_plen = ori[ori["idVotacao"].isin(ids_plen)]
        contagem = ori_plen["orientacao"].replace("", "(vazio)").value_counts()
        orientacoes_por_ano.append(contagem.rename(ano))

    por_ano = pd.DataFrame(linhas)
    por_orientacao = (
        pd.DataFrame(orientacoes_por_ano).fillna(0).astype(int).rename_axis("ano")
    )

    SAIDA.mkdir(parents=True, exist_ok=True)
    por_ano.to_csv(SAIDA / "inventario_por_ano.csv", index=False)
    por_orientacao.to_csv(SAIDA / "inventario_orientacoes.csv")

    pd.set_option("display.width", 200)
    print("Votações por ano\n")
    print(por_ano.to_string(index=False))
    print("\nOrientações no Plenário por valor\n")
    print(por_orientacao.to_string())
    print("\nColunas diferentes entre anos:", "nenhuma" if not divergencias else "")
    for tipo, ano, cols in divergencias:
        print(f"  {tipo}-{ano}: {cols}")


if __name__ == "__main__":
    main()
