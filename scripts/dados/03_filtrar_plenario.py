"""Passo 1.3: votações do Plenário, com governo e marcação de nominal.

Fixa o universo de trabalho (D5: só Plenário). Mantém todo o período baixado,
2003–2025: o período principal da P1 é 2015–2025 (D17), mas 2003–2014 fica
para a análise secundária, então o recorte por período é feito na hora de
usar, pela coluna `ano`.

Nominal não é filtro, é marcação (D9): as simbólicas ficam, porque são o
universo da P1. Nominal = votos nos campos ou placar na descrição (D16),
com a origem em `origem_nominal`. O placar (Sim, Não, Outros) vem dos campos
ou, nas nominais só pela descrição, do texto.

Também guarda `abertura` (ultimaAberturaVotacao_descricao): o que foi
posto em votação ("Votação do art. 6º do PL ..., objeto do destaque ..."),
que completa a descrição do resultado ("Mantido o texto.") no passo 1.4.

O tipo de votação (passo 1.4) e a proposição vinculada (passo 1.5) não
entram aqui.

Entrada: dados/brutos/votacoes (passo 1).
Saída: dados/processados/votacoes_plenario.parquet

Uso:
    uv run python scripts/dados/03_filtrar_plenario.py
"""

import pandas as pd

from tcc.camara import RAIZ, ler_anual
from tcc.periodos import governo
from tcc.votacoes import marcar_nominal, placar

ANOS = range(2003, 2026)
SAIDA = RAIZ / "dados" / "processados" / "votacoes_plenario.parquet"
COLUNAS = ["id", "data", "dataHoraRegistro", "ano", "governo", "idEvento", "descricao", "abertura", "aprovacao",
           "nominal", "origem_nominal", "sim", "nao", "outros"]


def main() -> None:
    vot = pd.concat([ler_anual("votacoes", a) for a in ANOS], ignore_index=True)
    total = len(vot)
    vot = vot[vot["siglaOrgao"] == "PLEN"].copy()
    assert vot["id"].is_unique, "id de votação repetido no Plenário"

    vot = placar(marcar_nominal(vot))
    vot["data"] = pd.to_datetime(vot["data"])
    vot["dataHoraRegistro"] = pd.to_datetime(vot["dataHoraRegistro"].replace("", None))
    vot["ano"] = vot["data"].dt.year
    vot["abertura"] = vot["ultimaAberturaVotacao_descricao"].str.strip()
    vot["governo"] = governo(vot["data"])
    vot = vot[COLUNAS].sort_values(["data", "dataHoraRegistro", "id"]).reset_index(drop=True)

    SAIDA.parent.mkdir(parents=True, exist_ok=True)
    vot.to_parquet(SAIDA, index=False)

    pd.set_option("display.width", 200)
    print(f"Votações nos arquivos: {total}; do Plenário: {len(vot)}")
    por_ano = vot.groupby("ano").agg(
        votacoes=("id", "size"),
        nominais=("nominal", "sum"),
        so_pela_descricao=("origem_nominal", lambda s: (s == "descricao").sum()),
    )
    print(por_ano.to_string())
    print(f"\nTotal: {len(vot)} votações, {vot['nominal'].sum()} nominais "
          f"({(vot['origem_nominal'] == 'descricao').sum()} só pela descrição)")
    print(f"Salvo em {SAIDA.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
