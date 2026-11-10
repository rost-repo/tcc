"""Passo 4.1b: tamanho da base do governo na Câmara na data de cada votação da P1 (D35).

Variável do baseline da P1 (etapa 4) que mira o nível de disputa da época,
não a ordem entre votações: governo com base pequena tende a enfrentar mais
disputa em plenário. Medida só com informação anterior à votação.

Regra:
- Deputados em exercício na data d = os que votaram em alguma votação
  nominal do Plenário da mesma legislatura nos JANELA dias até a última
  votação nominal antes de d (estritamente antes), cada um com o partido
  do seu último voto, levado à linhagem na data d (D31). A janela evita
  depender de quem estava presente numa única sessão; ancorar na última
  votação cobre os recessos e os meses de eleição sem votação nominal.
- Começo de legislatura, antes da primeira votação nominal dela: vale a
  bancada eleita, medida pelos deputados que votaram nos primeiros JANELA
  dias da legislatura (o resultado da eleição é público desde outubro).
  Coluna origem = anterior ou bancada_eleita.
- Base na data d = partidos da base do governo nesse dia
  (base_governo.parquet, passo 1.8: ministro filiado ou partido do vice).
- base_cadeiras = deputados de partidos da base / deputados em exercício
  (sem partido conta no denominador e nunca na base).

Entradas: dados/processados/p1_votacoes.parquet (1.9),
          dados/processados/votacoes_plenario.parquet (1.3),
          dados/brutos/votos/ (1.1c), dados/processados/base_governo.parquet (1.8).
Saída: dados/processados/p1_base_cadeiras.parquet (id, data, deputados,
       deputados_base, base_cadeiras, origem).

Uso:
    uv run python scripts/dados/19b_tamanho_base.py
"""

import pandas as pd

from tcc.camara import RAIZ, ler_votos
from tcc.partidos import SEM_PARTIDO, linhagem_na_data
from tcc.periodos import governo

PROC = RAIZ / "dados" / "processados"
SAIDA = PROC / "p1_base_cadeiras.parquet"
JANELA = pd.Timedelta(days=90)
ANOS = range(2002, 2026)


def votos_plenario() -> pd.DataFrame:
    """Um voto por linha: deputado, partido e data da votação nominal do Plenário."""
    plen = pd.read_parquet(PROC / "votacoes_plenario.parquet")[["id", "data"]]
    partes = []
    for ano in ANOS:
        try:
            v = ler_votos(ano, ["idVotacao", "deputado_id", "deputado_siglaPartido", "deputado_idLegislatura"])
        except FileNotFoundError:
            continue
        partes.append(v.merge(plen, left_on="idVotacao", right_on="id"))
    v = pd.concat(partes)
    v["data"] = pd.to_datetime(v["data"])
    v["legislatura"] = v["deputado_idLegislatura"].astype(int)
    # Descarta os poucos votos cuja legislatura não bate com a data da votação
    # (ex.: 46 votos de uma votação de 2019 registrados com a legislatura 57).
    v = v[v["data"].map(legislatura) == v["legislatura"]]
    return v[["deputado_id", "deputado_siglaPartido", "data", "legislatura"]].sort_values("data")


def legislatura(d: pd.Timestamp) -> int:
    """Número da legislatura na data (a 52ª começa em 01/02/2003; cada uma dura 4 anos)."""
    ano = d.year if (d.month, d.day) >= (2, 1) else d.year - 1
    return 52 + (ano - 2003) // 4


def main() -> None:
    p1 = pd.read_parquet(PROC / "p1_votacoes.parquet")[["id", "data"]]
    p1["data"] = pd.to_datetime(p1["data"])
    base = pd.read_parquet(PROC / "base_governo.parquet")
    votos = votos_plenario()

    linhas = []
    for d in sorted(p1["data"].unique()):
        d = pd.Timestamp(d)
        leg = votos[votos["legislatura"] == legislatura(d)]
        antes = leg[leg["data"] < d]
        if len(antes):
            fim, origem = antes["data"].max(), "anterior"
            janela = antes[antes["data"] >= fim - JANELA]
        else:
            inicio, origem = leg["data"].min(), "bancada_eleita"
            janela = leg[leg["data"] <= inicio + JANELA]
        janela = janela.drop_duplicates("deputado_id", keep="last")
        dia = d.strftime("%Y-%m-%d")
        partidos = [linhagem_na_data(p, dia) for p in janela["deputado_siglaPartido"]]
        na_base = set(base.loc[(base["inicio"] <= dia) & (dia < base["fim"]), "partido"])
        n_base = sum(p in na_base and p != SEM_PARTIDO for p in partidos)
        linhas.append({"data": d, "deputados": len(partidos), "deputados_base": n_base, "origem": origem})
    t = pd.DataFrame(linhas)
    t["base_cadeiras"] = t["deputados_base"] / t["deputados"]
    saida = p1.merge(t, on="data", how="left")
    saida.to_parquet(SAIDA, index=False)

    pd.set_option("display.width", 200)
    pd.set_option("display.float_format", "{:.3f}".format)
    print(f"Votações da P1: {len(saida)}; datas: {len(t)}")
    print(f"Datas com menos de 400 deputados na janela: {(t['deputados'] < 400).sum()}")
    print(f"Votações pela bancada eleita (antes da 1ª nominal da legislatura): {(saida['origem'] == 'bancada_eleita').sum()}")
    print(t.sort_values("deputados").head(5).to_string(index=False))
    saida["governo"] = governo(saida["data"]).astype(str)
    saida["ano"] = saida["data"].dt.year
    print("\n== fração da Câmara na base, por ano (média nas votações da P1)")
    print(saida.groupby("ano")[["deputados", "base_cadeiras"]].agg(["mean", "min", "max"]).to_string())
    print(f"\nSalvo em {SAIDA.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
