"""Passo 1.7: marca as votações nominais quase unânimes (D13).

Uma votação é quase unânime quando o lado perdedor tem menos de 2,5% dos
votos; 1% fica como variação. Nada é excluído: a marcação permite reportar
os resultados com e sem essas votações, que inflam a acurácia sem dizer
nada do texto.

Lados, como na D27: Sim de um lado, Não + Obstrução do outro; abstenção e
Artigo 17 não contam. Os votos vêm do arquivo por deputado (todos os
deputados, com e sem partido). Nas nominais sem votos por deputado (as
conhecidas só pela descrição, D16), vêm do placar Sim e Não do passo 1.3,
que não separa obstrução.

Colunas novas: votos_sim, votos_contra (Não + Obstrução), minoria_pct
(lado perdedor sobre o total, em %), quase_unanime (< 2,5%) e
quase_unanime_1 (< 1%). Vazias nas simbólicas.

Entradas: dados/processados/votacoes_proposicao.parquet (passo 1.5),
          dados/brutos/votos/votacoesVotos-*.csv (passo 1.1c).
Saída: dados/processados/votacoes_marcadas.parquet

Uso:
    uv run python scripts/dados/07_marcar_unanimes.py
"""

import pandas as pd

from tcc.camara import RAIZ, ler_votos
from tcc.votacoes import GRUPOS

ENTRADA = RAIZ / "dados" / "processados" / "votacoes_proposicao.parquet"
SAIDA = RAIZ / "dados" / "processados" / "votacoes_marcadas.parquet"
ANOS = range(2003, 2026)
CORTE, CORTE_VARIACAO = 2.5, 1.0
NUCLEO_P1 = ["PL", "MPV"]


def main() -> None:
    vot = pd.read_parquet(ENTRADA)
    nom = vot["nominal"]
    partes = []
    for ano in ANOS:
        v = ler_votos(ano, ["idVotacao", "voto"])
        partes.append(v[v["idVotacao"].isin(vot.loc[nom, "id"])])
    v = pd.concat(partes, ignore_index=True)
    lado = v["voto"].map({"Sim": "votos_sim", "Não": "votos_contra", "Obstrução": "votos_contra"})
    t = pd.crosstab(v["idVotacao"], lado)

    vot = vot.join(t, on="id")
    sem = nom & vot["votos_sim"].isna()
    vot.loc[sem, "votos_sim"] = vot.loc[sem, "sim"]
    vot.loc[sem, "votos_contra"] = vot.loc[sem, "nao"]
    total = vot["votos_sim"] + vot["votos_contra"]
    vot["minoria_pct"] = (100 * vot[["votos_sim", "votos_contra"]].min(axis=1) / total).where(nom & (total > 0))
    vot["quase_unanime"] = (vot["minoria_pct"] < CORTE).where(vot["minoria_pct"].notna())
    vot["quase_unanime_1"] = (vot["minoria_pct"] < CORTE_VARIACAO).where(vot["minoria_pct"].notna())
    vot.to_parquet(SAIDA, index=False)

    pd.set_option("display.width", 200)
    n = vot[nom]
    print(f"Nominais: {nom.sum()}; votos do arquivo por deputado: {nom.sum() - sem.sum()}; "
          f"do placar do 1.3: {sem.sum()}; sem votos Sim/Não: {n['minoria_pct'].isna().sum()}")

    def resumo(df, por):
        g = df.groupby(por, observed=True)
        return pd.DataFrame({
            "nominais": g.size(),
            f"quase unânimes (<{CORTE}%)": g["quase_unanime"].sum().astype(int),
            "%": (100 * g["quase_unanime"].mean()).round(1),
            f"<{CORTE_VARIACAO}%": g["quase_unanime_1"].sum().astype(int),
            "% ": (100 * g["quase_unanime_1"].mean()).round(1),
        })

    print("\n== por grupo")
    print(resumo(n, "grupo").reindex(GRUPOS).to_string())
    nucleo = n[(n["grupo"] == "texto_principal") & n["sigla"].isin(NUCLEO_P1)]
    print("\n== texto principal do núcleo (PL e MPV), por sigla")
    print(resumo(nucleo, "sigla").to_string())
    print("\n== texto principal do núcleo, por período")
    print(resumo(nucleo, nucleo["ano"].astype(int).ge(2015).map({False: "2003–2014", True: "2015–2025"})).to_string())
    print("\n== distribuição do lado perdedor no núcleo (% dos votos)")
    faixas = pd.cut(nucleo["minoria_pct"], [-0.01, 0, 1, 2.5, 5, 10, 25, 50.01],
                    labels=["0", "0–1", "1–2,5", "2,5–5", "5–10", "10–25", "25–50"])
    print(faixas.value_counts().sort_index().to_string())
    print(f"\nSalvo em {SAIDA.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
