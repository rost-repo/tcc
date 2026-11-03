"""Passo 4.3b: intervalos de confiança dos baselines da P1 por bootstrap.

Lê as previsões de teste já salvas pelo 21_baseline_p1.py (os dois
critérios do C) e, sem treinar nada, reamostra proposições dentro de cada
ano de teste (src/tcc/bootstrap.py: 2.000 repetições, semente 0, pareado).

Para cada baseline: AUROC média por ano, Brier e ganho sobre o constante
(1 − Brier ÷ Brier do constante na mesma reamostra), com intervalo de 95%.
Comparações (diferença A − B na mesma reamostra; no Brier, negativo = A
melhor):
- cada baseline com ajuste contra o constante;
- metadados + relator contra metadados, em cada critério;
- C por AUROC contra C por Brier, em cada regressão.
`frac_a_melhor` = fração das repetições em que A foi melhor que B.

Entradas: dados/processados/p1_baseline_previsoes_{brier,auroc}.parquet,
          p1_votacoes.parquet (proposição de cada votação).
Saídas: dados/processados/p1_baseline_bootstrap_modelos.csv e
        dados/processados/p1_baseline_bootstrap_comparacoes.csv.

Uso:
    uv run python scripts/modelos/21b_bootstrap_baseline_p1.py
"""

import numpy as np
import pandas as pd

from tcc.bootstrap import N_REPETICOES, intervalo, medir, reamostrar
from tcc.camara import RAIZ

PROC = RAIZ / "dados" / "processados"
SAIDA_MOD = PROC / "p1_baseline_bootstrap_modelos.csv"
SAIDA_CMP = PROC / "p1_baseline_bootstrap_comparacoes.csv"
REGRESSOES = ["meta_sem_taxa", "meta_relator"]
SEM_C = ["constante", "taxa_recente"]  # iguais nos dois critérios
METRICAS = ["auroc_media_ano", "brier", "ganho"]


def carregar() -> pd.DataFrame:
    """Uma linha por votação de teste, uma coluna de previsão por baseline (e critério do C)."""
    largas = []
    for criterio in ["brier", "auroc"]:
        prev = pd.read_parquet(PROC / f"p1_baseline_previsoes_{criterio}.parquet")
        modelos = SEM_C + REGRESSOES if criterio == "brier" else REGRESSOES
        prev = prev[prev["modelo"].isin(modelos)].copy()
        prev["coluna"] = np.where(prev["modelo"].isin(SEM_C), prev["modelo"], prev["modelo"] + "|" + criterio)
        largas.append(prev.pivot(index=["id", "ano_teste", "nominal"], columns="coluna", values="p"))
    larga = pd.concat(largas, axis=1)
    assert not larga.isna().any().any(), "as previsões dos dois critérios não cobrem as mesmas votações"
    larga = larga.reset_index()
    prop = pd.read_parquet(PROC / "p1_votacoes.parquet")[["id", "proposicao_id"]]
    larga = larga.merge(prop.assign(proposicao_id=prop["proposicao_id"].astype(str)), on="id", how="left")
    assert larga["proposicao_id"].notna().all()
    return larga


def com_ganho(t: dict, modelos: list[str]) -> dict:
    for m in modelos:
        t[(m, "ganho")] = 1 - t[(m, "brier")] / t[("constante", "brier")]
    return t


def main() -> None:
    d = carregar()
    modelos = SEM_C + [f"{m}|{c}" for m in REGRESSOES for c in ["brier", "auroc"]]
    y, ano, grupo = d["nominal"].to_numpy(int), d["ano_teste"].to_numpy(), d["proposicao_id"].to_numpy()
    prev = {m: d[m].to_numpy() for m in modelos}
    print(f"Teste: {len(d)} votações, {y.sum()} nominais, {d['proposicao_id'].nunique()} proposições; "
          f"{N_REPETICOES} repetições")

    ponto = com_ganho(medir(y, prev, ano), modelos)
    reps = reamostrar(y, prev, ano, grupo)
    for m in modelos:
        reps[(m, "ganho")] = 1 - reps[(m, "brier")] / reps[("constante", "brier")]

    linhas = []
    for m in modelos:
        for met in METRICAS:
            lo, hi = intervalo(reps[(m, met)])
            linhas.append({"modelo": m, "metrica": met, "valor": ponto[(m, met)], "ic_inf": lo, "ic_sup": hi})
    tab_mod = pd.DataFrame(linhas)

    pares = [(m, "constante") for m in modelos if m != "constante"]
    pares += [(f"meta_relator|{c}", f"meta_sem_taxa|{c}") for c in ["brier", "auroc"]]
    pares += [(f"{m}|auroc", f"{m}|brier") for m in REGRESSOES]
    linhas = []
    for a, b in pares:
        for met in METRICAS:
            if b == "constante" and met == "ganho":
                continue  # ganho do constante sobre ele mesmo é zero
            dif = reps[(a, met)] - reps[(b, met)]
            melhor = dif < 0 if met == "brier" else dif > 0
            lo, hi = intervalo(dif)
            linhas.append({"a": a, "b": b, "metrica": met, "diferenca": ponto[(a, met)] - ponto[(b, met)],
                           "ic_inf": lo, "ic_sup": hi, "frac_a_melhor": float(np.mean(melhor))})
    tab_cmp = pd.DataFrame(linhas)

    pd.set_option("display.width", 200)
    pd.set_option("display.float_format", "{:.3f}".format)
    print("\n== Cada baseline (intervalo de 95%)")
    print(tab_mod.to_string(index=False))
    print("\n== Comparações (A − B; no Brier, negativo = A melhor)")
    print(tab_cmp.to_string(index=False))
    tab_mod.to_csv(SAIDA_MOD, index=False)
    tab_cmp.to_csv(SAIDA_CMP, index=False)
    print(f"\nSalvo em {SAIDA_MOD.relative_to(RAIZ)} e {SAIDA_CMP.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
