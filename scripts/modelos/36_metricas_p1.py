"""Métricas finais da P1, nos dois rótulos (texto principal e mérito), a partir das previsões salvas.

Não treina nada: lê as previsões de teste (2019 a 2025, C pela AUROC) dos passos 5.5 e 5.6
(26 e 27, com e sem --rotulo merito) e calcula, para as variantes que vão para o trabalho:

Ordenação (com IC 95% do bootstrap pareado por proposição, src/tcc/bootstrap.py):
- AUROC média por ano e ganho sobre os metadados do mesmo rótulo (métrica principal, D37);
- AUPRC média por ano (precisão média dentro de cada ano) e ganho sobre os metadados.
  Ao acaso, a AUPRC vale a taxa de disputadas do ano.
Calibração:
- Brier e ganho no Brier sobre os metadados (1 − Brier/Brier dos metadados), com IC;
- referência: Brier de um chute constante que acerta a taxa de disputadas do teste,
  taxa × (1 − taxa). Ele sabe a taxa do teste, então é uma régua otimista.
Classe (pontuais, sem IC), em três regras de limiar:
- fracao_treino (principal): limiar por posição. Em cada ano de teste T, marca como
  disputadas as votações mais prováveis do ano, na proporção de disputadas dos anos de
  treino (2015 a T − 1, pelo ano_grupo, no mesmo rótulo). Não usa nada do teste e não
  degenera quando a taxa muda entre anos.
- fracao_real (referência): a mesma regra com a proporção real do ano de teste. Usa a
  taxa do teste; mede "quais" separado de "quantas" (R-precision: precisão = revocação).
- limiar_validacao: o limiar de probabilidade escolhido na validação interna (maior F1),
  o dos passos 4.3 e 5.5. Fica para mostrar que degenera no teste temporal.
  Métricas: F1 da classe disputada, F1 macro, MCC, precisão, revocação, acurácia,
  acurácia balanceada e fração marcada.

Recortes: teste somado (com IC) e por governo (Bolsonaro 2019–2022, Lula III 2023–2025;
pontuais).

Saída: dados/processados/p1_metricas_finais.csv (formato longo: rotulo, recorte, variante,
metrica, regra, valor, ic_inf, ic_sup).

Uso:
    uv run python scripts/modelos/36_metricas_p1.py
"""

import numpy as np
import pandas as pd

from tcc.bootstrap import intervalo, medir, reamostrar
from tcc.camara import RAIZ
from tcc.metricas import marcar_topk, metricas_classe

PROC = RAIZ / "dados" / "processados"
META = "baseline|-|-|meta"
VARIANTES = [META, "baseline|-|-|meta_tema",
             "estrutura|texto|unico|meta", "tfidf|texto|unico|meta", "e5|texto|unico|meta",
             "estrutura|texto|so_texto|-", "tfidf|texto|so_texto|-", "e5|texto|so_texto|-",
             "estrutura|texto|unico|meta_tema", "tfidf|texto|unico|meta_tema", "e5|texto|unico|meta_tema",
             "tfidf+estrutura|texto|unico|meta", "ft|texto|so_texto|-",
             # ementa no lugar do texto integral (comparação da fundamentação, nos dois rótulos)
             "tfidf|ementa|unico|meta", "e5|ementa|unico|meta",
             "tfidf|ementa|so_texto|-", "e5|ementa|so_texto|-", "ft|ementa|so_texto|-",
             # empilhamento temporal (só existe no rótulo texto principal; no mérito é ignorado)
             "estrutura|texto|empilhado|meta", "tfidf|texto|empilhado|meta",
             "e5|texto|empilhado|meta", "ft|texto|empilhado|meta"]
ROTULOS = {"texto principal": ("", "nominal"), "mérito": ("_merito", "merito_nominal_mesmo_dia")}
RECORTES = {"Teste 2019–2025": range(2019, 2026), "Bolsonaro": range(2019, 2023), "Lula III": range(2023, 2026)}


def carregar(sufixo: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Tabelas largas (uma linha por votação de teste) de previsão e de limiar, e os rótulos."""
    partes = []
    for arq in [f"p1_texto_previsoes{sufixo}.parquet", f"p1_conteudo_previsoes{sufixo}.parquet"]:
        if (PROC / arq).exists():
            d = pd.read_parquet(PROC / arq)
            partes.append(d[(d["criterio"] == "auroc") & d["variante"].isin(VARIANTES)])
    d = pd.concat(partes, ignore_index=True).drop_duplicates(["id", "variante"])
    p = d.pivot(index="id", columns="variante", values="p")
    lim = d.pivot(index="id", columns="variante", values="limiar")
    lab = d.drop_duplicates("id").set_index("id")[["ano_teste", "nominal", "proposicao_id"]].loc[p.index]
    vs = [v for v in VARIANTES if v in p.columns and p[v].notna().all()]
    return p[vs], lim[vs], lab


def fracao_treino(coluna: str) -> dict:
    """{ano de teste T: fração de disputadas nos anos de treino 2015..T−1}, pelo ano_grupo, no rótulo `coluna`."""
    v = pd.read_parquet(PROC / "p1_votacoes.parquet")[["id", coluna]].merge(
        pd.read_parquet(PROC / "p1_divisao.parquet")[["id", "ano_grupo"]], on="id")
    return {t: float(v.loc[v["ano_grupo"].between(2015, t - 1), coluna].astype(int).mean()) for t in range(2019, 2026)}


def main() -> None:
    linhas = []
    for rotulo, (sufixo, coluna) in ROTULOS.items():
        p, lim, lab = carregar(sufixo)
        frac_tr = fracao_treino(coluna)
        print(f"\n######## Rótulo {rotulo}: {len(lab)} votações de teste, {int(lab['nominal'].sum())} disputadas; "
              f"{len(p.columns)} variantes")
        print("Fração de disputadas no treino, por ano de teste:", {t: round(f, 3) for t, f in frac_tr.items()})
        for nome, anos in RECORTES.items():
            m = lab["ano_teste"].isin(list(anos)).to_numpy()
            y, ano, grupo = lab["nominal"].to_numpy(int)[m], lab["ano_teste"].to_numpy()[m], lab["proposicao_id"].astype(str).to_numpy()[m]
            prev = {v: p[v].to_numpy(float)[m] for v in p.columns}
            ponto = medir(y, prev, ano)
            reps = reamostrar(y, prev, ano, grupo) if nome == "Teste 2019–2025" else None
            taxa = y.mean()
            linhas.append({"rotulo": rotulo, "recorte": nome, "variante": "chute constante (taxa do recorte)",
                           "metrica": "brier", "regra": "", "valor": taxa * (1 - taxa)})
            frac_real = {a: float(y[ano == a].mean()) for a in np.unique(ano)}
            for v in p.columns:
                base = {"rotulo": rotulo, "recorte": nome, "variante": v}
                for met in ["auroc_media_ano", "auprc_media_ano", "brier"]:
                    linhas.append(base | {"metrica": met, "regra": "", "valor": ponto[(v, met)]})
                if v != META:
                    for met, nome_g in [("auroc_media_ano", "ganho_auroc"), ("auprc_media_ano", "ganho_auprc")]:
                        lin = base | {"metrica": nome_g, "regra": "", "valor": ponto[(v, met)] - ponto[(META, met)]}
                        if reps is not None:
                            lin["ic_inf"], lin["ic_sup"] = intervalo(reps[(v, met)] - reps[(META, met)])
                        linhas.append(lin)
                    lin = base | {"metrica": "ganho_brier", "regra": "", "valor": 1 - ponto[(v, "brier")] / ponto[(META, "brier")]}
                    if reps is not None:
                        lin["ic_inf"], lin["ic_sup"] = intervalo(1 - reps[(v, "brier")] / reps[(META, "brier")])
                    linhas.append(lin)
                regras = {"fracao_treino": marcar_topk(prev[v], ano, frac_tr),
                          "fracao_real": marcar_topk(prev[v], ano, frac_real),
                          "limiar_validacao": prev[v] >= lim[v].to_numpy(float)[m]}
                for regra, c in regras.items():
                    for met, val in metricas_classe(y, c).items():
                        linhas.append(base | {"metrica": met, "regra": regra, "valor": val})
    t = pd.DataFrame(linhas)
    t.to_csv(PROC / "p1_metricas_finais.csv", index=False)
    imprimir(t)
    print("\nSalvo em dados/processados/p1_metricas_finais.csv")


def imprimir(t: pd.DataFrame) -> None:
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.float_format", "{:.3f}".format)
    s = t[t["recorte"] == "Teste 2019–2025"]
    for rotulo in ROTULOS:
        r = s[s["rotulo"] == rotulo]
        print(f"\n======== {rotulo} · teste 2019–2025")
        ordem = r[r["metrica"] == "auroc_media_ano"]["variante"].tolist()
        tab = r[r["regra"] == ""].pivot_table(index="variante", columns="metrica", values="valor").reindex(ordem)
        for g in ["ganho_auroc", "ganho_auprc", "ganho_brier"]:
            ic = r[r["metrica"] == g].set_index("variante")
            tab[g + " IC"] = [f"[{a:+.3f}; {b:+.3f}]" if pd.notna(a) else "" for a, b in
                              zip(ic["ic_inf"].reindex(ordem), ic["ic_sup"].reindex(ordem))]
        cols = ["auroc_media_ano", "ganho_auroc", "ganho_auroc IC", "auprc_media_ano", "ganho_auprc", "ganho_auprc IC",
                "brier", "ganho_brier", "ganho_brier IC"]
        print(tab[[c for c in cols if c in tab]].to_string())
        ch = r[r["variante"].str.startswith("chute")]["valor"].iloc[0]
        print(f"Brier do chute constante na taxa do teste: {ch:.3f}")
        for regra in ["fracao_treino", "fracao_real", "limiar_validacao"]:
            c = r[r["regra"] == regra].pivot_table(index="variante", columns="metrica", values="valor").reindex(ordem)
            print(f"\n-- Classe, regra {regra}")
            print(c[["f1", "f1_macro", "mcc", "precisao", "revocacao", "acuracia", "acuracia_balanceada", "marcadas"]].to_string())


if __name__ == "__main__":
    main()
