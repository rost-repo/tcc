"""Fine-tuning do RoBERTaLexPT com mais dados e com o texto inteiro (complemento do passo 5.4). Roda na GPU.

O fine-tuning do 5.4 (25_finetune_p1.py) sobe ano a ano conforme o treino cresce
(0,41 em 2019, 0,65 a 0,69 em 2023–2025) e é o único que melhora em 2025. Este
script testa se ele passaria os outros modelos com mais dados ou sem cortar o
texto, mudando uma coisa de cada vez:
- --antigos: o treino inclui as votações de 2003 a 2014 (período secundário,
  D17), além de 2015 até o ano anterior ao previsto. Mais ou menos dobra o
  treino. A taxa de nominais lá é bem menor (6% a 11% por governo), o que o
  modelo vê no treino e não corrige: o que importa aqui é a ordenação dentro
  do ano (AUROC por ano), não o nível;
- --pedacos: em vez de cortar o texto longo em começo (128) + fim (382), ele é
  partido em pedaços de 510 tokens seguidos; no treino cada pedaço é um exemplo
  com o rótulo da votação, e a previsão da votação é a média das previsões dos
  pedaços. Para caber no tempo, no máximo MAX_PEDACOS por texto, escolhidos
  espalhados do começo ao fim (o primeiro e o último sempre entram).

Todo o resto é a receita do 25 (mesmas funções: taxa 2e-5, 20 épocas, lote
efetivo 16, aquecimento de 10%, três sementes, média das sementes; nada olha o
ano previsto). Só os anos de teste (2019 a 2025): o fine-tuning entra no
trabalho só no "só texto", que não tem validação.

Tempo: o 25 levou cerca de 0,46 s por texto de treino em cada modelo (RTX
2070). Com --antigos, cerca de 4 a 5 horas para os 21 modelos (7 anos × 3
sementes) do texto integral; com --pedacos, multiplique pelo número médio de
pedaços (o script imprime antes de começar). Grava cada treino ao terminar e
pula os prontos, então pode ser interrompido.

Saídas:
- dados/processados/finetune_mais/<nome>/<ano>_s<semente>.parquet e .json;
- dados/processados/p1_finetune_mais_<nome>.parquet (id, ano_previsto, semente, p);
- dados/processados/p1_finetune_mais_previsoes.parquet: no formato do 5.5
  (id, ano_teste, variante, criterio, p, limiar, nominal, proposicao_id), uma
  variante por rodada, ft_<opções>|<entrada>|so_texto|-, com a média das
  sementes e, sem texto, a taxa do treino (como o 5.5 faz com o fine-tuning).
  O painel (30_painel_p1.py) lê esse arquivo.
No fim, imprime a AUROC por ano contra o fine-tuning do 5.4 e o TF-IDF só
texto, com IC do bootstrap pareado.

Requer o grupo gpu: `uv sync --group gpu`.

Uso:
    uv run --group gpu python scripts/modelos/33_finetune_mais_p1.py texto --antigos
    uv run --group gpu python scripts/modelos/33_finetune_mais_p1.py texto --antigos --pedacos
    uv run --group gpu python scripts/modelos/33_finetune_mais_p1.py ementa --antigos
"""

import importlib.util
import json
import sys
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from transformers import AutoTokenizer

from tcc.bootstrap import intervalo, medir, reamostrar
from tcc.camara import RAIZ
from tcc.divisao import ANOS_TESTE, INICIO

_spec = importlib.util.spec_from_file_location("m25", RAIZ / "scripts" / "modelos" / "25_finetune_p1.py")
m25 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m25)

PROC = RAIZ / "dados" / "processados"
PASTA = PROC / "finetune_mais"
JUNTO = PROC / "p1_finetune_mais_previsoes.parquet"
TAMANHO = 510          # + 2 tokens especiais = 512
MAX_PEDACOS = 4


def pedacos(tok, textos: list[str]) -> list[list[list[int]]]:
    """Cada texto em pedaços de TAMANHO tokens; no máximo MAX_PEDACOS, espalhados (primeiro e último sempre)."""
    saida = []
    for t in textos:
        ids = tok(t, add_special_tokens=False)["input_ids"]
        partes = [ids[i:i + TAMANHO] for i in range(0, max(len(ids), 1), TAMANHO)]
        if len(partes) > MAX_PEDACOS:
            escolha = np.unique(np.linspace(0, len(partes) - 1, MAX_PEDACOS).round().astype(int))
            partes = [partes[i] for i in escolha]
        saida.append([tok.build_inputs_with_special_tokens(p) for p in partes])
    return saida


def carregar(entrada: str) -> pd.DataFrame:
    """Como o 25, mas sem tirar 2003–2014."""
    p1 = pd.read_parquet(PROC / "p1_votacoes.parquet")[["id", "nominal", "ementa", "proposicao_id"]]
    div = pd.read_parquet(PROC / "p1_divisao.parquet")[["id", "ano_grupo"]]
    trat = pd.read_parquet(PROC / "texto_tratado.parquet")[["id", "tem_texto", "texto_limpo"]]
    d = p1.merge(div, on="id").merge(trat, on="id", how="left").reset_index(drop=True)
    d["nominal"] = d["nominal"].astype(int)
    if entrada == "texto":
        d["entrada"] = d["texto_limpo"].where(d["tem_texto"].fillna(False).astype(bool), "")
    else:
        d["entrada"] = d["ementa"].fillna("").str.strip()
    return d


def main() -> None:
    args = sys.argv[1:]
    entrada = args[0] if args else ""
    assert entrada in ("texto", "ementa"), "uso: 33_finetune_mais_p1.py texto|ementa [--antigos] [--pedacos]"
    antigos, em_pedacos = "--antigos" in args, "--pedacos" in args
    assert antigos or em_pedacos, "escolha --antigos, --pedacos ou os dois"
    opcoes = "_".join(o for o, ok in [("antigos", antigos), ("pedacos", em_pedacos)] if ok)
    nome = f"{entrada}_{opcoes}"
    variante = f"ft_{opcoes}|{entrada}|so_texto|-"
    pasta = PASTA / nome
    pasta.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Rodada {nome} ({variante}). Dispositivo: {dev}"
          + (f" ({torch.cuda.get_device_name(0)})" if dev == "cuda" else " — sem GPU: levaria dias"))

    d = carregar(entrada)
    tok = AutoTokenizer.from_pretrained(m25.MODELO)
    tok.model_max_length = 10 ** 9
    tem = (d["entrada"].str.len() > 0).to_numpy()
    usar = tem & ((d["ano_grupo"] >= INICIO).to_numpy() | antigos)
    textos = d.loc[usar, "entrada"].tolist()
    cod = pedacos(tok, textos) if em_pedacos else [[x] for x in m25.codificar(tok, textos)]
    docs = [None] * len(d)
    for i, x in zip(np.where(usar)[0], cod):
        docs[i] = x
    y = d["nominal"].to_numpy()
    media_ped = np.mean([len(x) for x in cod])
    print(f"Votações usadas: {int(usar.sum())} (2003–2014: {int((usar & (d['ano_grupo'] < INICIO).to_numpy()).sum())}); "
          f"exemplos por texto: {media_ped:.2f}")

    for v in ANOS_TESTE:
        tr = np.where(usar & (d["ano_grupo"] < v).to_numpy())[0]
        pr = np.where(tem & (d["ano_grupo"] == v).to_numpy())[0]
        ids_tr = [p for i in tr for p in docs[i]]
        y_tr = [int(y[i]) for i in tr for _ in docs[i]]
        ids_pr = [p for i in pr for p in docs[i]]
        dono = np.array([k for k, i in enumerate(pr) for _ in docs[i]])
        print(f"{v}: treino {len(tr)} textos ({int(y[tr].sum())} nominais), {len(ids_tr)} exemplos; "
              f"tempo estimado por semente ~{len(ids_tr) * 0.46 / 60:.0f} min", flush=True)
        for s in m25.SEMENTES:
            arq = pasta / f"{v}_s{s}.parquet"
            if arq.exists():
                print(f"  s{s}: já existe, pulando")
                continue
            t0 = time.time()
            p_ex, perdas, rev = m25.treinar_e_prever(tok, ids_tr, y_tr, ids_pr, s, dev)
            p = np.bincount(dono, weights=p_ex, minlength=len(pr)) / np.bincount(dono, minlength=len(pr))
            pd.DataFrame({"id": d["id"].to_numpy()[pr], "ano_previsto": v, "semente": s, "p": p}).to_parquet(arq, index=False)
            reg = {"ano_previsto": v, "semente": s, "treino_textos": len(tr), "treino_exemplos": len(ids_tr),
                   "treino_nominais": int(y[tr].sum()), "revisao": rev, "perda_por_epoca": perdas,
                   "segundos": round(time.time() - t0), "antigos": antigos, "pedacos": em_pedacos,
                   "max_pedacos": MAX_PEDACOS if em_pedacos else None}
            arq.with_suffix(".json").write_text(json.dumps(reg), encoding="utf-8")
            print(f"  s{s}: perda por época {perdas}; {reg['segundos']} s", flush=True)

    bruto = pd.concat([pd.read_parquet(pasta / f"{v}_s{s}.parquet") for v in ANOS_TESTE for s in m25.SEMENTES])
    bruto.to_parquet(PROC / f"p1_finetune_mais_{nome}.parquet", index=False)

    # formato do 5.5: média das sementes; votação sem texto = taxa do treino daquele ano
    media = bruto.groupby("id")["p"].mean()
    teste = d[d["ano_grupo"].between(min(ANOS_TESTE), max(ANOS_TESTE))].copy()
    taxa = {v: y[usar & (d["ano_grupo"] < v).to_numpy()].mean() for v in ANOS_TESTE}
    teste["p"] = teste["id"].map(media)
    teste["p"] = teste["p"].fillna(teste["ano_grupo"].map(taxa))
    nova = pd.DataFrame({"id": teste["id"], "ano_teste": teste["ano_grupo"], "variante": variante, "criterio": "auroc",
                         "p": teste["p"], "limiar": np.nan, "nominal": teste["nominal"],
                         "proposicao_id": teste["proposicao_id"].astype(str)})
    if JUNTO.exists():
        antes = pd.read_parquet(JUNTO)
        nova = pd.concat([antes[antes["variante"] != variante], nova], ignore_index=True)
    nova.to_parquet(JUNTO, index=False)

    # comparação com o fine-tuning do 5.4 e o TF-IDF só texto (mesmas votações de teste)
    velho = pd.read_parquet(PROC / "p1_texto_previsoes.parquet")
    ref = [f"ft|{entrada}|so_texto|-", f"tfidf|{entrada}|so_texto|-", "baseline|-|-|meta"]
    velho = velho[(velho["criterio"] == "auroc") & velho["variante"].isin(ref)].copy()
    velho["proposicao_id"] = velho["proposicao_id"].astype(str)
    larga = pd.concat([velho, nova[nova["variante"] == variante]]).pivot_table(
        index=["id", "ano_teste", "nominal", "proposicao_id"], columns="variante", values="p").reset_index()
    yy, ano, grupo = larga["nominal"].to_numpy(int), larga["ano_teste"].to_numpy(), larga["proposicao_id"].astype(str)
    prevs = {v: larga[v].to_numpy(float) for v in [variante] + ref}
    reps, ponto = reamostrar(yy, prevs, ano, grupo), medir(yy, prevs, ano)
    print(f"\n== AUROC média por ano no teste ({len(yy)} votações)")
    for v in [variante] + ref:
        linha = f"{v:40s} {ponto[(v, 'auroc_media_ano')]:.3f}"
        if v != variante:
            dif = reps[(variante, "auroc_media_ano")] - reps[(v, "auroc_media_ano")]
            lo, hi = intervalo(dif)
            linha += (f"   nova − esta: {ponto[(variante, 'auroc_media_ano')] - ponto[(v, 'auroc_media_ano')]:+.3f}"
                      f" ({lo:+.3f} a {hi:+.3f}; {np.mean(dif > 0):.0%} das reamostras > 0)")
        print(linha)
    print("\n== AUROC por ano de teste")
    tab = {v: [roc_auc_score(g["nominal"], g[v]) for _, g in larga.groupby("ano_teste")] for v in [variante] + ref}
    print(pd.DataFrame(tab, index=sorted(larga["ano_teste"].unique())).round(3).T.to_string())
    print(f"\nSalvo em {JUNTO.relative_to(RAIZ)} (variante {variante})")


if __name__ == "__main__":
    main()
