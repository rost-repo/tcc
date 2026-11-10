"""Passo 5.4: fine-tuning do RoBERTaLexPT-base para a P1 (D38). Roda na GPU.

Treina o modelo para prever se a votação foi nominal, só com o texto, na
janela crescente (D33). Um modelo por ano previsto v, de 2016 a 2025, treinado
nas votações de 2015 a v − 1 (ano_grupo) e usado para prever as votações do
ano v. Esse modelo é o mesmo em qualquer dobra, então cada um é treinado uma
vez e reaproveitado no passo 5.5:
- anos 2016 a 2018: só alimentam a camada final do empilhamento (validação);
- anos 2019 a 2025: são também os anos de teste.

Hiperparâmetros fixos (D38), a receita de Mosbach et al. (2021, "On the
Stability of Fine-tuning BERT", seção 6) para bases pequenas: Adam com correção
de viés, taxa de aprendizado 2e-5, aquecimento linear em 10% dos passos e
decaimento linear até zero depois, 20 épocas ("aumentar bastante o número de
iterações" e treinar até perda de treino perto de zero). Lote efetivo 16 (4 ×
acumulação de 4, para caber na RTX 2070 de 8 GB), decaimento de pesos 0,01,
meia precisão (fp16).
Revisão de 03/11: a primeira versão usava 3 épocas (faixa de Devlin et al.,
2019, pensada para bases grandes). Com 87 a 1.119 textos, isso dava 15 a 210
passos de otimização, e até o modelo de 2021 a perda de treino terminava igual
à de prever sempre a taxa de nominais (previsões quase constantes). As
previsões dessa versão ficam em dados/processados/finetune/ como registro; as
de 20 épocas vão para dados/processados/finetune_e20/.
Texto longo: os primeiros 128 e os últimos 382 tokens (Sun et al., 2019),
que com os 2 tokens especiais dão 512. Três sementes (0, 1, 2) por modelo;
o passo 5.5 usa a média das probabilidades (Mosbach et al., 2021). Sem parada
antecipada e sem escolha por validação: nada aqui olha o ano previsto.

Entradas (escolha na linha de comando):
- texto: o texto_limpo (5.1); votações sem texto ficam fora do treino e
  sem previsão (p vazio), e o 5.5 decide como tratá-las;
- ementa: a ementa da proposição (1.9), que existe para todas.

Cada treino grava sua previsão assim que termina, em
dados/processados/finetune_e20/<entrada>_<ano>_s<semente>.parquet; se o script
for interrompido, ao rodar de novo ele pula o que já existe. No fim, junta
tudo em dados/processados/p1_finetune_previsoes_<entrada>.parquet (id,
ano_previsto, semente, p) e grava finetune_<entrada>_info.json (modelo,
revisão, versões, tempo e perda de cada treino; cada treino também deixa um
.json ao lado do seu .parquet). Os pesos dos modelos não são
guardados: refazer é rodar de novo com as mesmas sementes.

Rótulo mérito (09/11/2026): com --rotulo merito, o rótulo do treino passa a ser
merito_nominal_mesmo_dia (a proposição teve votação nominal de mérito no mesmo
dia: o texto, um destaque ou uma emenda). Mesma receita, mesmos anos e sementes;
os treinos vão para dados/processados/finetune_e20_merito/ e as saídas ganham o
sufixo _merito (p1_finetune_previsoes_<entrada>_merito.parquet e
finetune_<entrada>_merito_info.json). Depois, o 26 com --rotulo merito usa essas
previsões no "só o texto".

Requer o grupo gpu: `uv sync --group gpu`. Baixa o modelo do Hugging Face na
primeira vez (cerca de 500 MB).

Uso:
    uv run --group gpu python scripts/modelos/25_finetune_p1.py texto
    uv run --group gpu python scripts/modelos/25_finetune_p1.py ementa
    uv run --group gpu python scripts/modelos/25_finetune_p1.py texto --rotulo merito
"""

import argparse

import json
import random
import time
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from tcc.camara import RAIZ
from tcc.divisao import INICIO

PROC = RAIZ / "dados" / "processados"
# treinos de 20 épocas em PROC / "finetune_e20" (ou "finetune_e20_merito"); os de 3 épocas, da primeira versão, em PROC / "finetune"
MODELO = "eduagarcia/RoBERTaLexPT-base"
ANOS_PREVISTOS = range(INICIO + 1, 2026)  # 2016 a 2025
SEMENTES = [0, 1, 2]
TAXA = 2e-5
EPOCAS = 20
LOTE = 4
ACUMULA = 4  # lote efetivo = LOTE × ACUMULA = 16
AQUECIMENTO = 0.10
DECAIMENTO = 0.01
COMECO, FIM = 128, 382  # + 2 tokens especiais = 512


def fixar_semente(s: int) -> None:
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def codificar(tok, textos: list[str]) -> list[list[int]]:
    """Ids de cada texto com os tokens especiais; texto longo vira começo (128) + fim (382)."""
    saida = []
    for t in textos:
        ids = tok(t, add_special_tokens=False)["input_ids"]
        if len(ids) > COMECO + FIM:
            ids = ids[:COMECO] + ids[-FIM:]
        saida.append(tok.build_inputs_with_special_tokens(ids))
    return saida


def lotes(tok, ids: list[list[int]], ordem, tamanho: int, dev: str, rotulos=None):
    for i in range(0, len(ordem), tamanho):
        idx = ordem[i:i + tamanho]
        enc = tok.pad({"input_ids": [ids[j] for j in idx]}, return_tensors="pt").to(dev)
        if rotulos is not None:
            enc["labels"] = torch.tensor([rotulos[j] for j in idx], device=dev)
        yield idx, enc


def treinar_e_prever(tok, ids_tr, y_tr, ids_pr, semente: int, dev: str) -> tuple[np.ndarray, list[float], str]:
    """Treina um modelo do zero; devolve a probabilidade de nominal para ids_pr, a perda média por época e a revisão do modelo."""
    fixar_semente(semente)
    model = AutoModelForSequenceClassification.from_pretrained(MODELO, num_labels=2).to(dev)
    sem_decay = ["bias", "LayerNorm.weight", "layer_norm.weight"]
    grupos = [{"params": [p for n, p in model.named_parameters() if not any(s in n for s in sem_decay)],
               "weight_decay": DECAIMENTO},
              {"params": [p for n, p in model.named_parameters() if any(s in n for s in sem_decay)],
               "weight_decay": 0.0}]
    opt = torch.optim.AdamW(grupos, lr=TAXA)
    passos = EPOCAS * int(np.ceil(len(ids_tr) / (LOTE * ACUMULA)))
    sched = get_linear_schedule_with_warmup(opt, int(AQUECIMENTO * passos), passos)
    usar_fp16 = dev == "cuda"
    escala = torch.amp.GradScaler("cuda", enabled=usar_fp16)
    rng = np.random.default_rng(semente)
    perdas = []
    model.train()
    for _ in range(EPOCAS):
        ordem = rng.permutation(len(ids_tr))
        soma, n = 0.0, 0
        opt.zero_grad()
        for k, (idx, enc) in enumerate(lotes(tok, ids_tr, ordem, LOTE, dev, y_tr), start=1):
            with torch.autocast("cuda", dtype=torch.float16, enabled=usar_fp16):
                perda = model(**enc).loss
            escala.scale(perda / ACUMULA).backward()
            soma, n = soma + perda.item() * len(idx), n + len(idx)
            if k % ACUMULA == 0 or k * LOTE >= len(ordem):
                escala.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                escala.step(opt)
                escala.update()
                sched.step()
                opt.zero_grad()
        perdas.append(round(soma / n, 4))
    model.eval()
    p = np.zeros(len(ids_pr), dtype=np.float32)
    ordem = np.argsort([len(x) for x in ids_pr])
    with torch.no_grad():
        for idx, enc in lotes(tok, ids_pr, ordem, LOTE * 4, dev):
            with torch.autocast("cuda", dtype=torch.float16, enabled=usar_fp16):
                logits = model(**enc).logits
            p[idx] = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy()
    revisao = getattr(model.config, "_commit_hash", None)
    del model, opt
    if dev == "cuda":
        torch.cuda.empty_cache()
    return p, perdas, revisao


def carregar(entrada: str, rotulo: str = "principal") -> pd.DataFrame:
    p1 = pd.read_parquet(PROC / "p1_votacoes.parquet")[["id", "nominal", "merito_nominal_mesmo_dia", "ementa"]]
    div = pd.read_parquet(PROC / "p1_divisao.parquet")[["id", "ano_grupo"]]
    trat = pd.read_parquet(PROC / "texto_tratado.parquet")[["id", "tem_texto", "texto_limpo"]]
    d = p1.merge(div, on="id").merge(trat, on="id", how="left")
    d["nominal"] = d["nominal"].astype(int)
    if rotulo == "merito":   # rótulo mérito: contém o principal (D26)
        assert (d["merito_nominal_mesmo_dia"].astype(int) >= d["nominal"]).all()
        d["nominal"] = d["merito_nominal_mesmo_dia"].astype(int)
    if entrada == "texto":
        d["entrada"] = d["texto_limpo"].where(d["tem_texto"].fillna(False).astype(bool), "")
    else:
        d["entrada"] = d["ementa"].fillna("").str.strip()
    return d[d["ano_grupo"] >= INICIO].reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("entrada", choices=["texto", "ementa"])
    ap.add_argument("--rotulo", choices=["principal", "merito"], default="principal",
                    help="principal = texto principal nominal; merito = nominal de mérito no mesmo dia (D26)")
    args = ap.parse_args()
    entrada, rotulo = args.entrada, args.rotulo
    suf = "_merito" if rotulo == "merito" else ""
    pasta = PROC / f"finetune_e20{suf}"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Entrada: {entrada}. Rótulo: {rotulo}. Dispositivo: {dev}"
          + (f" ({torch.cuda.get_device_name(0)})" if dev == "cuda" else " — sem GPU: levaria dias"))
    pasta.mkdir(parents=True, exist_ok=True)
    d = carregar(entrada, rotulo)
    tok = AutoTokenizer.from_pretrained(MODELO)
    tok.model_max_length = 10 ** 9  # só para tokenizar o texto inteiro sem aviso; o corte é feito em codificar()
    tem = d["entrada"].str.len() > 0
    ids = [None] * len(d)
    for i, x in zip(np.where(tem)[0], codificar(tok, d.loc[tem, "entrada"].tolist())):
        ids[i] = x
    longos = sum(len(tok(x, add_special_tokens=False)["input_ids"]) > COMECO + FIM for x in d.loc[tem, "entrada"])
    print(f"Votações desde {INICIO}: {len(d)}; com {entrada}: {int(tem.sum())}; cortados em começo + fim: {longos}")

    info = {"modelo": MODELO, "entrada": entrada, "rotulo": rotulo, "taxa": TAXA, "epocas": EPOCAS, "lote_efetivo": LOTE * ACUMULA,
            "aquecimento": AQUECIMENTO, "decaimento": DECAIMENTO, "corte": [COMECO, FIM], "sementes": SEMENTES,
            "dispositivo": dev, "torch": torch.__version__, "treinos": []}
    t_total = time.time()
    for v in ANOS_PREVISTOS:
        tr = np.where(tem & (d["ano_grupo"] < v))[0]
        pr = np.where(tem & (d["ano_grupo"] == v))[0]
        for s in SEMENTES:
            arq = pasta / f"{entrada}_{v}_s{s}.parquet"
            if arq.exists():
                print(f"{v} s{s}: já existe, pulando")
                continue
            t0 = time.time()
            p, perdas, rev = treinar_e_prever(tok, [ids[i] for i in tr], d["nominal"].to_numpy()[tr].tolist(),
                                              [ids[i] for i in pr], s, dev)
            pd.DataFrame({"id": d["id"].to_numpy()[pr], "ano_previsto": v, "semente": s, "p": p}).to_parquet(
                arq, index=False)
            seg = round(time.time() - t0)
            reg = {"ano_previsto": v, "semente": s, "treino": len(tr), "revisao": rev,
                   "treino_nominais": int(d["nominal"].to_numpy()[tr].sum()), "previstas": len(pr),
                   "perda_por_epoca": perdas, "segundos": seg}
            arq.with_suffix(".json").write_text(json.dumps(reg), encoding="utf-8")
            print(f"{v} s{s}: treino {len(tr)} ({int(d['nominal'].to_numpy()[tr].sum())} nominais), "
                  f"prevê {len(pr)}; perda por época {perdas}; {seg} s")

    partes = [pd.read_parquet(pasta / f"{entrada}_{v}_s{s}.parquet") for v in ANOS_PREVISTOS for s in SEMENTES]
    info["treinos"] = [json.loads((pasta / f"{entrada}_{v}_s{s}.json").read_text(encoding="utf-8"))
                       for v in ANOS_PREVISTOS for s in SEMENTES]
    info["revisao"] = info["treinos"][-1]["revisao"]
    prev = pd.concat(partes, ignore_index=True)
    sem = d.loc[~tem & (d["ano_grupo"] > INICIO), ["id", "ano_grupo"]]
    if len(sem):  # votações sem entrada: linha com p vazio, para o 5.5 saber que existem
        prev = pd.concat([prev, pd.DataFrame({"id": sem["id"], "ano_previsto": sem["ano_grupo"], "semente": -1,
                                              "p": np.nan})], ignore_index=True)
    prev.to_parquet(PROC / f"p1_finetune_previsoes_{entrada}{suf}.parquet", index=False)
    info["data"] = datetime.now().isoformat(timespec="seconds")
    info["minutos_nesta_execucao"] = round((time.time() - t_total) / 60, 1)
    (PROC / f"finetune_{entrada}{suf}_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2),
                                                             encoding="utf-8")
    print(f"\n{len(prev)} linhas em dados/processados/p1_finetune_previsoes_{entrada}{suf}.parquet")


if __name__ == "__main__":
    main()
