"""Passo 5.3: embeddings congelados do multilingual-e5-large (D38). Roda na GPU.

Gera um vetor de 1.024 dimensões por votação da P1 para duas entradas:
- texto integral: o texto_limpo (5.1), que passa do limite de 512 tokens do
  modelo em boa parte dos casos. O texto é dividido em pedaços seguidos, sem
  sobreposição, de até 512 tokens (com o prefixo e os tokens especiais); cada
  pedaço vira um vetor, e o vetor da votação é a média dos pedaços,
  normalizada.
- ementa: a ementa da proposição (1.9), que cabe num pedaço só.

Como manda o cartão do modelo (intfloat/multilingual-e5-large): prefixo
"query: " para usar o vetor como atributo de classificação; vetor = média dos
estados da última camada nos tokens válidos, normalizada (norma 1). O modelo é
usado congelado: nada é treinado aqui.

Votação sem texto (tem_texto falso) ou sem ementa fica com vetor zero, como o
vetor de texto zerado da etapa 5. Textos repetidos são calculados uma vez.

Imprime o dispositivo usado, o tempo, a distribuição de pedaços por texto e,
como conferência, a ementa das 3 votações mais próximas (cosseno) de 5
votações sorteadas (semente 0), para ver se vizinhos tratam de assunto parecido.

Requer o grupo gpu: `uv sync --group gpu` (PyTorch com CUDA, transformers).
Baixa o modelo do Hugging Face na primeira vez (cerca de 2,2 GB).

Entradas: dados/processados/texto_tratado.parquet (5.1),
          dados/processados/p1_votacoes.parquet (1.9).
Saídas: dados/processados/e5_texto.npz e dados/processados/e5_ementa.npz
        (ids e matriz float32, uma linha por votação, na ordem de ids) e
        dados/processados/e5_info.json (modelo, revisão baixada, data, tempos).

Uso:
    uv run --group gpu python scripts/dados/24_embeddings_e5.py
"""

import json
import time
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from tcc.camara import RAIZ

PROC = RAIZ / "dados" / "processados"
MODELO = "intfloat/multilingual-e5-large"
PREFIXO = "query: "
MAX_TOKENS = 512
LOTE = 16
SEMENTE = 0


def pedacos(tok, texto: str) -> list[list[int]]:
    """Ids dos pedaços do texto, cada um com o prefixo e cabendo em MAX_TOKENS com os tokens especiais."""
    pre = tok(PREFIXO, add_special_tokens=False)["input_ids"]
    ids = tok(texto, add_special_tokens=False)["input_ids"]
    cabe = MAX_TOKENS - tok.num_special_tokens_to_add() - len(pre)
    return [pre + ids[i:i + cabe] for i in range(0, max(len(ids), 1), cabe)]


@torch.no_grad()
def vetores(model, tok, lista: list[list[int]], dev: str) -> np.ndarray:
    """Vetor normalizado de cada pedaço (média dos tokens válidos da última camada)."""
    ordem = np.argsort([len(x) for x in lista])  # lotes de tamanho parecido: menos preenchimento
    saida = np.zeros((len(lista), model.config.hidden_size), dtype=np.float32)
    for i in range(0, len(lista), LOTE):
        idx = ordem[i:i + LOTE]
        lote = [tok.build_inputs_with_special_tokens(lista[j]) for j in idx]
        enc = tok.pad({"input_ids": lote}, return_tensors="pt").to(dev)
        with torch.autocast("cuda", dtype=torch.float16, enabled=(dev == "cuda")):
            h = model(**enc).last_hidden_state
        m = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
        v = (h * m).sum(1) / m.sum(1)
        saida[idx] = F.normalize(v.float(), dim=-1).cpu().numpy()
    return saida


def embutir(model, tok, textos: pd.Series, dev: str, nome: str) -> tuple[np.ndarray, dict]:
    """Uma linha por texto: média normalizada dos pedaços; texto vazio = zero. Calcula cada texto distinto uma vez."""
    distintos = [t for t in pd.unique(textos) if t]
    t0 = time.time()
    por_texto = [pedacos(tok, t) for t in distintos]
    todos = [p for ps in por_texto for p in ps]
    vs = vetores(model, tok, todos, dev)
    medias, k = {}, 0
    for t, ps in zip(distintos, por_texto):
        medias[t] = F.normalize(torch.from_numpy(vs[k:k + len(ps)].mean(0)), dim=0).numpy()
        k += len(ps)
    dim = model.config.hidden_size
    mat = np.stack([medias.get(t, np.zeros(dim, dtype=np.float32)) if t else np.zeros(dim, dtype=np.float32)
                    for t in textos]).astype(np.float32)
    n_ped = pd.Series([len(ps) for ps in por_texto])
    info = {"textos_distintos": len(distintos), "pedacos": len(todos), "segundos": round(time.time() - t0, 1),
            "pedacos_por_texto": n_ped.describe(percentiles=[.5, .9]).round(1).to_dict()}
    print(f"\n== {nome}: {len(distintos)} textos distintos, {len(todos)} pedaços, {info['segundos']} s")
    print("pedaços por texto:", {k: v for k, v in info["pedacos_por_texto"].items() if k in ["50%", "90%", "max"]})
    return mat, info


def vizinhos(mat: np.ndarray, base: pd.DataFrame, nome: str) -> None:
    """Ementa das 3 votações mais próximas de 5 sorteadas, para conferir que vizinhos tratam de assunto parecido."""
    ok = np.where(np.abs(mat).sum(1) > 0)[0]
    rng = np.random.default_rng(SEMENTE)
    print(f"\n== Conferência ({nome}): vizinhos mais próximos (cosseno) de 5 votações sorteadas")
    for i in rng.choice(ok, 5, replace=False):
        sim = mat[ok] @ mat[i]
        viz = [j for j in ok[np.argsort(-sim)] if base["proposicao_id"].iat[j] != base["proposicao_id"].iat[i]][:3]
        print(f"\n{base['id'].iat[i]}: {base['ementa'].iat[i][:110]}")
        for j in viz:
            print(f"   {float(mat[j] @ mat[i]):.3f} {base['id'].iat[j]}: {base['ementa'].iat[j][:100]}")


def main() -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Dispositivo: {dev}" + (f" ({torch.cuda.get_device_name(0)})" if dev == "cuda" else
                                   " — sem GPU: vai funcionar, mas leva horas"))
    trat = pd.read_parquet(PROC / "texto_tratado.parquet")[["id", "tem_texto", "texto_limpo"]]
    p1 = pd.read_parquet(PROC / "p1_votacoes.parquet")[["id", "proposicao_id", "ementa"]]
    base = trat.merge(p1, on="id", how="left")
    assert len(base) == len(trat)
    base["ementa"] = base["ementa"].fillna("").str.strip()
    texto = base["texto_limpo"].where(base["tem_texto"], "")

    tok = AutoTokenizer.from_pretrained(MODELO)
    tok.model_max_length = 10 ** 9  # só para tokenizar o texto inteiro sem aviso; os pedaços respeitam MAX_TOKENS
    model = AutoModel.from_pretrained(MODELO).to(dev).eval()

    info = {"modelo": MODELO, "revisao": getattr(model.config, "_commit_hash", None), "prefixo": PREFIXO,
            "max_tokens": MAX_TOKENS, "dispositivo": dev, "data": datetime.now().isoformat(timespec="seconds"),
            "torch": torch.__version__}
    ids = base["id"].to_numpy()
    for nome, textos in [("texto", texto), ("ementa", base["ementa"])]:
        mat, inf = embutir(model, tok, textos, dev, nome)
        np.savez_compressed(PROC / f"e5_{nome}.npz", ids=ids, vetores=mat)
        info[nome] = inf | {"votacoes_com_vetor": int((np.abs(mat).sum(1) > 0).sum())}
        vizinhos(mat, base, nome)
    (PROC / "e5_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nSalvo em dados/processados/e5_texto.npz, e5_ementa.npz e e5_info.json")


if __name__ == "__main__":
    main()
