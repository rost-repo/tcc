"""Texto original das proposições cujo texto votado foi reescrito (para o passo 5.7).

Nas votações em que o objeto votado não é a proposição original (substitutivo,
subemenda substitutiva, PLV, emendas: passo 2.1), o corpus tem só o texto
votado. Este script busca o texto da proposição como foi apresentada, para
medir o que a negociação mudou (scripts/modelos/32_mudanca_p1.py).

Para cada proposição dessas votações, desde 2015 (ano_grupo):
1. link: urlInteiroTeor da ficha da proposição (dados/brutos/api/proposicoes/,
   passo 2.2a), o mesmo link que o passo 2.3 usa quando o objeto é o projeto ou
   a MP;
2. download para dados/brutos/pdf_original/{proposicao_id}.pdf, com o mesmo
   comportamento do 14_baixar_pdfs.py (pula o que existe, registra URL, data,
   tamanho e SHA-256 em dados/registro_downloads.csv, não PDF vai para
   pdf_original/nao_pdf/);
3. texto de cada página com o PyMuPDF; página vazia ou ilegível
   (qualidade_pagina, passo 2.4a) passa pelo OCR do Tesseract em português, com
   o mesmo modelo e DPI do passo 2.4b; um parquet por documento em
   dados/processados/texto_original_paginas/ (pula os já feitos);
4. parte normativa com parte_normativa (passo 2.5), com a regra de projeto e
   MP: o primeiro começo do documento ("decreta" ou "adota a seguinte Medida
   Provisória");
5. tratamento do passo 5.1 (22_tratar_texto.py): texto_limpo, com o
   vocabulário de hífens do corpus mais o dos originais, e texto_tfidf.

Pode ser interrompido e rodado de novo. Proposição sem ficha, sem link, sem PDF
ou sem começo do texto da lei fica sem original (motivo_sem_texto diz qual).

Entradas: corpus_p1.parquet (2.6), p1_divisao.parquet (4.2), as fichas
          (2.2a) e dados/brutos/tessdata/por.traineddata (2.4b).
Saída: dados/processados/texto_original.parquet (proposicao_id, url,
       motivo_sem_texto, inicio, fim, caracteres, texto_normativo,
       texto_limpo, texto_tfidf).

Uso:
    uv run python scripts/dados/25_texto_original.py
"""

import json
import threading
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed

import pandas as pd
import pymupdf

from tcc.camara import RAIZ
from tcc.coleta import baixar, registrar
from tcc.texto import (ler_stopwords, parte_normativa, qualidade_pagina, texto_limpo, texto_tfidf,
                       vocabulario_hifen)

PROC = RAIZ / "dados" / "processados"
FICHAS = RAIZ / "dados" / "brutos" / "api" / "proposicoes"
PDF = RAIZ / "dados" / "brutos" / "pdf_original"
NAO_PDF = PDF / "nao_pdf"
PAGINAS = PROC / "texto_original_paginas"
TESSDATA = RAIZ / "dados" / "brutos" / "tessdata"
REGISTRO = RAIZ / "dados" / "registro_downloads.csv"
STOPWORDS = RAIZ / "dados" / "manuais" / "stopwords_pt.txt"
SAIDA = PROC / "texto_original.parquet"
ORIGINAL = {"projeto", "mpv"}   # nesses o texto votado já é o original
INICIO = 2015
TAREFAS_DOWNLOAD, TAREFAS_OCR, DPI = 6, 4, 300
_trava = threading.Lock()


def link(pid: str) -> str:
    arq = FICHAS / f"{pid}.json"
    if not arq.exists():
        return ""
    dados = json.loads(arq.read_text(encoding="utf-8"))
    return (dados.get("dados", dados).get("urlInteiroTeor") or "").strip()


def baixar_um(pid: str, url: str) -> bool:
    arquivo = PDF / f"{pid}.pdf"
    baixar(url, arquivo, timeout=120)
    with _trava:
        registrar(REGISTRO, arquivo, url, RAIZ)
    with arquivo.open("rb") as f:
        e_pdf = f.read(4) == b"%PDF"
    if not e_pdf:
        NAO_PDF.mkdir(parents=True, exist_ok=True)
        arquivo.replace(NAO_PDF / f"{pid}.bin")
    return e_pdf


def extrair(pid: str) -> tuple[str, int, int]:
    """Texto de cada página; OCR nas páginas vazias ou ilegíveis. Grava o parquet do documento."""
    linhas, n_ocr = [], 0
    with pymupdf.open(PDF / f"{pid}.pdf") as pdf:
        for p, pagina in enumerate(pdf, 1):
            texto, fonte = pagina.get_text(), "digital"
            if qualidade_pagina(texto)["classe"] != "boa":
                tp = pagina.get_textpage_ocr(language="por", dpi=DPI, full=True, tessdata=str(TESSDATA))
                texto, fonte, n_ocr = pagina.get_text(textpage=tp), "ocr", n_ocr + 1
            linhas.append(dict(proposicao_id=pid, pagina=p, texto=texto, fonte=fonte, **qualidade_pagina(texto)))
    pd.DataFrame(linhas).to_parquet(PAGINAS / f"{pid}.parquet", index=False)
    return pid, len(linhas), n_ocr


def main() -> None:
    assert (TESSDATA / "por.traineddata").exists(), "rode antes o 16_extrair_texto.py (baixa o modelo do Tesseract)"
    PDF.mkdir(parents=True, exist_ok=True)
    PAGINAS.mkdir(parents=True, exist_ok=True)
    corpus = pd.read_parquet(PROC / "corpus_p1.parquet")[["id", "proposicao_id", "objeto_votado", "tem_texto",
                                                         "texto_normativo"]]
    div = pd.read_parquet(PROC / "p1_divisao.parquet")[["id", "ano_grupo"]]
    c = corpus.merge(div, on="id")
    alvo = c[(c["ano_grupo"] >= INICIO) & ~c["objeto_votado"].isin(ORIGINAL)]
    props = pd.DataFrame({"proposicao_id": sorted(alvo["proposicao_id"].astype(str).unique())})
    props["url"] = props["proposicao_id"].map(link)
    print(f"Votações desde {INICIO} com texto reescrito: {len(alvo)}; proposições: {len(props)}; "
          f"sem ficha ou sem link: {int(props['url'].eq('').sum())}", flush=True)

    # 1. download
    ja_tem = pd.Series([(PDF / f"{p}.pdf").exists() or (NAO_PDF / f"{p}.bin").exists() for p in props["proposicao_id"]],
                       index=props.index)
    faltam = props[(props["url"] != "") & ~ja_tem]
    print(f"A baixar: {len(faltam)}", flush=True)
    inicio, n, erros = time.time(), 0, 0
    with ThreadPoolExecutor(max_workers=TAREFAS_DOWNLOAD) as ex:
        futuros = {ex.submit(baixar_um, r.proposicao_id, r.url): r.proposicao_id for r in faltam.itertuples()}
        for fut in as_completed(futuros):
            n += 1
            try:
                fut.result()
            except Exception as erro:  # segue; rodar de novo tenta só os que faltam
                print(f"  erro em {futuros[fut]}: {erro}", flush=True)
                erros += 1
            if n % 50 == 0 or n == len(faltam):
                seg = (time.time() - inicio) / n
                print(f"  {n}/{len(faltam)} · faltam ~{seg * (len(faltam) - n) / 60:.0f} min", flush=True)
    if erros:
        print(f"{erros} downloads falharam; rode de novo para tentar só esses", flush=True)

    # 2. texto das páginas (com OCR quando precisa)
    com_pdf = [p for p in props["proposicao_id"] if (PDF / f"{p}.pdf").exists()]
    a_extrair = [p for p in com_pdf if not (PAGINAS / f"{p}.parquet").exists()]
    print(f"Documentos com PDF: {len(com_pdf)}; a extrair: {len(a_extrair)}", flush=True)
    inicio, feitos, total_ocr = time.time(), 0, 0
    with ProcessPoolExecutor(max_workers=TAREFAS_OCR) as ex:
        for fut in as_completed([ex.submit(extrair, p) for p in a_extrair]):
            try:
                _, _, n_ocr = fut.result()
            except Exception as erro:
                print(f"  erro: {erro}", flush=True)
                continue
            feitos, total_ocr = feitos + 1, total_ocr + n_ocr
            if feitos % 25 == 0 or feitos == len(a_extrair):
                seg = (time.time() - inicio) / feitos
                print(f"  {feitos}/{len(a_extrair)} · {total_ocr} páginas com OCR · "
                      f"faltam ~{seg * (len(a_extrair) - feitos) / 60:.0f} min", flush=True)

    # 3. parte normativa e tratamento
    linhas = []
    for r in props.itertuples():
        base = dict(proposicao_id=r.proposicao_id, url=r.url)
        arq = PAGINAS / f"{r.proposicao_id}.parquet"
        if not r.url:
            linhas.append(base | {"motivo_sem_texto": "sem_link"})
            continue
        if not arq.exists():
            nao_pdf = (NAO_PDF / f"{r.proposicao_id}.bin").exists()
            linhas.append(base | {"motivo_sem_texto": "nao_pdf" if nao_pdf else "sem_pdf"})
            continue
        pag = pd.read_parquet(arq).sort_values("pagina")
        norm = parte_normativa("\n".join(pag["texto"]), ultimo=False)
        motivo = "sem_inicio" if norm["inicio"] == "nenhum" or not norm["texto_normativo"] else ""
        linhas.append(base | {"motivo_sem_texto": motivo, "inicio": norm["inicio"], "fim": norm["fim"],
                              "texto_normativo": norm["texto_normativo"] if not motivo else ""})
    out = pd.DataFrame(linhas)
    out["texto_normativo"] = out["texto_normativo"].fillna("")
    out["caracteres"] = out["texto_normativo"].str.len()
    com = out["motivo_sem_texto"].fillna("").eq("")
    voc = vocabulario_hifen(pd.concat([c.loc[c["tem_texto"], "texto_normativo"], out.loc[com, "texto_normativo"]]))
    stop = ler_stopwords(STOPWORDS)
    out["texto_limpo"], out["texto_tfidf"] = "", ""
    for i in out.index[com]:
        limpo, _ = texto_limpo(out.at[i, "texto_normativo"], voc)
        out.at[i, "texto_limpo"] = limpo
        out.at[i, "texto_tfidf"] = texto_tfidf(limpo, stop)[0]
    out.to_parquet(SAIDA, index=False)

    print("\nProposições por motivo (vazio = com texto original):")
    print(out["motivo_sem_texto"].fillna("").replace("", "(com texto)").value_counts().to_string())
    v = alvo.assign(proposicao_id=alvo["proposicao_id"].astype(str)).merge(out[["proposicao_id", "motivo_sem_texto"]],
                                                                          on="proposicao_id", how="left")
    print(f"\nVotações com texto reescrito que ficaram com o original: "
          f"{int(v['motivo_sem_texto'].fillna('x').eq('').sum())} de {len(v)}")
    print("Começo achado:", out.loc[com, "inicio"].value_counts().to_dict())
    print(f"Tamanho do original (caracteres): mediana {out.loc[com, 'caracteres'].median():.0f}")
    print(f"Salvo em {SAIDA.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
