"""Passo 2.3: baixa o inteiro teor (PDF) do documento votado de cada votação.

Para cada votação da P1 com documento e link (p1_documento.parquet, passo
2.2c), baixa o urlInteiroTeor para dados/brutos/pdf/{documento_id}.pdf.
Documentos repetidos (a mesma proposição votada mais de uma vez) são
baixados uma vez só.

Mesmo comportamento dos outros downloads: pula o que já existe (os 83 PDFs
da amostra do 13a já estão lá), grava em arquivo temporário, tenta de novo
quando o servidor trava e registra URL, data, tamanho e SHA-256 em
dados/registro_downloads.csv. Pode ser interrompido e rodado de novo.

Baixa TAREFAS arquivos ao mesmo tempo (threads): cada download espera quase
todo o tempo pela resposta do servidor da Câmara, então baixar vários juntos
divide o tempo total por algo perto de TAREFAS. O registro é gravado por uma
thread de cada vez (trava), para não misturar linhas no CSV.

Se o arquivo baixado não for PDF (não começa com "%PDF"), ele é movido para
dados/brutos/pdf/nao_pdf/{documento_id}.bin e contado no fim.

Uso:
    uv run python scripts/dados/14_baixar_pdfs.py
"""

import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

from tcc.camara import RAIZ
from tcc.coleta import baixar, registrar

DOC = RAIZ / "dados" / "processados" / "p1_documento.parquet"
PDF = RAIZ / "dados" / "brutos" / "pdf"
NAO_PDF = PDF / "nao_pdf"
REGISTRO = RAIZ / "dados" / "registro_downloads.csv"
TAREFAS = 6
_trava = threading.Lock()


def baixar_um(documento_id: str, url: str) -> tuple[int, bool]:
    """Baixa um documento; devolve (bytes, é_pdf)."""
    arquivo = PDF / f"{documento_id}.pdf"
    n_bytes = baixar(url, arquivo, timeout=120)
    with _trava:
        registrar(REGISTRO, arquivo, url, RAIZ)
    with arquivo.open("rb") as f:
        e_pdf = f.read(4) == b"%PDF"
    if not e_pdf:
        NAO_PDF.mkdir(parents=True, exist_ok=True)
        arquivo.replace(NAO_PDF / f"{documento_id}.bin")
    return n_bytes, e_pdf


def main() -> None:
    doc = pd.read_parquet(DOC)
    doc = doc[doc["documento_id"].notna() & doc["url_inteiro_teor"].fillna("").ne("")]
    docs = doc.drop_duplicates("documento_id")[["documento_id", "url_inteiro_teor"]]
    faltam = docs[[not (PDF / f"{d}.pdf").exists() and not (NAO_PDF / f"{d}.bin").exists()
                   for d in docs["documento_id"]]]
    print(f"Votações com documento e link: {len(doc)}; documentos: {len(docs)}; "
          f"já baixados: {len(docs) - len(faltam)}; a baixar: {len(faltam)}", flush=True)

    inicio, nao_pdf, erros, total_bytes, n = time.time(), 0, 0, 0, 0
    with ThreadPoolExecutor(max_workers=TAREFAS) as ex:
        futuros = {ex.submit(baixar_um, d.documento_id, d.url_inteiro_teor): d.documento_id
                   for d in faltam.itertuples()}
        for fut in as_completed(futuros):
            n += 1
            try:
                n_bytes, e_pdf = fut.result()
            except Exception as erro:  # falhou depois das novas tentativas: segue, roda de novo depois
                print(f"  erro em {futuros[fut]}: {erro}", flush=True)
                erros += 1
                continue
            total_bytes += n_bytes
            if not e_pdf:
                nao_pdf += 1
                print(f"  não é PDF: {futuros[fut]}", flush=True)
            if n % 50 == 0 or n == len(faltam):
                seg = (time.time() - inicio) / n
                print(f"  {n}/{len(faltam)} ({n / len(faltam):.0%}) · {total_bytes / 2**20:.0f} MB · "
                      f"faltam ~{seg * (len(faltam) - n) / 60:.0f} min", flush=True)
    print(f"Fim. Não PDF: {nao_pdf}; erros: {erros} (rode de novo para tentar só esses)")


if __name__ == "__main__":
    main()
