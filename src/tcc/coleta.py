"""Download de arquivos dos Dados Abertos da Câmara dos Deputados.

Cada download é registrado (URL, arquivo, data, tamanho e SHA-256) para que
seja possível saber exatamente qual versão dos dados foi usada.
"""

from __future__ import annotations

import csv
import hashlib
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

URL_BASE = "https://dadosabertos.camara.leg.br/arquivos"

CAMPOS_REGISTRO = ["arquivo", "url", "baixado_em_utc", "bytes", "sha256"]


def url_arquivo_anual(tipo: str, ano: int) -> str:
    """URL do arquivo CSV anual de um tipo de dado (ex.: 'votacoes', 2019)."""
    return f"{URL_BASE}/{tipo}/csv/{tipo}-{ano}.csv"


def sha256_arquivo(caminho: Path) -> str:
    h = hashlib.sha256()
    with caminho.open("rb") as f:
        for bloco in iter(lambda: f.read(1 << 20), b""):
            h.update(bloco)
    return h.hexdigest()


def baixar(url: str, destino: Path, timeout: int = 60, tentativas: int = 3) -> int:
    """Baixa `url` para `destino` e devolve o número de bytes.

    Grava primeiro num arquivo temporário e só renomeia no fim, para que um
    download interrompido nunca deixe um arquivo incompleto com o nome final.

    Se o servidor parar de responder por `timeout` segundos ou a conexão cair,
    tenta de novo até `tentativas` vezes, esperando 5, 10, 20... segundos.
    """
    destino.parent.mkdir(parents=True, exist_ok=True)
    temporario = destino.with_suffix(destino.suffix + ".parcial")
    for tentativa in range(1, tentativas + 1):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as resposta:
                with temporario.open("wb") as f:
                    total = 0
                    while bloco := resposta.read(1 << 20):
                        f.write(bloco)
                        total += len(bloco)
            temporario.replace(destino)
            return total
        except (urllib.error.URLError, TimeoutError, ConnectionError) as erro:
            if tentativa == tentativas:
                raise
            espera = 5 * 2 ** (tentativa - 1)
            print(f"  falhou ({erro}); nova tentativa em {espera}s", flush=True)
            time.sleep(espera)
    raise AssertionError("inalcançável")


def registrar(registro: Path, arquivo: Path, url: str, raiz: Path) -> dict:
    """Acrescenta uma linha ao registro de downloads e devolve essa linha."""
    linha = {
        "arquivo": arquivo.relative_to(raiz).as_posix(),
        "url": url,
        "baixado_em_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "bytes": arquivo.stat().st_size,
        "sha256": sha256_arquivo(arquivo),
    }
    novo = not registro.exists()
    registro.parent.mkdir(parents=True, exist_ok=True)
    with registro.open("a", newline="", encoding="utf-8") as f:
        escritor = csv.DictWriter(f, fieldnames=CAMPOS_REGISTRO)
        if novo:
            escritor.writeheader()
        escritor.writerow(linha)
    return linha
