"""Passo 2.2a: baixa da API da Câmara a ficha e as proposições relacionadas
de cada proposição da P1.

O texto votado quase nunca é o da própria proposição (passo 2.1): é um
substitutivo (SBT), uma subemenda substitutiva de Plenário (SSP), um PLV,
uma emenda de Plenário etc. Esses documentos são proposições acessórias, com
id e inteiro teor próprios, e a API os lista em /proposicoes/{id}/relacionadas.
Os arquivos anuais de proposições não servem para isso: nas acessórias, o
campo uriPropPrincipal vem vazio.

Para cada uma das proposições de p1_votacoes.parquet, baixa:
- /proposicoes/{id}               -> dados/brutos/api/proposicoes/{id}.json
                                     (traz urlInteiroTeor do projeto ou da MP)
- /proposicoes/{id}/relacionadas  -> dados/brutos/api/relacionadas/{id}.json

Mesmo comportamento do passo 1.1: pula arquivos existentes, grava primeiro em
arquivo temporário, tenta de novo quando o servidor trava e registra cada
download (URL, data, tamanho, SHA-256) em dados/registro_downloads.csv.
Espera PAUSA segundos entre chamadas para não sobrecarregar a API.

Entrada: dados/processados/p1_votacoes.parquet (1.9).

Uso:
    uv run python scripts/dados/11_baixar_relacionadas.py
"""

import time

import pandas as pd

from tcc.camara import RAIZ
from tcc.coleta import baixar, registrar

P1 = RAIZ / "dados" / "processados" / "p1_votacoes.parquet"
DESTINO = RAIZ / "dados" / "brutos" / "api"
REGISTRO = RAIZ / "dados" / "registro_downloads.csv"
API = "https://dadosabertos.camara.leg.br/api/v2/proposicoes"
PAUSA = 0.2


def main() -> None:
    ids = sorted(pd.read_parquet(P1)["proposicao_id"].astype(str).unique())
    print(f"Proposições da P1: {len(ids)}", flush=True)
    baixados = pulados = 0
    for n, pid in enumerate(ids, 1):
        for pasta, url in [("proposicoes", f"{API}/{pid}"), ("relacionadas", f"{API}/{pid}/relacionadas")]:
            arquivo = DESTINO / pasta / f"{pid}.json"
            if arquivo.exists():
                pulados += 1
                continue
            baixar(url, arquivo)
            registrar(REGISTRO, arquivo, url, RAIZ)
            baixados += 1
            time.sleep(PAUSA)
        if n % 100 == 0:
            print(f"  {n}/{len(ids)}", flush=True)
    print(f"Baixados: {baixados}; já existiam: {pulados}")


if __name__ == "__main__":
    main()
