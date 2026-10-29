"""Passo 2.2c: baixa a tabela de órgãos da Câmara (comissões, Plenário etc.).

Serve para saber o nome da comissão de cada documento candidato (a ficha
traz só a uri do órgão em statusProposicao) e compará-lo com a comissão
citada na descrição da votação.

Saída: dados/brutos/orgaos/orgaos.csv, com registro e SHA-256.

Uso:
    uv run python scripts/dados/12b_baixar_orgaos.py
"""

from tcc.camara import RAIZ
from tcc.coleta import URL_BASE, baixar, registrar

DESTINO = RAIZ / "dados" / "brutos" / "orgaos" / "orgaos.csv"
REGISTRO = RAIZ / "dados" / "registro_downloads.csv"
URL = f"{URL_BASE}/orgaos/csv/orgaos.csv"


def main() -> None:
    if DESTINO.exists():
        print("já existe")
        return
    baixar(URL, DESTINO)
    registrar(REGISTRO, DESTINO, URL, RAIZ)
    print(f"baixado: {DESTINO.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
