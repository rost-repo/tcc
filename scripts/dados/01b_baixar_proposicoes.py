"""Passo 1.1b: baixa temas e autores das proposições (1989 a 2025).

Os arquivos são organizados pelo ano de apresentação da proposição, não pelo
ano da votação. As votações de 2003 a 2025 envolvem proposições apresentadas
a partir de 1989, por isso o período começa ali.

Tipos baixados:
- proposicoesTemas: temas atribuídos pela Câmara (uma proposição pode ter vários)
- proposicoesAutores: autores de cada proposição, com tipo e partido

Mesmo comportamento do passo 1: pula arquivos existentes e registra cada
download em dados/registro_downloads.csv.

Uso:
    uv run python scripts/dados/01b_baixar_proposicoes.py
"""

from pathlib import Path

from tcc.coleta import baixar, registrar, url_arquivo_anual

RAIZ = Path(__file__).resolve().parents[2]
DESTINO = RAIZ / "dados" / "brutos" / "proposicoes"
REGISTRO = RAIZ / "dados" / "registro_downloads.csv"

TIPOS = ["proposicoesTemas", "proposicoesAutores"]
ANOS = range(1989, 2026)


def main() -> None:
    baixados = pulados = 0
    for tipo in TIPOS:
        for ano in ANOS:
            arquivo = DESTINO / f"{tipo}-{ano}.csv"
            if arquivo.exists():
                pulados += 1
                continue
            url = url_arquivo_anual(tipo, ano)
            print(f"baixando {arquivo.name} ...", flush=True)
            baixar(url, arquivo)
            linha = registrar(REGISTRO, arquivo, url, RAIZ)
            print(f"  {linha['bytes']:,} bytes  sha256 {linha['sha256'][:12]}")
            baixados += 1
    print(f"\n{baixados} baixados, {pulados} já existiam.")


if __name__ == "__main__":
    main()
