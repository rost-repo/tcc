"""Passo 1: baixa os arquivos anuais de votações da Câmara (2003 a 2025).

Tipos baixados:
- votacoes: uma linha por votação (data, órgão, descrição, aprovação)
- votacoesOrientacoes: orientação de cada bancada em cada votação
- votacoesProposicoes: proposições ligadas a cada votação

O período começa em 2003 porque é o primeiro ano com arquivo de orientações.
2026 fica de fora por estar incompleto.

Arquivos que já existem não são baixados de novo. Para baixar de novo,
apague o arquivo. Cada download vai para dados/registro_downloads.csv.

Uso:
    uv run python scripts/dados/01_baixar_votacoes.py
"""

from pathlib import Path

from tcc.coleta import baixar, registrar, url_arquivo_anual

RAIZ = Path(__file__).resolve().parents[2]
DESTINO = RAIZ / "dados" / "brutos" / "votacoes"
REGISTRO = RAIZ / "dados" / "registro_downloads.csv"

TIPOS = ["votacoes", "votacoesOrientacoes", "votacoesProposicoes"]
ANOS = range(2003, 2026)


def main() -> None:
    baixados = pulados = 0
    for tipo in TIPOS:
        for ano in ANOS:
            url = url_arquivo_anual(tipo, ano)
            arquivo = DESTINO / f"{tipo}-{ano}.csv"
            if arquivo.exists():
                pulados += 1
                continue
            print(f"baixando {arquivo.name} ...", flush=True)
            baixar(url, arquivo)
            linha = registrar(REGISTRO, arquivo, url, RAIZ)
            print(f"  {linha['bytes']:,} bytes  sha256 {linha['sha256'][:12]}")
            baixados += 1
    print(f"\n{baixados} baixados, {pulados} já existiam.")


if __name__ == "__main__":
    main()
