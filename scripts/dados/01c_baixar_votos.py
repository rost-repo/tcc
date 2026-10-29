"""Passo 1.1c: baixa os votos por deputado (votacoesVotos), 2003 a 2025.

Cada linha é o voto de um deputado numa votação nominal: Sim, Não,
Abstenção, Obstrução ou Art. 17 (presidente da sessão). O arquivo de
votações só traz Sim, Não e um campo "Outros" agregado; aqui dá para
separar obstrução de abstenção (A3) e comparar voto e orientação (A5).

Arquivos grandes: de cerca de 4 MB (2003) a mais de 40 MB por ano recente;
algumas centenas de MB no total.

Mesmo comportamento dos passos 1 e 1.1b: pula arquivos existentes e
registra cada download em dados/registro_downloads.csv.

Uso:
    uv run python scripts/dados/01c_baixar_votos.py
"""

from pathlib import Path

from tcc.coleta import baixar, registrar, url_arquivo_anual

RAIZ = Path(__file__).resolve().parents[2]
DESTINO = RAIZ / "dados" / "brutos" / "votos"
REGISTRO = RAIZ / "dados" / "registro_downloads.csv"

TIPO = "votacoesVotos"
ANOS = range(2003, 2026)


def main() -> None:
    baixados = pulados = 0
    for ano in ANOS:
        arquivo = DESTINO / f"{TIPO}-{ano}.csv"
        if arquivo.exists():
            pulados += 1
            continue
        url = url_arquivo_anual(TIPO, ano)
        print(f"baixando {arquivo.name} ...", flush=True)
        baixar(url, arquivo)
        linha = registrar(REGISTRO, arquivo, url, RAIZ)
        print(f"  {linha['bytes']:,} bytes  sha256 {linha['sha256'][:12]}")
        baixados += 1
    print(f"\n{baixados} baixados, {pulados} já existiam.")


if __name__ == "__main__":
    main()
