"""Passo 1.1d: baixa as fontes da composição ministerial (passo 1.8, D29).

Duas fontes, porque nenhuma cobre todo o período com o mesmo cuidado:

- IPEA, Atlas do Estado Brasileiro: "Partidos do gabinete, por ministério e
  ao longo do tempo" (7010-261partidogabineteministerio.csv), organizado por
  Acir Almeida. Uma linha por ministro, com datas de entrada e saída, partido
  da pasta e partido do ministro, de 1985 ao Lula 3 (este incompleto: as
  entradas param em setembro de 2023). Usada para 2003–2014.
  https://www.ipea.gov.br/atlasestado/downloads

- cabinet_compositions, de Marcelo Maciel (GitHub): conjunto de partidos com
  ministro no gabinete, dia a dia, de 01/01/2015 a 19/03/2026, reconstruído
  com fonte para cada ministro e filiação (parte vem do próprio Atlas do
  IPEA). Repositório pessoal, sem artigo publicado nem licença declarada;
  por isso o commit fica fixado abaixo. Usada para 2015–2025.
  https://github.com/marcelovmaciel/cabinet_compositions

Mesmo comportamento dos outros downloads: pula arquivos existentes e
registra cada download em dados/registro_downloads.csv.

Uso:
    uv run python scripts/dados/01d_baixar_ministerios.py
"""

from pathlib import Path

from tcc.coleta import baixar, registrar

RAIZ = Path(__file__).resolve().parents[2]
DESTINO = RAIZ / "dados" / "brutos" / "ministerios"
REGISTRO = RAIZ / "dados" / "registro_downloads.csv"

COMMIT_MACIEL = "ada82d6091773f007f5726511d38907c702e8e21"  # 20/09/2026
RELEASE_MACIEL = "2026-03-19-v6-election-v1"
URL_MACIEL = (f"https://raw.githubusercontent.com/marcelovmaciel/cabinet_compositions/"
              f"{COMMIT_MACIEL}/releases/{RELEASE_MACIEL}")
ARQUIVOS = {
    "ipea_partido_gabinete_ministerio.csv":
        "https://www.ipea.gov.br/atlasestado/arquivos/downloads/7010-261partidogabineteministerio.csv",
    "maciel_cabinet_periods.csv": f"{URL_MACIEL}/cabinet_periods.csv",
    "maciel_cabinet_coverage.csv": f"{URL_MACIEL}/cabinet_coverage.csv",
    "maciel_cabinet_sensitivity_periods.csv": f"{URL_MACIEL}/cabinet_sensitivity_periods.csv",
    "maciel_metadata.json": f"{URL_MACIEL}/metadata.json",
    "maciel_election_crosswalk.csv":
        f"https://raw.githubusercontent.com/marcelovmaciel/cabinet_compositions/{COMMIT_MACIEL}"
        f"/data/projection/cabinet_release_election_crosswalk.csv",
}


def main() -> None:
    baixados = pulados = 0
    for nome, url in ARQUIVOS.items():
        arquivo = DESTINO / nome
        if arquivo.exists():
            pulados += 1
            continue
        print(f"baixando {nome} ...", flush=True)
        baixar(url, arquivo)
        linha = registrar(REGISTRO, arquivo, url, RAIZ)
        print(f"  {int(linha['bytes']):,} bytes  sha256 {linha['sha256'][:12]}", flush=True)
        baixados += 1
    print(f"\n{baixados} baixados, {pulados} já existiam.")


if __name__ == "__main__":
    main()
