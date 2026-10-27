"""Passo 1.6: posição de cada partido em cada votação nominal do Plenário (D27, D30).

O rótulo da P2 é a fração de Sim entre os votos dos deputados do partido
na votação (D30, etapa 3): fracao_sim = sim / (sim + nao + obstrucao).
Nenhum par é descartado por empate, divisão ou número de votantes; o
empate vira 0,5. Obstrução conta como Não, porque é uma forma de votar
contra sem dar quórum. Abstenção e Artigo 17 (presidente da sessão) não
entram na conta. A orientação oficial do partido não é usada (D27).

A coluna posicao (maioria: Sim, Não ou empate) continua sendo gerada para
a comparação binária com a literatura; ela não é mais o rótulo principal.

Unidade: (partido, votação). O partido é o do deputado no arquivo de votos,
com a grafia normalizada (src/tcc/partidos.py); deputados sem partido
(S.PART.) ficam de fora. Fusões e mudanças de nome não são juntadas aqui
(etapa 3).

Cobre todas as nominais do Plenário, de qualquer grupo; a P2 usa o texto
principal, e as outras ficam para comparação. As nominais conhecidas só
pela descrição (D16) não têm votos por deputado e ficam sem posição.

Colunas: sim, nao, obstrucao, abstencao, art17 (votos por tipo);
votantes = sim + nao + obstrucao; fracao_sim = sim / votantes
(vazia quando votantes = 0); posicao (Sim, Não, empate, ou sem voto
quando ninguém do partido votou Sim, Não ou Obstrução); coesao = parte dos
votantes que ficou com a maioria.

Entradas: dados/processados/votacoes_proposicao.parquet (passo 1.5),
          dados/brutos/votos/votacoesVotos-*.csv (passo 1.1c).
Saída: dados/processados/posicao_partidos.parquet

Uso:
    uv run python scripts/06_posicao_partidos.py
"""

import pandas as pd

from tcc.camara import RAIZ, ler_votos
from tcc.partidos import SEM_PARTIDO, canonica
from tcc.votacoes import GRUPOS

ENTRADA = RAIZ / "dados" / "processados" / "votacoes_proposicao.parquet"
SAIDA = RAIZ / "dados" / "processados" / "posicao_partidos.parquet"
ANOS = range(2003, 2026)
TIPOS_VOTO = {"Sim": "sim", "Não": "nao", "Obstrução": "obstrucao", "Abstenção": "abstencao", "Artigo 17": "art17"}
NUCLEO_P1 = ["PL", "MPV"]


def main() -> None:
    vot = pd.read_parquet(ENTRADA)
    nominais = vot[vot["nominal"]]
    partes = []
    for ano in ANOS:
        v = ler_votos(ano, ["idVotacao", "voto", "deputado_siglaPartido"])
        partes.append(v[v["idVotacao"].isin(nominais["id"])])
    votos = pd.concat(partes, ignore_index=True)
    fora = votos[~votos["voto"].isin(TIPOS_VOTO)]
    votos = votos[votos["voto"].isin(TIPOS_VOTO)].copy()
    votos["partido"] = votos["deputado_siglaPartido"].map(canonica)
    sem_partido = (votos["partido"] == SEM_PARTIDO).sum()
    votos = votos[votos["partido"] != SEM_PARTIDO]

    t = pd.crosstab([votos["idVotacao"], votos["partido"]], votos["voto"].map(TIPOS_VOTO))
    for c in TIPOS_VOTO.values():
        if c not in t:
            t[c] = 0
    t = t[list(TIPOS_VOTO.values())].reset_index().rename(columns={"idVotacao": "id"})
    contra = t["nao"] + t["obstrucao"]
    t["votantes"] = t["sim"] + contra
    t["posicao"] = "empate"
    t.loc[t["sim"] > contra, "posicao"] = "Sim"
    t.loc[contra > t["sim"], "posicao"] = "Não"
    t.loc[t["votantes"] == 0, "posicao"] = "sem voto"
    t["fracao_sim"] = (t["sim"] / t["votantes"]).where(t["votantes"] > 0)
    t["coesao"] = (t[["sim"]].assign(c=contra).max(axis=1) / t["votantes"]).where(t["votantes"] > 0)
    t = t.merge(vot[["id", "data", "ano", "governo", "grupo", "tipo_votacao", "proposicao_id", "sigla"]],
                on="id", how="left")
    t.to_parquet(SAIDA, index=False)

    pd.set_option("display.width", 200)
    sem_votos = nominais[~nominais["id"].isin(t["id"])]
    print(f"Nominais do Plenário: {len(nominais)}; com votos por deputado: {t['id'].nunique()}; "
          f"sem: {len(sem_votos)} ({(sem_votos['origem_nominal'] == 'descricao').sum()} só pela descrição)")
    print(f"Votos fora de Sim/Não/Obstrução/Abstenção/Art. 17 (em branco): {len(fora)}; "
          f"de deputados sem partido: {sem_partido}")

    print("\n== pares (partido, votação) por grupo e posição")
    print(pd.crosstab(t["grupo"], t["posicao"], margins=True)
          .reindex(GRUPOS + ["All"])[["Sim", "Não", "empate", "sem voto", "All"]].to_string())

    print("\n== pares por número de votantes do partido")
    faixas = pd.cut(t["votantes"], [-1, 0, 1, 2, 4, 9, 600], labels=["0", "1", "2", "3-4", "5-9", "10+"])
    print(faixas.value_counts().sort_index().to_string())

    nucleo = t[(t["grupo"] == "texto_principal") & t["sigla"].isin(NUCLEO_P1)]
    print(f"\n== texto principal do núcleo (PL e MPV): {nucleo['id'].nunique()} votações, {len(nucleo)} pares")
    print(nucleo["posicao"].value_counts().to_string())
    print("\nCoesão (pares com 5+ votantes, texto principal):")
    print(t[(t["grupo"] == "texto_principal") & (t["votantes"] >= 5)]["coesao"]
          .describe(percentiles=[.1, .25, .5]).round(3).to_string())
    print(f"\nSalvo em {SAIDA.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
