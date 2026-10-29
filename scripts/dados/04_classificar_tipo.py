"""Passo 1.4: tipo de cada votação do Plenário e amostra para conferência.

Aplica a regra de tipo VERSÃO 1 (src/tcc/votacoes.py, classificar_v1) às
votações do passo 1.3 e grava o resultado. Também sorteia uma amostra para
o Rafael classificar à mão; o passo 1.4b compara a classificação manual com
a das regras e mede o erro (D21).

Classes: texto_principal (texto-base, substitutivo, PLV de MP, emenda
aglutinativa ou substitutiva global, PEC em 1º turno), pec_2turno, senado
(emendas e substitutivo do Senado), urgencia, requerimento, preliminar_mp
(apreciação preliminar e pressupostos de MP), destaque_emenda (emendas,
destaques, "mantido o texto"), redacao_final, recurso e outro. Só
texto_principal entra na P1 e na P2 (D6, D7, D8). Para a análise as
classes são juntadas em três grupos (coluna grupo): texto_principal,
merito_outro (pec_2turno, senado, destaque_emenda) e nao_merito (o resto).

Se a saída já existir, mostra quantas votações mudaram de classe em relação
à rodada anterior (para ver o efeito de cada correção da regra).

Amostra: 50 votações sorteadas com semente fixa, estratificadas pela classe
da regra, com mais peso no texto principal e nas classes vizinhas, onde um
erro muda o universo. A planilha para preencher não mostra a classe da
regra (conferência às cegas); os estratos e os pesos ficam num arquivo à
parte. A amostra não é sorteada de novo se a planilha já existir, para não
apagar a conferência; use --nova para sortear outra.

Entrada: dados/processados/votacoes_plenario.parquet (passo 1.3).
Saídas: dados/processados/votacoes_tipo.parquet,
        dados/manuais/amostra_tipo.csv (para preencher, no Git),
        dados/manuais/amostra_tipo_estratos.csv (no Git).

Uso:
    uv run python scripts/dados/04_classificar_tipo.py [--nova]
"""

import sys

import pandas as pd

from tcc.camara import RAIZ
from tcc.votacoes import CLASSES_V1, GRUPOS, agrupar, classificar_v1

ENTRADA = RAIZ / "dados" / "processados" / "votacoes_plenario.parquet"
SAIDA = RAIZ / "dados" / "processados" / "votacoes_tipo.parquet"
AMOSTRA = RAIZ / "dados" / "manuais" / "amostra_tipo.csv"
ESTRATOS = RAIZ / "dados" / "manuais" / "amostra_tipo_estratos.csv"
SEMENTE = 20261017
TAMANHOS = {"texto_principal": 15, "outro": 8, "destaque_emenda": 6, "requerimento": 5, "urgencia": 4,
            "senado": 3, "pec_2turno": 3, "preliminar_mp": 2, "redacao_final": 2, "recurso": 2}


def sortear(vot: pd.DataFrame) -> pd.DataFrame:
    partes = []
    for classe, n in TAMANHOS.items():
        grupo = vot[vot["tipo_votacao"] == classe]
        s = grupo.sample(n=min(n, len(grupo)), random_state=SEMENTE)
        partes.append(s.assign(estrato=classe, peso=len(grupo) / len(s)))
    return pd.concat(partes).sample(frac=1, random_state=SEMENTE)  # embaralha as classes


def main() -> None:
    vot = pd.read_parquet(ENTRADA)
    vot["tipo_votacao"] = pd.Categorical(classificar_v1(vot["descricao"]), categories=CLASSES_V1)
    vot["grupo"] = pd.Categorical(agrupar(vot["tipo_votacao"]), categories=GRUPOS)

    pd.set_option("display.width", 200)
    if SAIDA.exists():
        antes = pd.read_parquet(SAIDA, columns=["id", "tipo_votacao"]).rename(columns={"tipo_votacao": "antes"})
        m = vot[["id", "tipo_votacao"]].merge(antes, on="id")
        mudou = m[m["antes"].astype(str) != m["tipo_votacao"].astype(str)]
        print(f"== mudaram de classe desde a rodada anterior: {len(mudou)}")
        if len(mudou):
            print(mudou.groupby(["antes", "tipo_votacao"], observed=True).size().to_string())
        print()
    vot.to_parquet(SAIDA, index=False)

    print("== votações do Plenário por tipo (regra versão 1)")
    print(vot["tipo_votacao"].value_counts().reindex(CLASSES_V1).to_string())
    print("\n== por grupo")
    print(vot["grupo"].value_counts().reindex(GRUPOS).to_string())
    tp = vot[vot["tipo_votacao"] == "texto_principal"]
    print(f"\nTexto principal: {len(tp)} votações, {tp['nominal'].sum()} nominais")

    if AMOSTRA.exists() and "--nova" not in sys.argv:
        print(f"\n{AMOSTRA.relative_to(RAIZ)} já existe; amostra mantida (use --nova para sortear outra).")
        return
    amostra = sortear(vot)
    AMOSTRA.parent.mkdir(parents=True, exist_ok=True)
    amostra.assign(classe_manual="", observacao="")[
        ["id", "data", "descricao", "classe_manual", "observacao"]
    ].to_csv(AMOSTRA, index=False, encoding="utf-8-sig")
    amostra[["id", "estrato", "peso"]].to_csv(ESTRATOS, index=False)
    print(f"\nAmostra de {len(amostra)} votações em {AMOSTRA.relative_to(RAIZ)} (preencher classe_manual).")


if __name__ == "__main__":
    main()
