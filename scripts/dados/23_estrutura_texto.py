"""Passo 5.2: medidas de estrutura do texto normativo (D38).

Seis contagens sobre o texto_limpo de cada votação da P1 (regras e motivos em
src/tcc/texto.py, seção "Etapa 5, passo 5.2"): palavras, dispositivos
("Art. N" com maiúscula), normas citadas distintas (Lei, Lei Complementar,
Decreto-Lei, Medida Provisória com número), novas redações ("(NR)"),
alterações ("passa a vigorar") e revogações. O modelo usa log(1 + contagem);
esta tabela guarda as contagens brutas.

Votações sem texto (tem_texto falso) ficam com tudo zero, como o vetor de
texto zerado da etapa 5. Só o texto integral: a estrutura da ementa (uma
frase) não diz nada.

Imprime a distribuição de cada medida, a correlação entre elas, a fração de
nominais por faixa de tamanho (período principal) e uma amostra de 8
ocorrências de normas citadas e de revogações (semente 0) para conferência.

Entradas: dados/processados/texto_tratado.parquet (5.1),
          dados/processados/p1_votacoes.parquet (1.9).
Saída: dados/processados/texto_estrutura.parquet (id + as seis contagens).

Uso:
    uv run python scripts/dados/23_estrutura_texto.py
"""

import numpy as np
import pandas as pd

from tcc.camara import RAIZ
from tcc.texto import ESTRUTURA, RE_NORMA_CITADA, RE_REVOGACAO, medidas_estrutura

PROC = RAIZ / "dados" / "processados"
SAIDA = PROC / "texto_estrutura.parquet"


def amostra(textos: pd.DataFrame, padrao, n: int = 8) -> list[str]:
    """n ocorrências sorteadas (semente 0), com 40 caracteres de contexto de cada lado."""
    casos = [f"{vid} | {x[max(0, m.start() - 40):m.end() + 40]}"
             for vid, x in zip(textos["id"], textos["texto_limpo"]) for m in padrao.finditer(x)]
    rng = np.random.default_rng(0)
    return [casos[i] for i in sorted(rng.choice(len(casos), min(n, len(casos)), replace=False))]


def main() -> None:
    trat = pd.read_parquet(PROC / "texto_tratado.parquet")[["id", "tem_texto", "texto_limpo"]]
    med = pd.DataFrame([medidas_estrutura(x) if t else dict.fromkeys(ESTRUTURA, 0)
                        for x, t in zip(trat["texto_limpo"], trat["tem_texto"])])
    est = pd.concat([trat[["id"]].reset_index(drop=True), med], axis=1)
    est.to_parquet(SAIDA, index=False)

    com = est[trat["tem_texto"].to_numpy()]
    pd.set_option("display.width", 200)
    print(f"Votações: {len(est)}; com texto: {len(com)} (as outras ficam com zero)")
    print("\n== Distribuição (votações com texto)")
    print(com[ESTRUTURA].describe(percentiles=[.25, .5, .75, .9]).T.round(1).to_string())
    print("\n== Votações com pelo menos uma ocorrência")
    print((com[ESTRUTURA] > 0).mean().mul(100).round(1).to_string())
    print("\n== Correlação entre log(1 + contagem)")
    print(np.log1p(com[ESTRUTURA]).corr().round(2).to_string())

    p1 = pd.read_parquet(PROC / "p1_votacoes.parquet")[["id", "nominal", "periodo"]]
    pr = com.merge(p1, on="id")
    pr = pr[pr["periodo"] == "principal"].copy()
    pr["faixa_palavras"] = pd.qcut(pr["palavras"], 5, labels=["1º quinto", "2º", "3º", "4º", "5º quinto"])
    print("\n== Período principal: fração de nominais por quinto de tamanho (palavras)")
    print(pr.groupby("faixa_palavras", observed=True).agg(votacoes=("id", "size"), nominal=("nominal", "mean"),
                                                         palavras_mediana=("palavras", "median")).round(3).to_string())

    textos = trat[trat["tem_texto"]]
    print("\n== Amostra de normas citadas")
    print("\n".join(amostra(textos, RE_NORMA_CITADA)))
    print("\n== Amostra de revogações")
    print("\n".join(amostra(textos, RE_REVOGACAO)))
    print(f"\nSalvo em {SAIDA.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
