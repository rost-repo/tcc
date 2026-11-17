"""Texto e metadados se somam? Comparações entre os modelos da P1, a partir das previsões salvas.

Não treina nada: lê as previsões de teste (2019 a 2025, C pela AUROC) do passo 5.5 (26, com e sem
--rotulo merito) e calcula, nos dois rótulos:

1. Diferenças pareadas de AUROC média por ano, com IC 95% do bootstrap pareado por proposição
   (src/tcc/bootstrap.py): entre as representações (estrutura, TF-IDF e e5 em modelo único, e o
   fine-tuning só texto) e entre o modelo único e o só texto de cada representação. É o teste certo
   para dizer se um modelo supera outro; olhar se os intervalos dos ganhos se sobrepõem não é.
2. AUROC dentro de estratos: em cada ano, as votações são divididas em três faixas (tercis) pela
   previsão de um modelo, e mede-se a AUROC do outro dentro de cada faixa (média ponderada pelo
   número de pares nominal × simbólica). Se os metadados caem para perto de 0,5 dentro das faixas
   do texto, o que eles sabem já está no texto. Pontual, sem IC.
3. Correlação de Spearman entre as previsões, dentro de cada ano e depois a média dos anos:
   só texto × metadados, modelo único × só texto e, no rótulo texto principal, empilhamento ×
   metadados e empilhamento × só texto. Mostra qual das duas fontes cada combinação segue.

4. Texto contra os metadados com tema: diferença pareada, com IC, entre cada representação em
   modelo único (sem tema) e o baseline de metadados + tema. Se o texto só captasse o assunto,
   não passaria de um modelo que já conhece o tema. Complementa a comparação do 26 (modelo único
   com tema contra metadados + tema), que depende de a regressão juntar bem texto e tema.
   Também a diferença entre o modelo único com tema e o mesmo modelo sem tema: o tema acrescenta
   algo a um modelo que já tem o texto?

5. Texto integral contra ementa: diferença pareada, com IC, entre a mesma representação com o
   texto integral e com a ementa (TF-IDF e e5 em modelo único e só texto; fine-tuning só texto).

6. Correlação de Spearman, dentro de cada ano de teste e depois a média dos anos, entre as
   previsões (estrutura, TF-IDF e e5 em modelo único; fine-tuning só texto) e cada uma das seis
   contagens de estrutura. Estende a do 27 (que só tem estrutura e TF-IDF) ao e5 e ao
   fine-tuning: o vetor do e5 é uma média normalizada e não carrega o tamanho do texto, então a
   correlação dele com o número de palavras mostra quanto tamanho e conteúdo andam juntos.

Saída: dados/processados/p1_combinacao.csv (rotulo, analise, a, b, valor_a, valor_b, diferenca,
       ic_inf, ic_sup); nas análises 2 e 3 só valor_a é preenchido.

Uso:
    uv run python scripts/modelos/39_combinacao_p1.py
"""

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from tcc.bootstrap import (N_REPETICOES, SEMENTE, amostrar, auroc_media_ano, auroc_rapida, blocos_por_ano,
                           intervalo)
from tcc.camara import RAIZ

PROC = RAIZ / "dados" / "processados"
META = "baseline|-|-|meta"
META_TEMA = "baseline|-|-|meta_tema"
FT = "ft|texto|so_texto|-"
REPS = ["estrutura", "tfidf", "e5"]
ROTULOS = {"texto principal": "", "mérito": "_merito"}
FAIXAS = 3
CONTAGENS = ["palavras", "dispositivos", "normas_citadas", "novas_redacoes", "alteracoes", "revogacoes"]


def unico(r: str) -> str:
    return f"{r}|texto|unico|meta"


def so_texto(r: str) -> str:
    return f"{r}|texto|so_texto|-"


def empilhado(r: str) -> str:
    return f"{r}|texto|empilhado|meta"


def auroc_em_faixas(y, alvo, cond, ano) -> float:
    """AUROC de `alvo` dentro das faixas de `cond` de cada ano, ponderada pelos pares nominal × simbólica."""
    num = den = 0.0
    for a in np.unique(ano):
        m = ano == a
        faixa = np.floor(rankdata(cond[m], method="ordinal") * FAIXAS / (m.sum() + 1)).astype(int)
        for j in range(FAIXAS):
            yy = y[m][faixa == j]
            pares = yy.sum() * (len(yy) - yy.sum())
            if pares > 0:
                num += pares * auroc_rapida(yy, alvo[m][faixa == j])
                den += pares
    return num / den


def spearman_no_ano(a, b, ano) -> float:
    return float(np.mean([spearmanr(a[ano == t], b[ano == t]).statistic for t in np.unique(ano)]))


def main() -> None:
    linhas = []
    for rotulo, sufixo in ROTULOS.items():
        d = pd.read_parquet(PROC / f"p1_texto_previsoes{sufixo}.parquet")
        d = d[d["criterio"] == "auroc"]
        p = d.pivot(index="id", columns="variante", values="p")
        lab = d.drop_duplicates("id").set_index("id").loc[p.index]
        y, ano = lab["nominal"].to_numpy(int), lab["ano_teste"].to_numpy()
        grupo = lab["proposicao_id"].astype(str).to_numpy()

        x = {v: p[v].to_numpy(float) for v in [META, META_TEMA, FT] + [unico(r) + "_tema" for r in REPS] + [unico(r) for r in REPS] + [so_texto(r) for r in REPS]}
        x[so_texto("ft")] = x[FT]

        for v in [unico("tfidf"), unico("e5"), so_texto("tfidf"), so_texto("e5"), FT]:
            e = v.replace("|texto|", "|ementa|")
            if e in p.columns:
                x[e] = p[e].to_numpy(float)

        rng = np.random.default_rng(SEMENTE)
        blocos = blocos_por_ano(ano, grupo)
        reps = {k: np.empty(N_REPETICOES) for k in x}
        for i in range(N_REPETICOES):
            pos = amostrar(blocos, rng)
            for k, v in x.items():
                reps[k][i] = auroc_media_ano(y[pos], v[pos], ano[pos])
        ponto = {k: auroc_media_ano(y, v, ano) for k, v in x.items()}
        pares_ementa = [(v, v.replace("|texto|", "|ementa|")) for v in
                        [unico("tfidf"), unico("e5"), so_texto("tfidf"), so_texto("e5"), FT]]
        pares_ementa = [(a, b) for a, b in pares_ementa if b in p.columns]

        def dif(analise, a, b):
            inf, sup = intervalo(reps[a] - reps[b])
            linhas.append({"rotulo": rotulo, "analise": analise, "a": a, "b": b, "valor_a": ponto[a],
                           "valor_b": ponto[b], "diferenca": ponto[a] - ponto[b], "ic_inf": inf, "ic_sup": sup})

        for a, b in [("tfidf", "e5"), ("tfidf", "estrutura"), ("e5", "estrutura")]:
            dif("1_entre_representacoes", unico(a), unico(b))
        for r in REPS:
            dif("1_entre_representacoes", unico(r), FT)
        for r in REPS:
            dif("1_unico_x_so_texto", unico(r), so_texto(r))
        for a_, b_ in pares_ementa:
            dif("5_texto_x_ementa", a_, b_)
        for r in REPS:
            dif("4_contra_meta_tema", unico(r), META_TEMA)
            dif("4_com_tema_x_sem_tema", unico(r) + "_tema", unico(r))

        def um(analise, a, b, valor):
            linhas.append({"rotulo": rotulo, "analise": analise, "a": a, "b": b, "valor_a": valor})

        for r in REPS + ["ft"]:
            um("2_auroc_em_faixas", META, so_texto(r), auroc_em_faixas(y, x[META], x[so_texto(r)], ano))
            um("2_auroc_em_faixas", so_texto(r), META, auroc_em_faixas(y, x[so_texto(r)], x[META], ano))
        est = pd.read_parquet(PROC / "texto_estrutura.parquet").set_index("id").loc[p.index]
        for v in [unico(r) for r in REPS] + [FT]:
            for c in CONTAGENS:
                um("6_spearman_contagens", v, c, spearman_no_ano(x[v], est[c].to_numpy(float), ano))
        for r in REPS:
            um("3_spearman", so_texto(r), META, spearman_no_ano(x[so_texto(r)], x[META], ano))
            um("3_spearman", unico(r), so_texto(r), spearman_no_ano(x[unico(r)], x[so_texto(r)], ano))
            if empilhado(r) in p.columns:
                e = p[empilhado(r)].to_numpy(float)
                um("3_spearman", empilhado(r), META, spearman_no_ano(e, x[META], ano))
                um("3_spearman", empilhado(r), so_texto(r), spearman_no_ano(e, x[so_texto(r)], ano))

    t = pd.DataFrame(linhas)
    t.to_csv(PROC / "p1_combinacao.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 300)
    pd.set_option("display.float_format", "{:.3f}".format)
    print(t.to_string(index=False))
    print("\nSalvo em dados/processados/p1_combinacao.csv")


if __name__ == "__main__":
    main()
