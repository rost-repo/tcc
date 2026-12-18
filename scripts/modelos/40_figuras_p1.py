"""Figuras do capítulo de resultados da P1.

Não treina nada: lê os CSVs e parquets já salvos e gera as seis figuras do capítulo 5
em PDF, em texto/figuras/.

    res-coeficientes.pdf  coeficientes do modelo de referência por ano de teste (mapa de
                          calor), com a proporção de nominais de cada categoria no treino
                          de 2015 a 2024 (22 e 37)
    res-quintos.pdf       proporção de nominais por quinto do número de palavras do texto
                          votado, 2015 a 2025, nos dois critérios
    res-auroc-ano.pdf     AUROC por ano de teste, um painel por critério (38)
    res-2025.pdf          proporção de nominais no critério Texto principal entre os textos
                          mais curtos e os mais longos que a mediana do ano, por ano de teste
    res-recortes.pdf      ganho sobre a referência, com IC 95%, por recorte do teste (38)
    res-percentis.pdf     percentil da previsão do TF-IDF combinado do Texto principal dentro
                          do ano, nos três grupos de votações da Seção 5.9 (35)

Cores: o TF-IDF é sempre o azul, o e5 o laranja e a estrutura o verde-água, nos gráficos
de linha e no de recortes; a referência é cinza e tracejada, e o ajuste fino, cinza escuro
e pontilhado. As três cores passam na checagem de daltonismo para todos os pares; os
marcadores repetem a distinção para impressão em preto e branco.

Uso:
    uv run python scripts/modelos/40_figuras_p1.py              # todas
    uv run python scripts/modelos/40_figuras_p1.py auroc-ano    # só uma (nome sem "res-")
"""

import importlib.util
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

from tcc.camara import RAIZ  # noqa: E402

PROC = RAIZ / "dados" / "processados"
SAIDA = RAIZ / "texto" / "figuras"
LARGURA = 6.3  # polegadas, a largura do texto (16 cm)

TINTA, TINTA2, MUDO, GRADE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
AZUL, LARANJA, AGUA = "#2a78d6", "#eb6834", "#1baf7a"
CINZA_ESCURO, CINZA_CLARO = "#52514e", "#bdbbb4"

plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 9,
    "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8.5,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": MUDO, "axes.linewidth": 0.6, "axes.labelcolor": TINTA,
    "xtick.color": TINTA2, "ytick.color": TINTA2, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
})

META = "baseline|-|-|meta"
# variante: (nome, cor, estilo de linha, marcador, espessura)
MODELOS = {
    META: ("Referência", MUDO, (0, (4, 2)), None, 1.3),
    "estrutura|texto|unico|meta": ("Estrutura", AGUA, "-", "^", 1.3),
    "tfidf|texto|unico|meta": ("TF-IDF", AZUL, "-", "o", 1.8),
    "e5|texto|unico|meta": ("e5", LARANJA, "-", "s", 1.3),
    "ft|texto|so_texto|-": ("Ajuste fino", CINZA_ESCURO, (0, (1, 1.5)), "D", 1.3),
}
CRITERIOS = {"texto principal": "Texto principal", "mérito": "Mérito"}


def virgula(x: float, casas: int = 1) -> str:
    s = f"{x:.{casas}f}"
    if float(s) == 0:
        s = s.lstrip("-")  # sem "-0,00"
    return s.replace(".", ",").replace("-", "−")


def eixo_decimal(ax, casas: int = 1, eixo: str = "y") -> None:
    fmt = FuncFormatter(lambda x, _: virgula(x, casas))
    (ax.yaxis if eixo == "y" else ax.xaxis).set_major_formatter(fmt)


def eixo_pct(ax) -> None:
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.0f}%"))


def grade(ax, eixo: str = "y") -> None:
    ax.grid(axis=eixo, color=GRADE, lw=0.6)
    ax.set_axisbelow(True)


def salvar(fig, nome: str) -> None:
    SAIDA.mkdir(parents=True, exist_ok=True)
    fig.savefig(SAIDA / f"res-{nome}.pdf")
    plt.close(fig)
    print(f"texto/figuras/res-{nome}.pdf")


def carregar_script(nome: str):
    """Importa um script numerado desta pasta (o nome começa com dígito, então não dá para usar import)."""
    caminho = Path(__file__).resolve().parent / nome
    spec = importlib.util.spec_from_file_location(caminho.stem, caminho)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- coeficientes
GRUPOS = [
    ("Campo do autor", "campo_autor", [("base", "Base do governo"), ("oposicao", "Oposição"), ("sem_campo", "Sem campo")]),
    ("Tipo de autor", "tipo_autor", [("deputado", "Deputado"), ("executivo", "Poder Executivo"), ("senador", "Senador")]),
    ("Tipo da proposição", "sigla", [("PL", "PL"), ("MPV", "MPV")]),
    ("Objeto votado", "objeto_votado", [("projeto", "Projeto original"), ("substitutivo", "Substitutivo"),
                                        ("subemenda_substitutiva", "Subemenda substitutiva"),
                                        ("mpv", "MPV original"), ("plv", "PLV")]),
]


def fig_coeficientes() -> None:
    princ = pd.read_csv(PROC / "p1_baseline_coeficientes.csv").query("modelo == 'meta_sem_taxa'")
    merito = pd.read_csv(PROC / "p1_tema_coeficientes.csv").query("modelo == 'meta_merito'")
    anos = sorted(princ["ano_teste"].unique())
    linhas = []  # (rótulo, variável, categoria) ou (grupo, None, None) para o cabeçalho
    for grupo, var, cats in GRUPOS:
        linhas.append((grupo, None, None))
        linhas += [(nome, var, cat) for cat, nome in cats]

    def matriz(d):
        m = np.full((len(linhas), len(anos)), np.nan)
        taxa = [None] * len(linhas)
        for i, (_, var, cat) in enumerate(linhas):
            if var is None:
                continue
            s = d[(d["variavel"] == var) & (d["categoria"] == cat)].set_index("ano_teste")
            m[i] = s["coef"].reindex(anos).to_numpy()
            taxa[i] = s.loc[max(anos), "taxa_treino"]  # treino do último modelo: 2015 a 2024
        return m, taxa

    paineis = [("Texto principal", *matriz(princ)), ("Mérito", *matriz(merito))]
    lim = max(np.nanmax(np.abs(m)) for _, m, _ in paineis)
    cmap = LinearSegmentedColormap.from_list(
        "divergente", ["#184f95", "#5598e7", "#cde2fb", "#f0efec", "#f7cfce", "#e34948", "#9c2423"])
    norm = TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim)

    fig = plt.figure(figsize=(LARGURA, 5.6))
    gs = fig.add_gridspec(1, 4, width_ratios=[7, 1.25, 7, 1.25], wspace=0.06)
    for k, (titulo, m, taxa) in enumerate(paineis):
        ax = fig.add_subplot(gs[0, 2 * k])
        ax.imshow(np.ma.masked_invalid(m), cmap=cmap, norm=norm, aspect="auto")
        for i, (rotulo, var, _) in enumerate(linhas):
            if var is None:
                continue
            for j in range(len(anos)):
                v = m[i, j]
                cor = "white" if abs(v) > 0.55 * lim else TINTA
                ax.text(j, i, virgula(v, 2), ha="center", va="center", fontsize=7.5, color=cor)
        ax.set_xticks(range(len(anos)), anos, fontsize=8.5)
        ax.xaxis.tick_top()
        ax.tick_params(length=0)
        ax.set_yticks(range(len(linhas)))
        if k == 0:
            ax.set_yticklabels([r for r, _, _ in linhas], fontsize=8.5)
            for i, (_, var, _) in enumerate(linhas):
                if var is None:
                    ax.get_yticklabels()[i].set_fontweight("bold")
                    ax.get_yticklabels()[i].set_color(TINTA)
        else:
            ax.set_yticklabels([])
        ax.set_title(titulo, pad=16)
        for s in ax.spines.values():
            s.set_visible(False)
        # coluna com a proporção de nominais no treino de 2015 a 2024, sem cor
        ax_t = fig.add_subplot(gs[0, 2 * k + 1], sharey=ax)
        ax_t.set_xlim(0, 1)
        for i, t in enumerate(taxa):
            if t is not None:
                ax_t.text(0.5, i, f"{virgula(100 * t, 1)}%", ha="center", va="center", fontsize=7.5, color=TINTA2)
        ax_t.set_title("Nominais\nno treino", fontsize=7, pad=4, color=TINTA2)
        ax_t.axis("off")
    cax = fig.add_axes([0.3, 0.035, 0.4, 0.018])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
    cb.set_label("Coeficiente (positivo: mais chance de votação nominal)", fontsize=7.5)
    cb.ax.tick_params(labelsize=7)
    cb.ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: virgula(x, 1)))
    cb.outline.set_visible(False)
    fig.subplots_adjust(bottom=0.12, top=0.9)
    salvar(fig, "coeficientes")


# ---------------------------------------------------------------- quintos
def fig_quintos() -> None:
    v = pd.read_parquet(PROC / "p1_votacoes.parquet").query("periodo == 'principal'")
    w = pd.read_parquet(PROC / "texto_estrutura.parquet").set_index("id")["palavras"]
    v = v.assign(palavras=v["id"].map(w))
    assert v["palavras"].notna().all()
    v["quinto"], bordas = pd.qcut(v["palavras"], 5, labels=False, retbins=True)
    taxa = pd.DataFrame({
        "Texto principal": 100 * v.groupby("quinto")["nominal"].mean(),
        "Mérito": 100 * v.groupby("quinto")["merito_nominal_mesmo_dia"].mean(),
    })
    b = [int(round(x)) for x in bordas]
    rotulos = [f"até {b[1]}"] + [f"{b[i] + 1} a {b[i + 1]}" for i in range(1, 4)] + [f"mais de {b[4]}"]
    print(f"  {len(v)} votações; positivas: {int(v['nominal'].sum())} e {int(v['merito_nominal_mesmo_dia'].sum())}")

    fig, ax = plt.subplots(figsize=(LARGURA, 2.5))
    x = np.arange(5)
    largura = 0.38
    for k, (crit, cor) in enumerate([("Texto principal", CINZA_ESCURO), ("Mérito", CINZA_CLARO)]):
        barras = ax.bar(x + (k - 0.5) * largura, taxa[crit], largura - 0.03, color=cor, label=crit)
        ax.bar_label(barras, labels=[f"{virgula(y, 0)}%" for y in taxa[crit]], fontsize=7, color=TINTA2, padding=1.5)
    ax.set_xticks(x, rotulos)
    ax.set_xlabel("Número de palavras do texto votado (quintos)")
    ax.set_ylabel("Votações nominais")
    eixo_pct(ax)
    grade(ax)
    ax.legend(frameon=False, loc="upper left")
    salvar(fig, "quintos")


# ---------------------------------------------------------------- AUROC por ano
def fig_auroc_ano() -> None:
    d = pd.read_csv(PROC / "p1_auroc_por_ano.csv")
    fig, axs = plt.subplots(1, 2, figsize=(LARGURA, 2.9), sharey=True)
    for ax, (rot, titulo) in zip(axs, CRITERIOS.items()):
        for v, (nome, cor, ls, mk, lw) in MODELOS.items():
            s = d[(d["rotulo"] == rot) & (d["variante"] == v)].sort_values("ano")
            ax.plot(s["ano"], s["auroc"], color=cor, ls=ls, lw=lw, marker=mk, ms=3.8, label=nome,
                    zorder=4 if v.startswith("tfidf") else 3)
        ax.axhline(0.5, color=MUDO, lw=0.7, zorder=1)
        ax.text(2018.75, 0.505, "acaso", fontsize=7, color=MUDO, va="bottom")
        ax.set_title(titulo)
        ax.set_xticks(range(2019, 2026))
        ax.set_xlim(2018.6, 2025.4)
        ax.set_ylim(0.38, 0.96)
        eixo_decimal(ax, 1)
        grade(ax)
    axs[0].set_ylabel("AUROC")
    h, rot = axs[0].get_legend_handles_labels()
    fig.legend(h, rot, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    salvar(fig, "auroc-ano")


# ---------------------------------------------------------------- 2025
def fig_2025() -> None:
    t = pd.read_parquet(PROC / "p1_texto_previsoes.parquet").drop_duplicates("id")[["id", "ano_teste", "nominal"]]
    w = pd.read_parquet(PROC / "texto_estrutura.parquet").set_index("id")["palavras"]
    t = t.assign(palavras=t["id"].map(w))
    mediana = t.groupby("ano_teste")["palavras"].transform("median")
    t["longo"] = t["palavras"] > mediana
    taxa = 100 * t.groupby(["ano_teste", "longo"])["nominal"].mean().unstack()
    print(taxa.round(1).to_string())

    fig, ax = plt.subplots(figsize=(LARGURA, 2.4))
    anos = taxa.index.to_numpy()
    largura = 0.38
    for k, (col, nome, cor) in enumerate([(False, "Até a mediana do ano", CINZA_CLARO),
                                          (True, "Acima da mediana do ano", CINZA_ESCURO)]):
        barras = ax.bar(anos + (k - 0.5) * largura, taxa[col], largura - 0.03, color=cor, label=nome)
        ax.bar_label(barras, labels=[f"{virgula(y, 0)}%" for y in taxa[col]], fontsize=7, color=TINTA2, padding=1.5)
    ax.set_xticks(anos)
    ax.set_ylabel("Votações nominais")
    eixo_pct(ax)
    grade(ax)
    ax.legend(frameon=False, loc="upper right", title="Número de palavras", title_fontsize=8)
    salvar(fig, "2025")


# ---------------------------------------------------------------- recortes
RECORTES = ["Teste completo", "Texto original", "Texto reescrito", "PL", "MPV", "Sem quase unânimes"]
NOME_RECORTE = {"Teste completo": "Todas as votações"}
COMBINADOS = ["estrutura|texto|unico|meta", "tfidf|texto|unico|meta", "e5|texto|unico|meta"]


def fig_recortes() -> None:
    r = pd.read_csv(PROC / "p1_recortes.csv")
    r = r[(r["comparado_com"] == META) & r["variante"].isin(COMBINADOS) & r["recorte"].isin(RECORTES)]
    fig, axs = plt.subplots(1, 2, figsize=(LARGURA, 3.4), sharey=True)
    y = {rc: i for i, rc in enumerate(RECORTES)}
    desloc = {v: d for v, d in zip(COMBINADOS, (-0.22, 0, 0.22))}
    for ax, (rot, titulo) in zip(axs, CRITERIOS.items()):
        s = r[r["rotulo"] == rot]
        for v in COMBINADOS:
            nome, cor, _, mk, _ = MODELOS[v]
            q = s[s["variante"] == v]
            yy = q["recorte"].map(y) + desloc[v]
            ax.errorbar(q["ganho"], yy, xerr=[q["ganho"] - q["ic_inf"], q["ic_sup"] - q["ganho"]], fmt=mk, ms=4,
                        color=cor, ecolor=cor, elinewidth=1.3, capsize=0, label=nome)
        ax.axvline(0, color=TINTA2, lw=0.8, zorder=1)
        for i in range(1, len(RECORTES)):
            ax.axhline(i - 0.5, color=GRADE, lw=0.6, zorder=0)
        if rot == "mérito":
            ax.text(0.0, y["Sem quase unânimes"], "  não se aplica", fontsize=7.5, color=MUDO, va="center")
        ax.set_title(titulo)
        ax.set_xlim(-0.2, 0.23)
        eixo_decimal(ax, 1, "x")
        ax.set_xlabel("Ganho de AUROC sobre a referência")
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    n = r[r["rotulo"] == "texto principal"].drop_duplicates("recorte").set_index("recorte")["n"]
    axs[0].set_yticks(range(len(RECORTES)),
                      [f"{NOME_RECORTE.get(rc, rc)}\n({n[rc]:,} votações)".replace(",", ".") for rc in RECORTES])
    axs[0].set_ylim(len(RECORTES) - 0.5, -0.5)
    h, rotulos = axs[0].get_legend_handles_labels()
    fig.legend(h, rotulos, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.55, -0.03))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    salvar(fig, "recortes")


# ---------------------------------------------------------------- percentis
GRUPOS_35 = [("disputada no principal", "Nominais no\nTexto principal", CINZA_ESCURO),
             ("mudou", "Nominais só\nno Mérito", LARANJA),
             ("continuou simbólica", "Simbólicas nos\ndois critérios", CINZA_CLARO)]


def fig_percentis() -> None:
    m35 = carregar_script("35_mudancas_rotulo_p1.py")
    t = m35.carregar()
    col = "principal#tfidf|texto|unico|meta"
    pct = 100 * t.groupby("ano_teste")[col].rank(pct=True)
    dados = [pct[t["grupo"] == g].to_numpy() for g, _, _ in GRUPOS_35]

    fig, ax = plt.subplots(figsize=(LARGURA, 2.6))
    bp = ax.boxplot(dados, orientation="horizontal", widths=0.55, patch_artist=True, showfliers=False,
                    medianprops={"color": TINTA, "lw": 1.2}, whiskerprops={"color": TINTA2, "lw": 0.8},
                    capprops={"color": TINTA2, "lw": 0.8})
    for caixa, (_, _, cor) in zip(bp["boxes"], GRUPOS_35):
        caixa.set(facecolor=cor, edgecolor=TINTA2, lw=0.8, alpha=0.85)
    for i, d in enumerate(dados, start=1):
        media = d.mean()
        ax.plot(media, i, marker="D", ms=4.5, color="white", mec=TINTA, mew=0.9, zorder=4)
        ax.text(media, i - 0.31, f"média {virgula(media, 0)}", ha="center", va="bottom", fontsize=7, color=TINTA2)
    ax.set_yticks(range(1, 4), [f"{nome} ({len(d)})" for (_, nome, _), d in zip(GRUPOS_35, dados)])
    ax.set_ylim(3.6, 0.4)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Percentil da previsão do TF-IDF entre as votações de teste do mesmo ano")
    grade(ax, "x")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    salvar(fig, "percentis")


FIGURAS = {"coeficientes": fig_coeficientes, "quintos": fig_quintos, "auroc-ano": fig_auroc_ano,
           "2025": fig_2025, "recortes": fig_recortes, "percentis": fig_percentis}

if __name__ == "__main__":
    for nome in sys.argv[1:] or FIGURAS:
        FIGURAS[nome]()
