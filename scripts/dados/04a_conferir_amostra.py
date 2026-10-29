"""Passo 1.4a: ferramenta de terminal para classificar a amostra à mão.

Mostra uma votação por vez (data e descrição, sem a classe da regra) e
pede a classe por número. Cada resposta é gravada na hora em
dados/manuais/amostra_tipo.csv, então dá para parar e continuar depois:
a ferramenta recomeça na primeira votação sem classe.

Comandos, em vez do número da classe:
  o  escrever uma observação para a votação atual (dúvida, caso estranho)
  v  voltar para a anterior (para corrigir)
  p  pular por enquanto
  s  sair (o que já foi feito fica salvo)

Precisa da amostra gerada pelo passo 1.4 (scripts/dados/04_classificar_tipo.py).
Depois, rode o passo 1.4b (scripts/dados/04b_comparar_amostra.py).

Uso:
    uv run python scripts/dados/04a_conferir_amostra.py
"""

import textwrap

import pandas as pd

from tcc.camara import RAIZ

AMOSTRA = RAIZ / "dados" / "manuais" / "amostra_tipo.csv"

# (classe, quando usar) na ordem em que aparecem no menu
CLASSES = [
    ("texto_principal", "projeto inteiro: texto-base, substitutivo, PLV de MP, aglutinativa ou substitutiva global, PEC 1º turno"),
    ("pec_2turno", "PEC em segundo turno"),
    ("senado", "emendas ou substitutivo do Senado ao projeto da Câmara"),
    ("urgencia", "pedido de urgência ou mudança de regime de tramitação"),
    ("requerimento", "outros requerimentos: retirada de pauta, adiamento, destaque, interstício"),
    ("preliminar_mp", "apreciação preliminar ou pressupostos de MP"),
    ("destaque_emenda", "emenda, destaque ou trecho: 'mantido o texto', 'suprimido', 'DTQ'"),
    ("redacao_final", "redação final"),
    ("recurso", "recurso"),
    ("outro", "nada acima: preferência, mensagem, indicação, eleição..."),
]


def menu() -> str:
    linhas = [f"  {i} {nome:<16} {ajuda}" for i, (nome, ajuda) in enumerate(CLASSES)]
    return "\n".join(linhas) + "\n  o observação · v voltar · p pular · s sair"


def salvar(a: pd.DataFrame) -> None:
    a.to_csv(AMOSTRA, index=False, encoding="utf-8-sig")


def main() -> None:
    if not AMOSTRA.exists():
        raise SystemExit("Amostra não encontrada. Rode antes: uv run python scripts/dados/04_classificar_tipo.py")
    a = pd.read_csv(AMOSTRA, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    pendentes = [i for i in a.index if a.at[i, "classe_manual"] == ""]
    if not pendentes:
        print("Todas as votações já têm classe. Para revisar uma, edite o CSV ou apague a classe dela.")
        return
    historico = []
    i = pendentes[0]
    while i is not None:
        feitas = (a["classe_manual"] != "").sum()
        print("\n" + "=" * 100)
        print(f"[{feitas}/{len(a)} feitas]  votação {i + 1} de {len(a)}  ·  {a.at[i, 'data']}  ·  id {a.at[i, 'id']}")
        if a.at[i, "classe_manual"]:
            print(f"(classe atual: {a.at[i, 'classe_manual']})")
        print()
        print(textwrap.fill(a.at[i, "descricao"], width=100))
        if a.at[i, "observacao"]:
            print(f"\nobservação: {a.at[i, 'observacao']}")
        print("\n" + menu())
        r = input("> ").strip().lower()
        if r == "s":
            break
        if r == "o":
            a.at[i, "observacao"] = input("observação: ").strip()
            salvar(a)
            continue
        if r == "v":
            if historico:
                i = historico.pop()
            else:
                print("(não há anterior)")
            continue
        if r == "p" or (r.isdigit() and int(r) < len(CLASSES)):
            if r != "p":
                a.at[i, "classe_manual"] = CLASSES[int(r)][0]
                salvar(a)
            historico.append(i)
            restantes = [j for j in a.index if a.at[j, "classe_manual"] == "" and j != i]
            depois = [j for j in restantes if j > i]
            i = (depois or restantes or [None])[0]
            continue
        print("(resposta não reconhecida)")
    salvar(a)
    faltam = (a["classe_manual"] == "").sum()
    print(f"\nSalvo em {AMOSTRA.relative_to(RAIZ)}. Faltam {faltam}.")
    if not faltam:
        print("Agora rode: uv run python scripts/dados/04b_comparar_amostra.py")


if __name__ == "__main__":
    main()
