"""Passo 1.5: proposição de cada votação do Plenário.

A proposição de uma votação é a do próprio id da votação: o id tem a forma
"<id da proposição>-<número>" (2253471-104 é a votação 104 da proposição
2253471). Isso resolve a D20 (votação ligada a mais de uma proposição):
- no texto principal e no mérito, a proposição do id está sempre entre as
  ligadas no arquivo votacoesProposicoes; quando há duas ligadas, é quase
  sempre a mensagem (MSC) junto com o decreto legislativo que a aprova;
- nos requerimentos, o arquivo costuma ligar o próprio requerimento (REQ),
  e o id aponta o projeto a que ele se refere, que é o que serve para juntar
  as votações de uma mesma proposição (D26, urgência anterior).

Exceção: quando a proposição do id é uma mensagem (MSC) ou um recurso (REC)
e há outra proposição ligada, vale a outra. A mensagem é aprovada na forma
de um decreto legislativo, e o recurso leva ao Plenário um projeto que
seria conclusivo nas comissões; nos dois casos o texto votado é o da outra.

Sigla, número, ano, título e ementa da proposição vêm do votacoesProposicoes
(a linha mais recente dela, porque a ementa pode ser atualizada). Votações
cuja proposição não aparece no arquivo ficam sem esses campos.

Entradas: dados/processados/votacoes_tipo.parquet (passo 1.4),
          dados/brutos/votacoes/votacoesProposicoes-*.csv (passo 1).
Saída: dados/processados/votacoes_proposicao.parquet

Uso:
    uv run python scripts/dados/05_vincular_proposicao.py
"""

import pandas as pd

from tcc.camara import RAIZ, ler_anual
from tcc.votacoes import GRUPOS

ENTRADA = RAIZ / "dados" / "processados" / "votacoes_tipo.parquet"
SAIDA = RAIZ / "dados" / "processados" / "votacoes_proposicao.parquet"
ANOS = range(2003, 2026)
CAMPOS = {"proposicao_siglaTipo": "sigla", "proposicao_numero": "numero", "proposicao_ano": "ano_prop",
          "proposicao_titulo": "titulo", "proposicao_ementa": "ementa"}


def main() -> None:
    vot = pd.read_parquet(ENTRADA)
    lig = pd.concat([ler_anual("votacoesProposicoes", a) for a in ANOS], ignore_index=True)
    lig = lig[~lig["proposicao_id"].isin(["", "0"])].drop_duplicates(["idVotacao", "proposicao_id"])

    vot["proposicao_id"] = vot["id"].str.split("-").str[0]
    n_ligadas = vot["id"].map(lig.groupby("idVotacao").size()).fillna(0).astype(int)
    pares = set(zip(lig["idVotacao"], lig["proposicao_id"]))
    id_entre_ligadas = pd.Series([(i, p) in pares for i, p in zip(vot["id"], vot["proposicao_id"])],
                                 index=vot.index)

    sigla_de = lig.drop_duplicates("proposicao_id").set_index("proposicao_id")["proposicao_siglaTipo"]
    envoltorio = vot["proposicao_id"].map(sigla_de).isin(["MSC", "REC"])
    outra = (lig[~lig["proposicao_siglaTipo"].isin(["MSC", "REC"])]
             .drop_duplicates("idVotacao").set_index("idVotacao")["proposicao_id"])
    troca = envoltorio & vot["id"].isin(outra.index)
    vot.loc[troca, "proposicao_id"] = vot.loc[troca, "id"].map(outra)

    meta = (lig.sort_values("data").drop_duplicates("proposicao_id", keep="last")
            .set_index("proposicao_id")[list(CAMPOS)].rename(columns=CAMPOS))
    vot = vot.join(meta, on="proposicao_id")
    vot.to_parquet(SAIDA, index=False)

    pd.set_option("display.width", 200)
    print("== proposições ligadas no arquivo, por grupo")
    print(pd.crosstab(vot["grupo"], n_ligadas.clip(upper=2).map({0: "nenhuma", 1: "uma", 2: "duas ou mais"}))
          .reindex(GRUPOS)[["nenhuma", "uma", "duas ou mais"]].to_string())
    com = n_ligadas > 0
    print("\n== proposição do id entre as ligadas (votações com alguma ligada)")
    print(id_entre_ligadas[com].groupby(vot.loc[com, "grupo"]).mean().reindex(GRUPOS).map("{:.1%}".format).to_string())

    tp = vot[vot["grupo"] == "texto_principal"]
    print("\n== texto principal por sigla da proposição")
    print(tp.groupby(tp["sigla"].fillna("(sem proposição)"))["nominal"]
          .agg(votacoes="size", nominais="sum").sort_values("votacoes", ascending=False).to_string())
    print(f"\nMSC ou REC trocadas pela outra proposição ligada: {troca.sum()} votações "
          f"({(troca & (vot['grupo'] == 'texto_principal')).sum()} de texto principal)")
    sem = vot["sigla"].isna()
    print(f"\nSem dados da proposição: {sem.sum()} votações ({(sem & (vot['grupo'] == 'texto_principal')).sum()} de texto principal)")
    print(f"Salvo em {SAIDA.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
