# Texto do TCC

Manuscrito em LaTeX de Rafael Rost da Rosa, Engenharia de Computação/UFRGS.

## Template

Classe `infufrgs` obtida de <https://github.com/schnorr/infufrgs> no commit `a508fea9b990fe3fe1ef8e5df2345ca668d3d60f` (05/11/2026). A classe é distribuída sob a LaTeX Project Public License 1.3c; a licença acompanha esta pasta em `INFUFRGS-COPYING`.

A cópia local contém uma única adaptação de portabilidade: com XeLaTeX ou
LuaLaTeX, usa Times New Roman quando TeX Gyre Termes não estiver instalada. Em
ambientes TeX completos, a fonte original continua sendo usada.

## Compilação

```text
pdflatex tcc
bibtex tcc
pdflatex tcc
pdflatex tcc
```

O template recomenda TeX Live 2021 ou posterior e requer `abntex2cite`.

## Organização

- `tcc.tex`: metadados e ordem dos capítulos;
- `capitulos/`: texto do manuscrito;
- `figuras/`: figuras exportadas de forma reproduzível;
- `referencias.bib`: referências conferidas nas fontes originais.

O título, a data, as palavras-chave e os resumos ainda são provisórios.

## Revisão dos capítulos

Os arquivos em [rascunhos/](rascunhos/) são as cópias de trabalho em Markdown. Use-os para acompanhar e editar a redação em revisão.

O PDF segue os capítulos incluídos em [tcc.tex](tcc.tex): a introdução e a fundamentação estão incluídas. Os demais arquivos em [capitulos/](capitulos/) são rascunhos preliminares. As versões em revisão da introdução e da fundamentação ficam em [rascunhos/](rascunhos/); ao aprovar novas mudanças, atualize também os capítulos em LaTeX.
