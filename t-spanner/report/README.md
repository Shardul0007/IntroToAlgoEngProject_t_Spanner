# Report

Main source: `main.tex`

Includes:

- project cover page (IAE Project, Project 7, team names)
- table of contents and index-ready entries
- algorithm sections (Baswana-Sen + Section 5 variants)
- baseline comparison discussion
- embedded generated plots
- benchmark table from generated metrics
- proof/notes in `notes/`

Compile (when TeX is installed):

```bash
pdflatex main.tex
makeindex main
pdflatex main.tex
pdflatex main.tex
```