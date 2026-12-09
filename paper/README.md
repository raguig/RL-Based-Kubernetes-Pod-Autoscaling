# Paper (Overleaf project)

- `main.tex` - the paper (IEEEtran conference). Compile with pdfLaTeX.
- `figures/` - figure PDFs used by `main.tex`.
- `scripts/` - scripts that produced every number and figure (run from the repository root):
  1. `python -X utf8 paper/scripts/eval_all.py paper/results/results.json`
  2. `python -X utf8 paper/scripts/hpa_low.py paper/results/results.json paper/scripts`
  3. `python -X utf8 paper/scripts/stats.py paper/results/results.json paper/results/stats.json`
  4. `python -X utf8 paper/scripts/actor_diag.py paper/results/diag.json`
  5. `python -X utf8 paper/scripts/make_figs.py paper/results/results.json paper/figures`
- `results/` - raw outputs of those scripts.
