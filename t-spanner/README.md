# t-spanner

IAE Project workspace for implementing and evaluating weighted `t`-spanner constructions.

## What is implemented

- Baswana-Sen randomized weighted `(2k-1)`-spanner construction (`t >= 3`)
- Dense and sparse graph generators
- Section 5.1 distributed simulation (round/message metrics)
- Section 5.2 external-memory simulation (scan/sort/I/O metrics)
- Section 5.3 parallel CRCW PRAM simulation (parallel step/work metrics)
- Baselines:
  - Althofer et al. greedy exact baseline
  - Thorup-Zwick-inspired baseline (then repaired to exact `t`-spanner)
- Correctness checking:
  - Python checker (`Floyd-Warshall`/`Dijkstra` hybrid)
  - C++ checker (`correctness/checker.cpp`) with JSON stats output
- Benchmark scripts, CSV metrics, and generated comparison plots
- Proof/math notes and a full LaTeX report source

## Directory layout

- `code/` source code package (the `tspanner` Python package)
- `tests/` pytest unit tests
- `scripts/` runnable scripts for dataset generation variants and batch runs
- `datasets/` input graphs (`external/` and `generated/`)
- `artifacts/` outputs (plots and exported spanners)
- `metrics/` CSV/JSON metrics (benchmarks, per-run, summaries)
- `correctness/` Python and C++ correctness checkers
- `docs/` dataset terms/licensing notes
- `report/` LaTeX report and figures

Notes/proofs live under `report/notes/`.

## Setup

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
```

## Quick start

Generate a dense graph:

```bash
python -m tspanner generate-graph dense 30 datasets/generated/manual/my_dense.txt --density 0.7 --seed 11
```

Run Baswana-Sen on a graph:

```bash
python -m tspanner run baswana_sen datasets/generated/manual/my_dense.txt 5 artifacts/runs --seed 7
```

Check correctness (Python checker):

```bash
python correctness/floyd_warshall_checker.py \
  --original datasets/generated/manual/my_dense.txt \
  --spanner artifacts/runs/my_dense.baswana_sen.spanner.txt \
  --t 5
```

Run unit tests:

```bash
python -m pytest -q
```

Benchmark and generate plots:

```bash
python -m tspanner benchmark \
  "datasets/generated/*/*.txt" \
  --t-values 3,5,7 \
  --out-csv metrics/benchmarks/benchmark.csv \
  --plots-dir artifacts/plots
```

## Report

LaTeX source is at `report/main.tex`.

Compile locally when TeX is available:

```bash
cd report
pdflatex main.tex
makeindex main
pdflatex main.tex
pdflatex main.tex
```

(`pdflatex` is not installed in this environment right now, so the report source is provided and ready to compile.)