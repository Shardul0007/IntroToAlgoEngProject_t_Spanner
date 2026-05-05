# t-spanner

Clean project layout for benchmarking weighted `t`-spanner algorithms.

## What is in scope

Algorithms:

- `greedy_althofer`
- `baswana_sen`
- `external_memory`
- `distributed`
- `parallel`
- `three_spanner`

Graph families used by the benchmark workflow:

- tree graphs
- complete graphs
- Erdős–Rényi graphs
- grid graphs

## Directory structure

```text
t-spanner/
├── run.sh
├── README.md
├── requirements.txt
├── pytest.ini
├── code/
├── results/
├── report/
└── tests/
```

Meaning:

- `run.sh`: the only user-facing benchmark entrypoint
- `code/`: algorithm implementations and internal benchmark driver
- `results/`: generated output directory
- `report/`: LaTeX report source
- `tests/`: automated checks

## How to run

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Run the full benchmark suite:

```bash
./run.sh
```

This generates:

- input graphs in `results/graphs/`
- output spanners in `results/spanners/`
- per-run JSON in `results/metrics/`
- CSV summaries in `results/csv/`
- plots in `results/plots/`
- run metadata in `results/manifest.json`

Pass custom options to the same script:

```bash
./run.sh --n-values 16,32 --t-values 1,1.5,2,3,5,10 --graphs-per-family 2
```

If you do not pass `--n-values`, the benchmark now uses a family-aware practical size profile by default:

- tree, grid, and Erdos-Renyi families scale up to `512` vertices
- complete graphs stay capped at `64` vertices
- Erdos-Renyi graphs are density-capped at larger `n` so the full suite stays practical in Python

Run tests:

```bash
python -m pytest -q
```

Correctness is checked automatically during `run.sh` runs (see `check_status` and `check_max_stretch` in the generated `results/metrics/*.json`).

Build the report manually if you use LaTeX tools locally:

```bash
cd report
pdflatex main.tex
```

## Internal Python files

These are not meant to be run directly in normal use:

- `code/greedy/spanner_greedy.py`: Althöfer greedy baseline
- `code/baswana_sen/spanner_baswana.py`: Baswana-Sen implementation
- `code/baswana_sen/distributed.py`: distributed simulation wrapper
- `code/baswana_sen/external_memory.py`: external-memory simulation wrapper
- `code/baswana_sen/parallel.py`: CRCW PRAM simulation wrapper
- `code/three_spanner/spanner_three.py`: Baswana-Sen style 3-spanner construction
- `code/runner/results_suite_impl.py`: benchmark driver used by `run.sh`
- `code/checker/checker.py`: shared correctness logic
