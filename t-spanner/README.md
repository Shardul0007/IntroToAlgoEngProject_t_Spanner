# t-spanner

Clean project layout for benchmarking weighted `t`-spanner algorithms.

## What is in scope

Algorithms:

- `greedy_althofer`
- `baswana_sen`
- `external_memory`
- `distributed`
- `parallel`

Graph families used by the benchmark workflow:

- tree graphs
- complete graphs
- Erdős–Rényi graphs

## Directory structure

```text
t-spanner/
├── run.sh
├── README.md
├── requirements.txt
├── pyproject.toml
├── code/tspanner/
├── correctness/
├── results/
├── report/
└── tests/
```

Meaning:

- `run.sh`: the only user-facing benchmark entrypoint
- `code/tspanner/`: algorithm implementations and internal benchmark driver
- `results/`: generated output directory
- `report/`: LaTeX report source
- `tests/`: automated checks

## How to run

Install dependencies:

```bash
python3 -m pip install -r requirements.txt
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
./run.sh --n-values 16,32 --t-values 3,5 --graphs-per-family 2
```

Run tests:

```bash
python3 -m pytest -q
```

Run the correctness checker manually:

```bash
python3 correctness/floyd_warshall_checker.py \
  --original results/graphs/trees/tree-n16-sample1.txt \
  --spanner results/spanners/trees/tree-n16-sample1.t3.greedy_althofer.txt \
  --t 3
```

Build the report manually if you use LaTeX tools locally:

```bash
cd report
pdflatex main.tex
```

## Internal Python files

These are not meant to be run directly in normal use:

- `code/tspanner/spanner_greedy.py`: Althöfer greedy baseline
- `code/tspanner/spanner_baswana.py`: Baswana-Sen implementation
- `code/tspanner/distributed.py`: distributed simulation wrapper
- `code/tspanner/external_memory.py`: external-memory simulation wrapper
- `code/tspanner/parallel.py`: CRCW PRAM simulation wrapper
- `code/tspanner/results_suite.py`: benchmark driver used by `run.sh`
- `code/tspanner/checker.py`: shared correctness logic
