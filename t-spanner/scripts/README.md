# Scripts

## Generate datasets

```bash
python -m tspanner generate-dataset dense 4 40 datasets/generated/dense
python -m tspanner generate-dataset sparse 4 40 datasets/generated/sparse
```

## Run algorithms on datasets

```bash
python scripts/run_dataset_suite.py \
  --dataset-glob "datasets/external/curated/*.txt" \
  --t-values 3,5 \
  --metrics-csv metrics/benchmarks/curated_results.csv
```

This writes:

- spanners to `artifacts/spanners/`
- per-run JSON to `metrics/runs/`
- a summary CSV to `metrics/benchmarks/`

## Benchmark and create plots

```bash
python -m tspanner benchmark \
  "datasets/generated/*/*.txt" \
  --t-values 3,5,7 \
  --out-csv metrics/benchmarks/benchmark.csv \
  --plots-dir artifacts/plots
```