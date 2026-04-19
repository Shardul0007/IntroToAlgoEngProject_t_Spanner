# External Dataset Terms

## Supported graph data format

Every dataset file in this project uses:

- first line: `n m`
- next `m` lines: `u v w`
- `u` and `v` are 1-indexed vertices
- `w` is positive edge weight

## Required assumptions

- Undirected weighted graph
- Positive weights only
- No self-loops required
- Multi-edges are allowed in source files but loaders keep minimum weight per pair

## Adding your own datasets

1. Put files in `datasets/external/`
2. Keep `.txt` format above
3. Run tests/benchmarks using dataset glob, e.g.:
   - `python scripts/run_dataset_suite.py --dataset-glob "datasets/external/*.txt" ...`

## Licensing/data governance checklist

Before committing external datasets, verify:

- redistribution rights are allowed
- citation requirements are documented
- private/sensitive data is removed
- dataset source URL and license are recorded

Use `datasets/external/README.md` to record source metadata.