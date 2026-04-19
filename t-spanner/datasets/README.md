# Datasets

This repo separates **input graphs** from **outputs**.

## Input graphs

- `external/`: graphs you downloaded or typed by hand.
  - Put licensing/source info in `datasets/external/README.md`.
  - Small starter graphs live in `datasets/external/curated/`.
- `generated/`: graphs produced by this repo’s generators.

All graphs use the same text format:

```
n m
u v w
...
```

Vertices are 1-indexed and weights are positive.

## Outputs

Spanners and plots are not stored here.

- Spanner graph outputs: `artifacts/spanners/`
- Plots: `artifacts/plots/`
- Metric tables: `metrics/`
