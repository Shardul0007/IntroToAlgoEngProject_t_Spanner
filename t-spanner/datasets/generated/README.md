# Generated Datasets

This directory contains auto-generated synthetic graphs.

- `dense/`: dense random weighted connected graphs (Erdős–Rényi-style + random tree scaffold)
- `sparse/`: sparse random weighted connected graphs (target average degree + tree scaffold)
- `geometric_knn/`: random geometric k-nearest-neighbor graphs with Euclidean-like weights
- `small_world/`: Watts–Strogatz small-world graphs
- `scale_free/`: Barabási–Albert preferential attachment (scale-free) graphs
- `sbm/`: stochastic block model (community structure) graphs
- `grid/`, `grid_diag/`: 2D grid graphs (optionally with diagonals)

Use:

```bash
python -m tspanner generate-dataset dense 4 40 datasets/generated/dense
python -m tspanner generate-dataset sparse 4 40 datasets/generated/sparse
```

To generate a large, diverse batch across families and sizes:

```bash
python scripts/generate_dataset_sweep.py \
	--out-root datasets/generated \
	--families dense,sparse,geometric_knn,small_world,scale_free,sbm,grid \
	--n-values 30,50,80,120 \
	--count 5 \
	--seed 1
```