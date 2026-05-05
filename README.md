# t-spanner

Benchmarking workflow for weighted $t$-spanner algorithms, primarily focusing on the randomized Baswana-Sen constructions.

## Codebase Structure

```text
t-spanner/
├── run.sh             # Main benchmark entrypoint
├── requirements.txt   # Python dependencies
├── code/              # Implementations and benchmark driver
│   ├── greedy/        # Althöfer greedy baseline
│   ├── baswana_sen/   # Baswana-Sen algorithms (standard, distributed, external memory, parallel)
│   ├── three_spanner/ # Dedicated 3-spanner construction
│   ├── checker/       # Spanner correctness checking logic
│   └── runner/        # Pipeline orchestration
├── results/           # Generated metrics, graphs, CSVs, and plots
└── tests/             # Automated test suite
```

## How to Run

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the full benchmark suite:**
   ```bash
   ./run.sh
   ```
   *This automatically generates graphs, runs the spanners, checks stretch/correctness, and outputs CSV reports and plots to the `results/` directory.*