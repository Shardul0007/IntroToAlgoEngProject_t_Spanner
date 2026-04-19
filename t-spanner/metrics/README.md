# Metrics

This project produces two kinds of measurement outputs:

- benchmark tables (CSV): easy to plot and compare
- per-run records (JSON): easy to debug and inspect

Folders:

- `benchmarks/`: CSV tables (each row is one algorithm run on one graph)
- `runs/`: per-run JSON payloads (the exact fields returned by the runner)
- `summaries/`: aggregated averages used in the report

Common fields:

- `algorithm`, `t`, `n`, `original_edges`, `total_edges`, `total_time_ms`
- `check_status`: `YES` / `NO` / `SKIPPED`
- `check_max_stretch`, `check_avg_stretch`, `check_violating_pairs`