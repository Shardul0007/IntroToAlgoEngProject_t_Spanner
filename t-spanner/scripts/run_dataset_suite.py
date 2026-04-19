from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from tspanner.graph import read_graph, write_graph
from tspanner.runner import ALGORITHM_NAMES, run_algorithm


def parse_csv_list(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run t-spanner algorithms on dataset graphs")
    parser.add_argument("--dataset-glob", required=True, help="e.g. datasets/generated/sparse/*.txt")
    parser.add_argument(
        "--algorithms",
        default="baswana_sen,distributed,external_memory,parallel_crcw,greedy_althofer,thorup_zwick_like",
        help="comma-separated algorithm list",
    )
    parser.add_argument("--t-values", default="3,5,7", help="comma-separated t values")
    parser.add_argument("--seed", type=int, default=1, help="base random seed")
    parser.add_argument("--metrics-csv", default="metrics/benchmarks/dataset_suite.csv", help="output csv")
    parser.add_argument("--metrics-json-dir", default="metrics/runs/details", help="per-run json output dir")
    parser.add_argument("--spanner-dir", default="artifacts/spanners", help="where spanner graph outputs are written")

    args = parser.parse_args()

    dataset_paths = sorted(Path().glob(args.dataset_glob))
    if not dataset_paths:
        raise SystemExit(f"No graph files matched: {args.dataset_glob}")

    algorithms = parse_csv_list(args.algorithms)
    for algo in algorithms:
        if algo not in ALGORITHM_NAMES:
            raise SystemExit(f"Unknown algorithm: {algo}")

    t_values = [int(v) for v in parse_csv_list(args.t_values)]

    metrics_json_dir = Path(args.metrics_json_dir)
    metrics_json_dir.mkdir(parents=True, exist_ok=True)
    spanner_dir = Path(args.spanner_dir)
    spanner_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []

    run_id = 0
    for graph_idx, graph_path in enumerate(dataset_paths):
        graph = read_graph(graph_path)
        for t in t_values:
            for algo_idx, algo in enumerate(algorithms):
                seed = args.seed + 1000 * graph_idx + 100 * algo_idx + t
                spanner, metrics = run_algorithm(algo, graph, t=t, seed=seed)

                base = f"{graph_path.stem}.t{t}.{algo}"
                spanner_path = spanner_dir / f"{base}.txt"
                metrics_path = metrics_json_dir / f"{base}.json"

                write_graph(spanner, spanner_path)
                with metrics_path.open("w", encoding="utf-8") as handle:
                    json.dump(metrics, handle, indent=2)

                row = {
                    "run_id": run_id,
                    "dataset": str(graph_path),
                    "algorithm": algo,
                    "t": t,
                    "seed": seed,
                    "spanner_path": str(spanner_path),
                    "metrics_path": str(metrics_path),
                    **metrics,
                }
                rows.append(row)
                run_id += 1

                status = metrics.get("check_status")
                mx = metrics.get("check_max_stretch")
                print(f"[{run_id}] {graph_path.name} t={t} algo={algo} status={status} max_stretch={mx}")

    csv_path = Path(args.metrics_csv)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        fieldnames = sorted({key for row in rows for key in row.keys()})
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    print(f"wrote {len(rows)} rows to {csv_path}")


if __name__ == "__main__":
    main()