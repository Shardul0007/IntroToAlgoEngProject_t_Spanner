from __future__ import annotations

import argparse
import csv
import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

from generators import (
    generate_barabasi_albert_graph,
    generate_complete_graph,
    generate_erdos_renyi_graph,
    generate_grid_graph,
    generate_tree_graph,
    generate_watts_strogatz_graph,
)
from utils.graph import WeightedGraph, write_graph
from utils.plotting import create_standard_plots
from .runner import ALGORITHM_NAMES, run_algorithm


@dataclass(frozen=True)
class FamilySpec:
    name: str
    graph_count: int


def parse_csv_ints(value: str) -> list[int]:
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def parse_csv_floats(value: str) -> list[float]:
    return [float(part.strip()) for part in value.split(",") if part.strip()]


def _safe_probability_label(value: float) -> str:
    return str(value).replace(".", "p")


def _build_family_graph(
    family: str,
    n: int,
    sample_idx: int,
    seed: int,
    erdos_probabilities: list[float],
    w_min: int,
    w_max: int,
) -> tuple[str, WeightedGraph]:
    if family == "trees":
        graph = generate_tree_graph(n=n, w_min=w_min, w_max=w_max, seed=seed)
        return f"tree-n{n}-sample{sample_idx}", graph
    if family == "complete_graphs":
        graph = generate_complete_graph(n=n, w_min=w_min, w_max=w_max, seed=seed)
        return f"complete-n{n}-sample{sample_idx}", graph
    if family == "erdos_renyi":
        probability = erdos_probabilities[(sample_idx - 1) % len(erdos_probabilities)]
        graph = generate_erdos_renyi_graph(n=n, p=probability, w_min=w_min, w_max=w_max, seed=seed)
        label = _safe_probability_label(probability)
        return f"erdos_renyi-n{n}-p{label}-sample{sample_idx}", graph
    if family == "grid_graphs":
        graph = generate_grid_graph(n=n, w_min=w_min, w_max=w_max, seed=seed)
        return f"grid-n{n}-sample{sample_idx}", graph
    if family == "barabasi_albert":
        m_attach = max(1, min(4, n // 8 if n >= 8 else 2))
        graph = generate_barabasi_albert_graph(n=n, m_attach=m_attach, w_min=w_min, w_max=w_max, seed=seed)
        return f"barabasi_albert-n{n}-m{m_attach}-sample{sample_idx}", graph
    if family == "watts_strogatz":
        k_nearest = max(2, min(8, (n // 6) * 2 if n >= 6 else 4))
        if k_nearest % 2 == 1:
            k_nearest -= 1
        rewiring_prob = 0.2
        graph = generate_watts_strogatz_graph(
            n=n,
            k_nearest=k_nearest,
            rewiring_prob=rewiring_prob,
            w_min=w_min,
            w_max=w_max,
            seed=seed,
        )
        return f"watts_strogatz-n{n}-k{k_nearest}-p{_safe_probability_label(rewiring_prob)}-sample{sample_idx}", graph
    raise ValueError(f"unknown family '{family}'")


def _write_csv(rows: list[dict[str, object]], out_path: Path) -> None:
    if not rows:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row.keys()})
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _clean_output_root(out_root: Path) -> None:
    if not out_root.exists():
        return
    for child in out_root.iterdir():
        if child.name == ".gitkeep":
            continue
        if child.is_dir():
            shutil.rmtree(child)
        else:
            child.unlink()


def run_results_suite(
    out_root: Path,
    n_values: list[int],
    t_values: list[int],
    graphs_per_family: int,
    erdos_probabilities: list[float],
    seed: int,
    w_min: int,
    w_max: int,
    clean: bool,
) -> None:
    if clean and out_root.exists():
        _clean_output_root(out_root)

    graphs_dir = out_root / "graphs"
    spanners_dir = out_root / "spanners"
    metrics_dir = out_root / "metrics"
    csv_dir = out_root / "csv"
    plots_dir = out_root / "plots"
    manifest_path = out_root / "manifest.json"

    family_specs = [
        FamilySpec(name="trees", graph_count=graphs_per_family),
        FamilySpec(name="complete_graphs", graph_count=graphs_per_family),
        FamilySpec(name="erdos_renyi", graph_count=graphs_per_family),
        FamilySpec(name="grid_graphs", graph_count=graphs_per_family),
        FamilySpec(name="barabasi_albert", graph_count=graphs_per_family),
        FamilySpec(name="watts_strogatz", graph_count=graphs_per_family),
    ]

    all_rows: list[dict[str, object]] = []
    plot_outputs: dict[str, list[str]] = {}
    manifest = {
        "algorithms": list(ALGORITHM_NAMES),
        "families": [asdict(spec) for spec in family_specs],
        "n_values": n_values,
        "t_values": t_values,
        "erdos_probabilities": erdos_probabilities,
        "seed": seed,
        "w_min": w_min,
        "w_max": w_max,
    }

    for family_idx, spec in enumerate(family_specs):
        family_rows: list[dict[str, object]] = []
        family_graph_dir = graphs_dir / spec.name
        family_spanner_dir = spanners_dir / spec.name
        family_metrics_dir = metrics_dir / spec.name
        family_graph_dir.mkdir(parents=True, exist_ok=True)
        family_spanner_dir.mkdir(parents=True, exist_ok=True)
        family_metrics_dir.mkdir(parents=True, exist_ok=True)

        for n_idx, n in enumerate(n_values):
            for sample_idx in range(1, spec.graph_count + 1):
                graph_seed = seed + 10000 * family_idx + 1000 * n_idx + sample_idx
                base_name, graph = _build_family_graph(
                    family=spec.name,
                    n=n,
                    sample_idx=sample_idx,
                    seed=graph_seed,
                    erdos_probabilities=erdos_probabilities,
                    w_min=w_min,
                    w_max=w_max,
                )
                graph_path = family_graph_dir / f"{base_name}.txt"
                write_graph(graph, graph_path)

                for algo_idx, algorithm in enumerate(ALGORITHM_NAMES):
                    for t in t_values:
                        run_seed = graph_seed + 100 * algo_idx + t
                        spanner, metrics = run_algorithm(algorithm, graph, t=t, seed=run_seed)

                        stem = f"{base_name}.t{t}.{algorithm}"
                        spanner_path = family_spanner_dir / f"{stem}.txt"
                        metrics_path = family_metrics_dir / f"{stem}.json"
                        write_graph(spanner, spanner_path)
                        with metrics_path.open("w", encoding="utf-8") as handle:
                            json.dump(metrics, handle, indent=2)

                        row = {
                            "family": spec.name,
                            "graph_name": base_name,
                            "graph_path": str(graph_path),
                            "spanner_path": str(spanner_path),
                            "metrics_path": str(metrics_path),
                            "algorithm": algorithm,
                            "t": t,
                            "seed": run_seed,
                            **metrics,
                        }
                        family_rows.append(row)
                        all_rows.append(row)
                        print(
                            f"[{spec.name}] graph={base_name} t={t} algo={algorithm} "
                            f"status={metrics.get('check_status')} max_stretch={metrics.get('check_max_stretch')}"
                        )

        family_csv_path = csv_dir / f"{spec.name}.csv"
        _write_csv(family_rows, family_csv_path)
        outputs = create_standard_plots(csv_path=family_csv_path, out_dir=plots_dir / spec.name)
        plot_outputs[spec.name] = [str(path) for path in outputs]

    all_csv_path = csv_dir / "all_families.csv"
    _write_csv(all_rows, all_csv_path)
    outputs = create_standard_plots(csv_path=all_csv_path, out_dir=plots_dir / "all_families")
    plot_outputs["all_families"] = [str(path) for path in outputs]

    manifest["plot_outputs"] = plot_outputs
    out_root.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)

    print(f"wrote combined csv to {all_csv_path}")
    print(f"wrote manifest to {manifest_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark all retained t-spanner algorithms on tree, complete, and Erdos-Renyi graphs."
    )
    parser.add_argument("--out-root", default="results", help="results output directory")
    parser.add_argument("--n-values", default="16,32,64", help="comma-separated graph sizes")
    parser.add_argument("--t-values", default="3,5,7", help="comma-separated stretch values")
    parser.add_argument("--graphs-per-family", type=int, default=3, help="graphs per family and graph size")
    parser.add_argument(
        "--erdos-probabilities",
        default="0.15,0.25,0.4",
        help="comma-separated Erdos-Renyi edge probabilities cycled across samples",
    )
    parser.add_argument("--seed", type=int, default=1, help="base random seed")
    parser.add_argument("--w-min", type=int, default=1, help="minimum edge weight")
    parser.add_argument("--w-max", type=int, default=100, help="maximum edge weight")
    parser.add_argument("--clean", action="store_true", help="remove previous generated results first")
    args = parser.parse_args()

    run_results_suite(
        out_root=Path(args.out_root),
        n_values=parse_csv_ints(args.n_values),
        t_values=parse_csv_ints(args.t_values),
        graphs_per_family=args.graphs_per_family,
        erdos_probabilities=parse_csv_floats(args.erdos_probabilities),
        seed=args.seed,
        w_min=args.w_min,
        w_max=args.w_max,
        clean=args.clean,
    )


if __name__ == "__main__":
    main()
