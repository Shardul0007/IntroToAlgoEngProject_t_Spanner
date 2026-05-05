from __future__ import annotations

import argparse
import csv
import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

from generators import (
    generate_complete_graph,
    generate_erdos_renyi_graph,
    generate_grid_graph,
    generate_tree_graph,
)
from utils.graph import WeightedGraph, write_graph
from utils.plotting import create_standard_plots
from utils.complexity import stretch_from_k
from .runner import ALGORITHM_NAMES, run_algorithm


@dataclass(frozen=True)
class FamilySpec:
    name: str
    graph_count: int
    n_values: tuple[int, ...]


def parse_csv_ints(value: str) -> list[int]:
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def parse_csv_floats(value: str) -> list[float]:
    return [float(part.strip()) for part in value.split(",") if part.strip()]


def _safe_probability_label(value: float) -> str:
    return str(value).replace(".", "p")


def _safe_k_label(value: int) -> str:
    return str(int(value))


def _family_n_values_for_profile(profile: str) -> dict[str, tuple[int, ...]]:
    legacy = {
        "trees": (16, 32, 64),
        "complete_graphs": (16, 32, 64),
        "erdos_renyi": (16, 32, 64),
        "grid_graphs": (16, 32, 64),
    }
    practical = {
        "trees": (64, 128, 256, 512),
        "complete_graphs": (16, 24, 32, 48, 64),
        "erdos_renyi": (64, 128, 256, 512),
        "grid_graphs": (64, 128, 256, 512),
    }
    max_practical = {
        "trees": (64, 128, 256, 512, 1024),
        "complete_graphs": (16, 24, 32, 48, 64, 80),
        "erdos_renyi": (64, 128, 256, 512, 768),
        "grid_graphs": (64, 128, 256, 512, 1024),
    }
    profiles = {
        "legacy": legacy,
        "practical": practical,
        "max_practical": max_practical,
    }
    if profile not in profiles:
        raise ValueError(f"unknown size profile '{profile}'")
    return profiles[profile]


def _build_family_specs(
    graphs_per_family: int,
    n_values: list[int] | None,
    size_profile: str,
) -> list[FamilySpec]:
    family_order = [
        "trees",
        "complete_graphs",
        "erdos_renyi",
        "grid_graphs",
    ]
    default_n_values = _family_n_values_for_profile(size_profile)
    shared_n_values = tuple(n_values or [])
    specs = []
    for family_name in family_order:
        family_n_values = shared_n_values if shared_n_values else default_n_values[family_name]
        specs.append(FamilySpec(name=family_name, graph_count=graphs_per_family, n_values=family_n_values))
    return specs


def _effective_erdos_probability(base_probability: float, n: int, max_expected_degree: float) -> float:
    if n <= 1:
        return 0.0
    return min(base_probability, max_expected_degree / float(n - 1))


def _build_family_graph(
    family: str,
    n: int,
    sample_idx: int,
    seed: int,
    erdos_probabilities: list[float],
    erdos_max_expected_degree: float,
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
        effective_probability = _effective_erdos_probability(probability, n, erdos_max_expected_degree)
        graph = generate_erdos_renyi_graph(
            n=n,
            p=effective_probability,
            w_min=w_min,
            w_max=w_max,
            seed=seed,
        )
        label = _safe_probability_label(effective_probability)
        return f"erdos_renyi-n{n}-p{label}-sample{sample_idx}", graph
    if family == "grid_graphs":
        graph = generate_grid_graph(n=n, w_min=w_min, w_max=w_max, seed=seed)
        return f"grid-n{n}-sample{sample_idx}", graph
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
    n_values: list[int] | None,
    k_values: list[int],
    graphs_per_family: int,
    erdos_probabilities: list[float],
    erdos_max_expected_degree: float,
    size_profile: str,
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

    family_specs = _build_family_specs(
        graphs_per_family=graphs_per_family,
        n_values=n_values,
        size_profile=size_profile,
    )

    all_rows: list[dict[str, object]] = []
    plot_outputs: dict[str, list[str]] = {}
    stretch_values = [stretch_from_k(k) for k in k_values]
    manifest = {
        "algorithms": list(ALGORITHM_NAMES),
        "families": [asdict(spec) for spec in family_specs],
        "n_values": list(n_values or []),
        "n_values_by_family": {spec.name: list(spec.n_values) for spec in family_specs},
        "k_values": k_values,
        "stretch_values": stretch_values,
        "erdos_probabilities": erdos_probabilities,
        "erdos_max_expected_degree": erdos_max_expected_degree,
        "size_profile": size_profile,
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

        for n_idx, n in enumerate(spec.n_values):
            for sample_idx in range(1, spec.graph_count + 1):
                graph_seed = seed + 10000 * family_idx + 1000 * n_idx + sample_idx
                base_name, graph = _build_family_graph(
                    family=spec.name,
                    n=n,
                    sample_idx=sample_idx,
                    seed=graph_seed,
                    erdos_probabilities=erdos_probabilities,
                    erdos_max_expected_degree=erdos_max_expected_degree,
                    w_min=w_min,
                    w_max=w_max,
                )
                graph_path = family_graph_dir / f"{base_name}.txt"
                write_graph(graph, graph_path)

                for algo_idx, algorithm in enumerate(ALGORITHM_NAMES):
                    for k in k_values:
                        if algorithm == "three_spanner" and k != 2:
                            continue
                        stretch = stretch_from_k(k)
                        run_seed = graph_seed + 100 * algo_idx + int(round(stretch * 1000.0))
                        spanner, metrics = run_algorithm(algorithm, graph, k=k, seed=run_seed)

                        stem = f"{base_name}.k{_safe_k_label(k)}.{algorithm}"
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
                            "k": k,
                            "t": stretch,
                            "seed": run_seed,
                            **metrics,
                        }
                        family_rows.append(row)
                        all_rows.append(row)
                        print(
                            f"[{spec.name}] graph={base_name} k={k} t={stretch} algo={algorithm} "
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
        description="Benchmark all retained spanner algorithms using Baswana–Sen k values."
    )
    parser.add_argument("--out-root", default="results", help="results output directory")
    parser.add_argument(
        "--n-values",
        default="",
        help="comma-separated graph sizes; leave blank to use family-specific practical defaults",
    )
    parser.add_argument(
        "--size-profile",
        choices=["legacy", "practical", "max_practical"],
        default="practical",
        help="family-aware default size sweep when --n-values is not provided",
    )
    parser.add_argument("--k-values", default="1,2,3,4,5", help="comma-separated Baswana–Sen k values")
    parser.add_argument("--graphs-per-family", type=int, default=3, help="graphs per family and graph size")
    parser.add_argument(
        "--erdos-probabilities",
        default="0.15,0.25,0.4",
        help="comma-separated Erdos-Renyi edge probabilities cycled across samples",
    )
    parser.add_argument(
        "--erdos-max-expected-degree",
        type=float,
        default=12.0,
        help="cap Erdos-Renyi density at larger n by limiting expected degree",
    )
    parser.add_argument("--seed", type=int, default=1, help="base random seed")
    parser.add_argument("--w-min", type=int, default=1, help="minimum edge weight")
    parser.add_argument("--w-max", type=int, default=100, help="maximum edge weight")
    parser.add_argument("--clean", action="store_true", help="remove previous generated results first")
    args = parser.parse_args()

    run_results_suite(
        out_root=Path(args.out_root),
        n_values=parse_csv_ints(args.n_values) if args.n_values.strip() else None,
        k_values=parse_csv_ints(args.k_values),
        graphs_per_family=args.graphs_per_family,
        erdos_probabilities=parse_csv_floats(args.erdos_probabilities),
        erdos_max_expected_degree=args.erdos_max_expected_degree,
        size_profile=args.size_profile,
        seed=args.seed,
        w_min=args.w_min,
        w_max=args.w_max,
        clean=args.clean,
    )


if __name__ == "__main__":
    main()
