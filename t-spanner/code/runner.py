from __future__ import annotations

import csv
import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

from .baselines import greedy_althofer_spanner, thorup_zwick_like_spanner
from .baswana_sen import baswana_sen_spanner
from .checker import check_t_spanner
from .graph import WeightedGraph, read_graph, write_graph
from .section51_distributed import distributed_baswana_sen_spanner
from .section52_external_memory import external_memory_baswana_sen_spanner
from .section53_parallel_crcw import parallel_crcw_baswana_sen_spanner

_ALGORITHM_IMPLS = {
    "baswana_sen": lambda graph, t, seed, repair: baswana_sen_spanner(graph=graph, t=t, seed=seed, repair=repair),
    "distributed": lambda graph, t, seed, repair: distributed_baswana_sen_spanner(
        graph=graph, t=t, seed=seed, repair=repair
    ),
    "external_memory": lambda graph, t, seed, repair: external_memory_baswana_sen_spanner(
        graph=graph, t=t, seed=seed, repair=repair
    ),
    "parallel_crcw": lambda graph, t, seed, repair: parallel_crcw_baswana_sen_spanner(
        graph=graph, t=t, seed=seed, repair=repair
    ),
    "greedy_althofer": lambda graph, t, seed, repair: greedy_althofer_spanner(graph=graph, t=t),
    "thorup_zwick_like": lambda graph, t, seed, repair: thorup_zwick_like_spanner(
        graph=graph, t=t, seed=seed, repair=repair
    ),
}


ALGORITHM_NAMES = set(_ALGORITHM_IMPLS.keys())


def _stats_to_dict(stats: Any) -> dict[str, Any]:
    if hasattr(stats, "to_dict"):
        return stats.to_dict()
    if is_dataclass(stats):
        return asdict(stats)
    if isinstance(stats, dict):
        return stats
    raise TypeError(f"cannot convert stats object to dict: {type(stats)}")


def run_algorithm(
    algorithm: str,
    graph: WeightedGraph,
    t: int,
    seed: int | None = None,
    *,
    repair: bool = True,
    check: bool = True,
) -> tuple[WeightedGraph, dict[str, Any]]:
    if algorithm not in ALGORITHM_NAMES:
        raise ValueError(f"unknown algorithm '{algorithm}'")

    spanner, stats_obj = _ALGORITHM_IMPLS[algorithm](graph, t, seed, repair)

    stats = _stats_to_dict(stats_obj)

    if check:
        checker = check_t_spanner(graph, spanner, t).to_dict()
        stats.update({f"check_{k}": v for k, v in checker.items()})
    else:
        stats.update(
            {
                "check_status": "SKIPPED",
                "check_t": t,
                "check_n": graph.n,
                "check_original_edges": graph.edge_count(),
                "check_spanner_edges": spanner.edge_count(),
                "check_max_stretch": None,
                "check_avg_stretch": None,
                "check_violating_pairs": None,
                "check_disconnected_pairs_original": None,
                "check_disconnected_pairs_spanner": None,
                "check_sparsity_ratio": float(spanner.edge_count()) / float(max(1, graph.edge_count())),
            }
        )
    return spanner, stats


def run_and_export(
    algorithm: str,
    graph_path: str | Path,
    t: int,
    out_graph_path: str | Path,
    out_metrics_path: str | Path,
    seed: int | None = None,
    *,
    repair: bool = True,
    check: bool = True,
) -> dict[str, Any]:
    graph = read_graph(graph_path)
    spanner, metrics = run_algorithm(algorithm=algorithm, graph=graph, t=t, seed=seed, repair=repair, check=check)

    out_graph_path = Path(out_graph_path)
    out_metrics_path = Path(out_metrics_path)
    out_graph_path.parent.mkdir(parents=True, exist_ok=True)
    out_metrics_path.parent.mkdir(parents=True, exist_ok=True)

    write_graph(spanner, out_graph_path)
    with out_metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    return metrics


def benchmark_dataset(
    dataset_paths: list[Path],
    algorithms: list[str],
    t_values: list[int],
    out_csv: str | Path,
    seed: int = 1,
    *,
    repair: bool = True,
    check: bool = True,
    check_max_n: int | None = None,
    repair_max_n: int | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    for graph_idx, path in enumerate(dataset_paths):
        graph = read_graph(path)

        local_check = check
        if check_max_n is not None and graph.n > check_max_n:
            local_check = False
        local_repair = repair
        if repair_max_n is not None and graph.n > repair_max_n:
            local_repair = False

        for t in t_values:
            for algo_idx, algo in enumerate(algorithms):
                local_seed = seed + 1000 * graph_idx + 100 * algo_idx + t
                _spanner, metrics = run_algorithm(
                    algo,
                    graph,
                    t=t,
                    seed=local_seed,
                    repair=local_repair,
                    check=local_check,
                )
                row = {
                    "dataset": str(path),
                    "algorithm": algo,
                    "t": t,
                    **metrics,
                }
                rows.append(row)

    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    if rows:
        fieldnames = sorted({k for row in rows for k in row.keys()})
        with out_csv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    return rows