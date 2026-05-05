from __future__ import annotations

from dataclasses import asdict, is_dataclass
from typing import Any

from checker import check_t_spanner
from baswana_sen import (
    distributed_baswana_sen_spanner,
    external_memory_baswana_sen_spanner,
    parallel_baswana_sen_spanner,
    baswana_sen_spanner,
)
from utils.complexity import stretch_from_k
from utils.graph import WeightedGraph
from greedy import greedy_althofer_spanner
from three_spanner import three_spanner_spanner

_ALGORITHM_IMPLS = {
    "greedy_althofer": lambda graph, t, seed: greedy_althofer_spanner(graph=graph, t=t),
    "baswana_sen": lambda graph, k, seed: baswana_sen_spanner(graph=graph, k=k, seed=seed),
    "external_memory": lambda graph, k, seed: external_memory_baswana_sen_spanner(
        graph=graph, k=k, seed=seed
    ),
    "distributed": lambda graph, k, seed: distributed_baswana_sen_spanner(
        graph=graph, k=k, seed=seed
    ),
    "parallel": lambda graph, k, seed: parallel_baswana_sen_spanner(
        graph=graph, k=k, seed=seed
    ),
    "three_spanner": lambda graph, t, seed: three_spanner_spanner(graph=graph, t=t, seed=seed, repair=False),
}

ALGORITHM_NAMES = tuple(_ALGORITHM_IMPLS.keys())
_ALGORITHM_NAME_SET = frozenset(ALGORITHM_NAMES)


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
    k: int,
    seed: int | None = None,
    *,
    check: bool = True,
) -> tuple[WeightedGraph, dict[str, Any]]:
    if algorithm not in _ALGORITHM_NAME_SET:
        raise ValueError(f"unknown algorithm '{algorithm}'")

    k = int(k)
    if k < 1:
        raise ValueError("k must be >= 1")

    stretch = stretch_from_k(k)
    if algorithm == "three_spanner" and k != 2:
        raise ValueError("three_spanner is only defined for k=2 (t=3)")

    if algorithm in {"baswana_sen", "external_memory", "distributed", "parallel"}:
        spanner, stats_obj = _ALGORITHM_IMPLS[algorithm](graph, k, seed)
    else:
        spanner, stats_obj = _ALGORITHM_IMPLS[algorithm](graph, stretch, seed)
    stats = _stats_to_dict(stats_obj)

    if check:
        checker = check_t_spanner(graph, spanner, stretch).to_dict()
        stats.update({f"check_{key}": value for key, value in checker.items()})
    else:
        stats.update(
            {
                "check_status": "SKIPPED",
                "check_t": stretch,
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
