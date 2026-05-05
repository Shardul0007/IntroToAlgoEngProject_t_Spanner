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
from utils.graph import WeightedGraph
from greedy import greedy_althofer_spanner
from three_spanner import three_spanner_spanner

_ALGORITHM_IMPLS = {
    "greedy_althofer": lambda graph, t, seed, repair: greedy_althofer_spanner(graph=graph, t=t),
    "baswana_sen": lambda graph, t, seed, repair: baswana_sen_spanner(graph=graph, t=t, seed=seed, repair=repair),
    "external_memory": lambda graph, t, seed, repair: external_memory_baswana_sen_spanner(
        graph=graph, t=t, seed=seed, repair=repair
    ),
    "distributed": lambda graph, t, seed, repair: distributed_baswana_sen_spanner(
        graph=graph, t=t, seed=seed, repair=repair
    ),
    "parallel": lambda graph, t, seed, repair: parallel_baswana_sen_spanner(
        graph=graph, t=t, seed=seed, repair=repair
    ),
    "three_spanner": lambda graph, t, seed, repair: three_spanner_spanner(graph=graph, t=t, seed=seed, repair=repair),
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
    t: float,
    seed: int | None = None,
    *,
    repair: bool = True,
    check: bool = True,
) -> tuple[WeightedGraph, dict[str, Any]]:
    if algorithm not in _ALGORITHM_NAME_SET:
        raise ValueError(f"unknown algorithm '{algorithm}'")

    spanner, stats_obj = _ALGORITHM_IMPLS[algorithm](graph, t, seed, repair)
    stats = _stats_to_dict(stats_obj)

    if check:
        checker = check_t_spanner(graph, spanner, t).to_dict()
        stats.update({f"check_{key}": value for key, value in checker.items()})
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
