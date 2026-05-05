from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass

from utils.graph import WeightedGraph
from utils.shortest_paths import dijkstra


@dataclass
class AlthoferRunStats:
    algorithm: str
    t: int
    n: int
    original_edges: int
    total_edges: int
    total_time_ms: float
    baseline_time_big_o: str
    baseline_size_big_o: str
    baseline_time_work_units: float
    baseline_size_upper_bound: float
    size_to_baseline_ratio: float

    def to_dict(self) -> dict[str, int | float | str]:
        return asdict(self)


def greedy_althofer_spanner(graph: WeightedGraph, t: int) -> tuple[WeightedGraph, AlthoferRunStats]:
    """Greedy weighted t-spanner baseline from Althoefer et al."""
    start = time.perf_counter()
    spanner = WeightedGraph.empty(graph.n)

    for u, v, w in graph.sorted_edges():
        limit = t * w
        current_distance = dijkstra(spanner, u, limit=limit)[v]
        if current_distance > limit + 1e-9:
            spanner.add_edge(u, v, w)

    n = graph.n
    m = graph.edge_count()
    k = max(1, (t + 1) // 2)
    # Per edge, greedy calls Dijkstra: O((n + m) log n), repeated m times.
    baseline_time_work_units = float(m * max(1, n + m) * max(1.0, math.log2(max(2, n))))
    # Standard greedy size bound (same asymptotic target class as (2k-1)-spanners).
    baseline_size_upper_bound = float(max(1, k) * (n ** (1.0 + 1.0 / max(1, k))))
    total_edges = spanner.edge_count()

    stats = AlthoferRunStats(
        algorithm="greedy_althofer",
        t=t,
        n=n,
        original_edges=m,
        total_edges=total_edges,
        total_time_ms=(time.perf_counter() - start) * 1000.0,
        baseline_time_big_o="O(m (n + m) log n)",
        baseline_size_big_o="O(k n^(1+1/k)), with t = 2k-1",
        baseline_time_work_units=baseline_time_work_units,
        baseline_size_upper_bound=baseline_size_upper_bound,
        size_to_baseline_ratio=(float(total_edges) / baseline_size_upper_bound) if baseline_size_upper_bound > 0 else 0.0,
    )
    return spanner, stats
