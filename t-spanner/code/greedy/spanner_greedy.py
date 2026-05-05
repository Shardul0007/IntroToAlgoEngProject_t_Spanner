from __future__ import annotations
import time
from dataclasses import asdict, dataclass

from utils.complexity import greedy_time_work_units, linear_space_work_units, odd_stretch_size_upper_bound
from utils.graph import WeightedGraph
from utils.shortest_paths import dijkstra


@dataclass
class AlthoferRunStats:
    algorithm: str
    t: float
    n: int
    original_edges: int
    total_edges: int
    total_time_ms: float
    baseline_time_big_o: str
    baseline_size_big_o: str
    baseline_space_big_o: str
    baseline_time_work_units: float
    baseline_size_upper_bound: float
    baseline_space_work_units: float
    size_to_baseline_ratio: float

    def to_dict(self) -> dict[str, int | float | str]:
        return asdict(self)


def greedy_althofer_spanner(graph: WeightedGraph, t: float) -> tuple[WeightedGraph, AlthoferRunStats]:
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
    baseline_time_work_units = greedy_time_work_units(n, m)
    baseline_size_upper_bound = odd_stretch_size_upper_bound(n, t)
    baseline_space_work_units = linear_space_work_units(n, m)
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
        baseline_space_big_o="O(n + m)",
        baseline_time_work_units=baseline_time_work_units,
        baseline_size_upper_bound=baseline_size_upper_bound,
        baseline_space_work_units=baseline_space_work_units,
        size_to_baseline_ratio=(float(total_edges) / baseline_size_upper_bound) if baseline_size_upper_bound > 0 else 0.0,
    )
    return spanner, stats
