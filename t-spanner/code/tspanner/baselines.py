from __future__ import annotations

import random
import time
from dataclasses import asdict, dataclass

from .graph import INF, WeightedGraph
from .repair import augment_to_t_spanner
from .shortest_paths import dijkstra, dijkstra_with_parent, reconstruct_path


@dataclass
class BaselineRunStats:
    algorithm: str
    t: int
    n: int
    original_edges: int
    total_edges: int
    runtime_ms: float
    k: int | None = None
    repaired_edges: int = 0
    random_seed: int | None = None

    def to_dict(self) -> dict[str, int | float | str | None]:
        payload = asdict(self)
        payload["total_time_ms"] = self.runtime_ms
        return payload


def greedy_althofer_spanner(graph: WeightedGraph, t: int) -> tuple[WeightedGraph, BaselineRunStats]:
    """Exact greedy baseline from Alth\u00f6fer et al."""
    start = time.perf_counter()
    spanner = WeightedGraph.empty(graph.n)

    for u, v, w in graph.sorted_edges():
        current = dijkstra(spanner, u)[v]
        if current > t * w + 1e-9:
            spanner.add_edge(u, v, w)

    runtime_ms = (time.perf_counter() - start) * 1000.0
    stats = BaselineRunStats(
        algorithm="greedy_althofer",
        t=t,
        n=graph.n,
        original_edges=graph.edge_count(),
        total_edges=spanner.edge_count(),
        runtime_ms=runtime_ms,
        k=None,
        repaired_edges=0,
    )
    return spanner, stats


def _nearest_in_set(dist: list[float], vertices: set[int]) -> tuple[int, float]:
    best_vertex = -1
    best_dist = INF
    for v in vertices:
        if dist[v] < best_dist:
            best_dist = dist[v]
            best_vertex = v
    return best_vertex, best_dist


def _add_shortest_path_edges(
    source: int,
    target: int,
    parent: list[int],
    original: WeightedGraph,
    spanner: WeightedGraph,
) -> None:
    path = reconstruct_path(parent, source, target)
    if len(path) <= 1:
        return
    for i in range(len(path) - 1):
        u, v = path[i], path[i + 1]
        spanner.add_edge(u, v, original.edge_weight(u, v))


def thorup_zwick_like_spanner(
    graph: WeightedGraph,
    t: int,
    seed: int | None = None,
    repair: bool = True,
) -> tuple[WeightedGraph, BaselineRunStats]:
    """Thorup-Zwick inspired baseline (empirical; then repaired to exact t-spanner)."""
    if t < 3:
        raise ValueError("t must be >= 3")

    start = time.perf_counter()
    rng = random.Random(seed)

    n = graph.n
    k = max(1, (t + 1) // 2)
    p = n ** (-1.0 / k)

    levels: list[set[int]] = [set(range(1, n + 1))]
    for i in range(1, k):
        prev = levels[i - 1]
        sampled = {v for v in prev if rng.random() <= p}
        if not sampled and prev:
            sampled = {rng.choice(sorted(prev))}
        levels.append(sampled)
    levels.append(set())  # A_k = empty

    # Precompute shortest paths from every source once.
    all_dist: list[list[float]] = [[INF] * (n + 1) for _ in range(n + 1)]
    all_parent: list[list[int]] = [[-1] * (n + 1) for _ in range(n + 1)]
    for s in range(1, n + 1):
        dist, parent = dijkstra_with_parent(graph, s)
        all_dist[s] = dist
        all_parent[s] = parent

    spanner = WeightedGraph.empty(n)

    for v in range(1, n + 1):
        for i in range(k):
            current_level = levels[i]
            next_level = levels[i + 1]

            if not current_level:
                continue

            center, dist_center = _nearest_in_set(all_dist[v], current_level)
            if center != -1 and dist_center < INF:
                _add_shortest_path_edges(v, center, all_parent[v], graph, spanner)

            threshold = INF
            if next_level:
                _next, threshold = _nearest_in_set(all_dist[v], next_level)

            for u in current_level - next_level:
                if all_dist[v][u] < threshold:
                    _add_shortest_path_edges(v, u, all_parent[v], graph, spanner)

    repaired = 0
    if repair:
        repaired = augment_to_t_spanner(graph, spanner, t)

    runtime_ms = (time.perf_counter() - start) * 1000.0
    stats = BaselineRunStats(
        algorithm="thorup_zwick_like",
        t=t,
        n=n,
        original_edges=graph.edge_count(),
        total_edges=spanner.edge_count(),
        runtime_ms=runtime_ms,
        k=k,
        repaired_edges=repaired,
        random_seed=seed,
    )
    return spanner, stats