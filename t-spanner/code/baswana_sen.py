from __future__ import annotations

import random
import time
from dataclasses import asdict, dataclass

from .graph import INF, WeightedGraph
from .repair import augment_to_t_spanner


@dataclass
class SpannerRunStats:
    algorithm: str
    t: int
    k: int
    n: int
    original_edges: int
    phase1_edges: int
    phase2_edges: int
    total_edges: int
    phase1_time_ms: float
    phase2_time_ms: float
    total_time_ms: float
    final_cluster_count: int
    repaired_edges: int = 0
    random_seed: int | None = None

    def to_dict(self) -> dict[str, int | float | str | None]:
        return asdict(self)


def _sample_cluster(probability: float, rng: random.Random) -> bool:
    return rng.random() <= probability


def baswana_sen_spanner(
    graph: WeightedGraph,
    t: int,
    seed: int | None = None,
    repair: bool = True,
) -> tuple[WeightedGraph, SpannerRunStats]:
    if t < 3:
        raise ValueError("t must be >= 3")

    n = graph.n
    k = max(1, (t + 1) // 2)

    rng = random.Random(seed)
    residual = graph.copy().adj

    cluster = [0] + [i for i in range(1, n + 1)]
    is_cluster = [False] * (n + 1)
    cluster_centers: list[list[int]] = [list(range(1, n + 1)), []]
    cluster_edges: list[list[tuple[int, int, float]]] = [[], []]

    spanner = WeightedGraph.empty(n)

    p = n ** (-1.0 / k) if k > 0 else 1.0

    phase1_start = time.perf_counter()

    for iteration in range(1, k):
        idx = iteration % 2
        p_idx = (iteration + 1) % 2

        cluster_centers[idx] = []
        cluster_edges[idx] = []
        is_cluster = [False] * (n + 1)

        for center in cluster_centers[p_idx]:
            if _sample_cluster(p, rng):
                is_cluster[center] = True
                cluster_centers[idx].append(center)

        for u, v, w in cluster_edges[p_idx]:
            if is_cluster[u]:
                cluster[v] = u
                cluster_edges[idx].append((u, v, w))
            elif is_cluster[v]:
                cluster[u] = v
                cluster_edges[idx].append((u, v, w))

        for vertex in range(1, n + 1):
            if is_cluster[cluster[vertex]]:
                continue

            adjacent_cluster = False
            closest_cluster = 0
            closest_weight = INF
            closest_neighbor = -1

            for nbr, w in list(residual[vertex].items()):
                nbr_cluster = cluster[nbr]
                if is_cluster[nbr_cluster] and w < closest_weight:
                    adjacent_cluster = True
                    closest_cluster = nbr_cluster
                    closest_weight = w
                    closest_neighbor = nbr

            if not adjacent_cluster:
                smallest_edge: dict[int, tuple[int, float]] = {}
                for nbr, w in list(residual[vertex].items()):
                    c = cluster[nbr]
                    prev = smallest_edge.get(c)
                    if prev is None or w < prev[1]:
                        smallest_edge[c] = (nbr, w)

                for nbr, w in smallest_edge.values():
                    spanner.add_edge(vertex, nbr, w)

                for nbr in list(residual[vertex].keys()):
                    residual[vertex].pop(nbr, None)
                    residual[nbr].pop(vertex, None)
                continue

            cluster[vertex] = closest_cluster
            spanner.add_edge(vertex, closest_neighbor, closest_weight)
            cluster_edges[idx].append((vertex, closest_neighbor, closest_weight))

            residual[vertex].pop(closest_neighbor, None)
            residual[closest_neighbor].pop(vertex, None)

            smallest_edge: dict[int, tuple[int, float]] = {}
            for nbr, w in list(residual[vertex].items()):
                c = cluster[nbr]
                prev = smallest_edge.get(c)
                if prev is None or w < prev[1]:
                    smallest_edge[c] = (nbr, w)

            marked_clusters = {closest_cluster}
            for c, (_nbr, w) in smallest_edge.items():
                if w <= closest_weight:
                    marked_clusters.add(c)

            for c in marked_clusters:
                best = smallest_edge.get(c)
                if best is None:
                    continue
                nbr, w = best
                spanner.add_edge(vertex, nbr, w)

            for nbr in list(residual[vertex].keys()):
                c = cluster[nbr]
                if c in marked_clusters:
                    residual[vertex].pop(nbr, None)
                    residual[nbr].pop(vertex, None)

        for vertex in range(1, n + 1):
            if is_cluster[vertex]:
                continue

            c = cluster[vertex]
            if c <= 0 or not is_cluster[c]:
                continue

            for nbr in list(residual[vertex].keys()):
                if cluster[nbr] == c:
                    residual[vertex].pop(nbr, None)
                    residual[nbr].pop(vertex, None)

    phase1_end = time.perf_counter()
    phase1_edges = spanner.edge_count()

    idx = (k + 1) % 2
    final_cluster_count = len(cluster_centers[idx]) if k > 1 else n

    phase2_start = time.perf_counter()
    for vertex in range(1, n + 1):
        smallest_edge: dict[int, tuple[int, float]] = {}
        for nbr, w in list(residual[vertex].items()):
            c = cluster[nbr]
            prev = smallest_edge.get(c)
            if prev is None or w < prev[1]:
                smallest_edge[c] = (nbr, w)

        for nbr, w in smallest_edge.values():
            spanner.add_edge(vertex, nbr, w)

        for nbr in list(residual[vertex].keys()):
            residual[vertex].pop(nbr, None)
            residual[nbr].pop(vertex, None)
    phase2_end = time.perf_counter()

    repaired_edges = 0
    if repair:
        repaired_edges = augment_to_t_spanner(graph, spanner, t)

    total_edges = spanner.edge_count()

    phase1_ms = (phase1_end - phase1_start) * 1000.0
    phase2_ms = (phase2_end - phase2_start) * 1000.0

    stats = SpannerRunStats(
        algorithm="baswana_sen",
        t=t,
        k=k,
        n=n,
        original_edges=graph.edge_count(),
        phase1_edges=phase1_edges,
        phase2_edges=max(0, total_edges - phase1_edges),
        total_edges=total_edges,
        phase1_time_ms=phase1_ms,
        phase2_time_ms=phase2_ms,
        total_time_ms=phase1_ms + phase2_ms,
        final_cluster_count=final_cluster_count,
        repaired_edges=repaired_edges,
        random_seed=seed,
    )
    return spanner, stats