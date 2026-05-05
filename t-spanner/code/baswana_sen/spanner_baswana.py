from __future__ import annotations

import random
import time
from dataclasses import asdict, dataclass

from utils.complexity import (
    baswana_time_work_units,
    linear_space_work_units,
    odd_stretch_size_upper_bound,
    odd_stretch_to_k,
)
from utils.graph import INF, WeightedGraph
from utils.repair import augment_to_t_spanner


@dataclass
class BaswanaSenRunStats:
    algorithm: str
    t: float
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
    baseline_time_big_o: str = "O(km) expected"
    baseline_size_big_o: str = "O(k n^(1+1/k)) expected, with t = 2k-1"
    baseline_space_big_o: str = "O(n + m)"
    baseline_phase1_time_big_o: str = "O(km) expected"
    baseline_phase2_time_big_o: str = "O(m)"
    baseline_time_work_units: float = 0.0
    baseline_size_upper_bound: float = 0.0
    baseline_space_work_units: float = 0.0
    size_to_baseline_ratio: float = 0.0

    def to_dict(self) -> dict[str, int | float | str | None]:
        return asdict(self)


def sample_clusters(clusters: list[int], probability: float, rng: random.Random) -> list[int]:
    return [center for center in clusters if rng.random() <= probability]


def get_min_edge(
    residual: list[dict[int, float]],
    vertex: int,
    target_cluster: int,
    cluster_of: list[int],
) -> tuple[int, float] | None:
    best_neighbor = -1
    best_weight = INF
    for neighbor, weight in residual[vertex].items():
        if cluster_of[neighbor] != target_cluster:
            continue
        if weight < best_weight:
            best_neighbor = neighbor
            best_weight = weight
    if best_neighbor == -1:
        return None
    return best_neighbor, best_weight


def _min_edges_by_cluster(
    residual: list[dict[int, float]],
    vertex: int,
    cluster_of: list[int],
) -> dict[int, tuple[int, float]]:
    min_edges: dict[int, tuple[int, float]] = {}
    for neighbor, weight in residual[vertex].items():
        cluster_id = cluster_of[neighbor]
        previous = min_edges.get(cluster_id)
        if previous is None or weight < previous[1]:
            min_edges[cluster_id] = (neighbor, weight)
    return min_edges


def _remove_edge(residual: list[dict[int, float]], u: int, v: int) -> None:
    residual[u].pop(v, None)
    residual[v].pop(u, None)


def _remove_vertex_edges_to_clusters(
    residual: list[dict[int, float]],
    vertex: int,
    cluster_ids: set[int],
    cluster_of: list[int],
) -> None:
    for neighbor in list(residual[vertex].keys()):
        if cluster_of[neighbor] in cluster_ids:
            _remove_edge(residual, vertex, neighbor)


def baswana_sen_spanner(
    graph: WeightedGraph,
    t: float,
    seed: int | None = None,
    repair: bool = True,
) -> tuple[WeightedGraph, BaswanaSenRunStats]:
    if t < 1:
        raise ValueError("t must be >= 1")

    n = graph.n
    k = odd_stretch_to_k(t)
    rng = random.Random(seed)
    residual = graph.copy().adj
    cluster_of = [0] + [vertex for vertex in range(1, n + 1)]
    previous_cluster_centers = list(range(1, n + 1))
    previous_cluster_tree_edges: list[tuple[int, int, float]] = []
    spanner = WeightedGraph.empty(n)
    sample_probability = n ** (-1.0 / k) if k > 0 else 1.0

    phase1_start = time.perf_counter()

    for _iteration in range(1, k):
        sampled_centers = sample_clusters(previous_cluster_centers, sample_probability, rng)
        is_sampled_cluster = [False] * (n + 1)
        for center in sampled_centers:
            is_sampled_cluster[center] = True

        sampled_tree_edges: list[tuple[int, int, float]] = []
        for u, v, w in previous_cluster_tree_edges:
            if is_sampled_cluster[u]:
                cluster_of[v] = u
                sampled_tree_edges.append((u, v, w))
            elif is_sampled_cluster[v]:
                cluster_of[u] = v
                sampled_tree_edges.append((u, v, w))

        for vertex in range(1, n + 1):
            if is_sampled_cluster[cluster_of[vertex]]:
                continue

            nearest_sampled_cluster = 0
            nearest_sampled_edge: tuple[int, float] | None = None
            for neighbor, weight in residual[vertex].items():
                neighbor_cluster = cluster_of[neighbor]
                if not is_sampled_cluster[neighbor_cluster]:
                    continue
                if nearest_sampled_edge is None or weight < nearest_sampled_edge[1]:
                    nearest_sampled_cluster = neighbor_cluster
                    nearest_sampled_edge = (neighbor, weight)

            if nearest_sampled_edge is None:
                for neighbor, weight in _min_edges_by_cluster(residual, vertex, cluster_of).values():
                    spanner.add_edge(vertex, neighbor, weight)
                cluster_ids = {cluster_of[neighbor] for neighbor in list(residual[vertex].keys())}
                _remove_vertex_edges_to_clusters(residual, vertex, cluster_ids, cluster_of)
                continue

            nearest_neighbor, nearest_weight = nearest_sampled_edge
            cluster_of[vertex] = nearest_sampled_cluster
            spanner.add_edge(vertex, nearest_neighbor, nearest_weight)
            sampled_tree_edges.append((vertex, nearest_neighbor, nearest_weight))
            _remove_edge(residual, vertex, nearest_neighbor)

            closest_edges = _min_edges_by_cluster(residual, vertex, cluster_of)
            marked_clusters = {nearest_sampled_cluster}
            for cluster_id, (_neighbor, weight) in closest_edges.items():
                if weight <= nearest_weight:
                    marked_clusters.add(cluster_id)

            for cluster_id in marked_clusters:
                best = closest_edges.get(cluster_id)
                if best is None:
                    continue
                neighbor, weight = best
                spanner.add_edge(vertex, neighbor, weight)

            _remove_vertex_edges_to_clusters(residual, vertex, marked_clusters, cluster_of)

        for vertex in range(1, n + 1):
            if is_sampled_cluster[vertex]:
                continue

            cluster_id = cluster_of[vertex]
            if cluster_id <= 0 or not is_sampled_cluster[cluster_id]:
                continue

            for neighbor in list(residual[vertex].keys()):
                if cluster_of[neighbor] == cluster_id:
                    _remove_edge(residual, vertex, neighbor)

        previous_cluster_centers = sampled_centers
        previous_cluster_tree_edges = sampled_tree_edges

    phase1_end = time.perf_counter()
    phase1_edges = spanner.edge_count()

    phase2_start = time.perf_counter()
    for vertex in range(1, n + 1):
        for neighbor, weight in _min_edges_by_cluster(residual, vertex, cluster_of).values():
            spanner.add_edge(vertex, neighbor, weight)
        cluster_ids = {cluster_of[neighbor] for neighbor in list(residual[vertex].keys())}
        _remove_vertex_edges_to_clusters(residual, vertex, cluster_ids, cluster_of)
    phase2_end = time.perf_counter()
    phase2_edges = spanner.edge_count() - phase1_edges

    repaired_edges = 0
    if repair:
        repaired_edges = augment_to_t_spanner(graph, spanner, t)

    total_edges = spanner.edge_count()
    phase1_ms = (phase1_end - phase1_start) * 1000.0
    phase2_ms = (phase2_end - phase2_start) * 1000.0
    m = graph.edge_count()
    baseline_time_work_units = baswana_time_work_units(m, t)
    baseline_size_upper_bound = odd_stretch_size_upper_bound(n, t)
    baseline_space_work_units = linear_space_work_units(n, m)
    stats = BaswanaSenRunStats(
        algorithm="baswana_sen",
        t=t,
        k=k,
        n=n,
        original_edges=m,
        phase1_edges=phase1_edges,
        phase2_edges=max(0, phase2_edges),
        total_edges=total_edges,
        phase1_time_ms=phase1_ms,
        phase2_time_ms=phase2_ms,
        total_time_ms=phase1_ms + phase2_ms,
        final_cluster_count=len(previous_cluster_centers) if k > 1 else n,
        repaired_edges=repaired_edges,
        random_seed=seed,
        baseline_time_work_units=baseline_time_work_units,
        baseline_size_upper_bound=baseline_size_upper_bound,
        baseline_space_work_units=baseline_space_work_units,
        size_to_baseline_ratio=(float(total_edges) / baseline_size_upper_bound) if baseline_size_upper_bound > 0 else 0.0,
    )
    return spanner, stats
