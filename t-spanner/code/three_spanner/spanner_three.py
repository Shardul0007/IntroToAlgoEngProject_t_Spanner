from __future__ import annotations

import math
import random
import time
from dataclasses import asdict, dataclass

from utils.complexity import (
    linear_space_work_units,
    three_spanner_size_upper_bound,
    three_spanner_time_work_units,
)
from utils.graph import WeightedGraph

_EPS = 1e-9


@dataclass
class ThreeSpannerRunStats:
    algorithm: str
    t: float
    n: int
    original_edges: int
    sampled_vertices: int
    clustered_vertices: int
    unclustered_vertices: int
    residual_vertices: int
    residual_edges: int
    phase1_edges: int
    phase2_edges: int
    total_edges: int
    phase1_time_ms: float
    phase2_time_ms: float
    total_time_ms: float
    sample_probability: float
    random_seed: int | None = None
    baseline_time_big_o: str = "O(m) expected"
    baseline_size_big_o: str = "O(n^(3/2)) expected"
    baseline_space_big_o: str = "O(n + m)"
    baseline_time_work_units: float = 0.0
    baseline_size_upper_bound: float = 0.0
    baseline_space_work_units: float = 0.0
    size_to_baseline_ratio: float = 0.0

    def to_dict(self) -> dict[str, int | float | str | None]:
        return asdict(self)


def _sample_vertices(n: int, rng: random.Random, probability: float) -> set[int]:
    return {vertex for vertex in range(1, n + 1) if rng.random() <= probability}


def _nearest_sampled_neighbor(
    graph: WeightedGraph,
    vertex: int,
    sampled: set[int],
) -> tuple[int, float] | None:
    best_neighbor = -1
    best_weight = math.inf
    for neighbor, weight in graph.neighbors(vertex).items():
        if neighbor not in sampled:
            continue
        if weight < best_weight - _EPS or (abs(weight - best_weight) <= _EPS and neighbor < best_neighbor):
            best_neighbor = neighbor
            best_weight = weight
    if best_neighbor == -1:
        return None
    return best_neighbor, best_weight


def _cluster_id_of(vertex: int, cluster_center_of: list[int]) -> int:
    return cluster_center_of[vertex]


def three_spanner_spanner(
    graph: WeightedGraph,
    t: float,
    seed: int | None = None,
    repair: bool = False,
) -> tuple[WeightedGraph, ThreeSpannerRunStats]:
    """Paper-style two-phase 3-spanner construction from Baswana-Sen Section 2."""
    del repair
    if abs(float(t) - 3.0) > _EPS:
        raise ValueError("three_spanner only supports t = 3")

    n = graph.n
    m = graph.edge_count()
    rng = random.Random(seed)
    sample_probability = n ** -0.5 if n > 0 else 1.0
    total_start = time.perf_counter()

    sampled = _sample_vertices(n, rng, sample_probability)
    cluster_center_of = [0] * (n + 1)
    for center in sampled:
        cluster_center_of[center] = center

    spanner = WeightedGraph.empty(n)

    phase1_start = time.perf_counter()
    clustered_vertices = 0
    unclustered_vertices = 0

    for vertex in range(1, n + 1):
        if vertex in sampled:
            continue

        nearest = _nearest_sampled_neighbor(graph, vertex, sampled)
        if nearest is None:
            for neighbor, weight in graph.neighbors(vertex).items():
                spanner.add_edge(vertex, neighbor, weight)
            unclustered_vertices += 1
            continue

        center, center_weight = nearest
        cluster_center_of[vertex] = center
        clustered_vertices += 1
        spanner.add_edge(vertex, center, center_weight)

        for neighbor, weight in graph.neighbors(vertex).items():
            if weight < center_weight - _EPS:
                spanner.add_edge(vertex, neighbor, weight)

    phase1_end = time.perf_counter()
    phase1_edges = spanner.edge_count()

    residual = WeightedGraph.empty(n)
    for u, v, w in graph.edges():
        if spanner.has_edge(u, v):
            continue

        same_cluster = (
            u not in sampled
            and v not in sampled
            and _cluster_id_of(u, cluster_center_of) > 0
            and _cluster_id_of(u, cluster_center_of) == _cluster_id_of(v, cluster_center_of)
        )
        if same_cluster:
            continue

        residual.add_edge(u, v, w)

    residual_vertices = sum(1 for vertex in range(1, n + 1) if residual.degree(vertex) > 0)
    residual_edges = residual.edge_count()

    phase2_start = time.perf_counter()
    for vertex in range(1, n + 1):
        if residual.degree(vertex) == 0:
            continue

        best_edges_by_cluster: dict[int, tuple[int, float]] = {}
        for neighbor, weight in residual.neighbors(vertex).items():
            cluster_id = _cluster_id_of(neighbor, cluster_center_of)
            if cluster_id <= 0:
                continue
            previous = best_edges_by_cluster.get(cluster_id)
            if previous is None or weight < previous[1] - _EPS or (
                abs(weight - previous[1]) <= _EPS and neighbor < previous[0]
            ):
                best_edges_by_cluster[cluster_id] = (neighbor, weight)

        for neighbor, weight in best_edges_by_cluster.values():
            spanner.add_edge(vertex, neighbor, weight)

    phase2_end = time.perf_counter()
    phase2_edges = max(0, spanner.edge_count() - phase1_edges)
    total_end = time.perf_counter()

    total_edges = spanner.edge_count()
    baseline_size = three_spanner_size_upper_bound(n)
    stats = ThreeSpannerRunStats(
        algorithm="three_spanner",
        t=3,
        n=n,
        original_edges=m,
        sampled_vertices=len(sampled),
        clustered_vertices=clustered_vertices,
        unclustered_vertices=unclustered_vertices,
        residual_vertices=residual_vertices,
        residual_edges=residual_edges,
        phase1_edges=phase1_edges,
        phase2_edges=phase2_edges,
        total_edges=total_edges,
        phase1_time_ms=(phase1_end - phase1_start) * 1000.0,
        phase2_time_ms=(phase2_end - phase2_start) * 1000.0,
        total_time_ms=(total_end - total_start) * 1000.0,
        sample_probability=sample_probability,
        random_seed=seed,
        baseline_time_work_units=three_spanner_time_work_units(m),
        baseline_size_upper_bound=baseline_size,
        baseline_space_work_units=linear_space_work_units(n, m),
        size_to_baseline_ratio=(float(total_edges) / baseline_size) if baseline_size > 0 else 0.0,
    )
    return spanner, stats
