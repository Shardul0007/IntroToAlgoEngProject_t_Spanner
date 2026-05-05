from __future__ import annotations

import math
import random
import threading
import time
from dataclasses import asdict, dataclass
from concurrent.futures import ThreadPoolExecutor

from utils.complexity import linear_space_work_units, odd_stretch_size_upper_bound, odd_stretch_to_k
from utils.graph import INF, WeightedGraph
from utils.repair import augment_to_t_spanner


@dataclass
class ParallelCRCWRunStats:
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
    processors_used: int = 0
    pram_time_steps_estimate: int = 0
    total_work_estimate: int = 0
    hash_space_estimate: int = 0
    model: str = "CRCW PRAM with thread pool simulation"
    baseline_time_big_o: str = "O(k + log n) PRAM steps with O(m) processors"
    baseline_size_big_o: str = "O(k n^(1+1/k)) expected, with t = 2k-1"
    baseline_space_big_o: str = "O(n + m) shared memory"
    baseline_time_work_units: float = 0.0
    baseline_size_upper_bound: float = 0.0
    baseline_space_work_units: float = 0.0
    size_to_baseline_ratio: float = 0.0

    def to_dict(self) -> dict[str, int | float | str | None]:
        return asdict(self)


def _sample_clusters(clusters: list[int], probability: float, rng: random.Random) -> list[int]:
    return [center for center in clusters if rng.random() <= probability]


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


def _process_vertex_parallel(
    vertex: int,
    residual: list[dict[int, float]],
    is_sampled_cluster: list[bool],
    cluster_of: list[int],
    lock: threading.Lock,
) -> tuple[list[tuple[int, int, float]], set[int]]:
    """Process a single vertex in parallel. Returns edges to add and clusters to mark for removal."""
    edges_to_add: list[tuple[int, int, float]] = []
    clusters_to_remove: set[int] = set()

    if is_sampled_cluster[cluster_of[vertex]]:
        return edges_to_add, clusters_to_remove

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
            edges_to_add.append((vertex, neighbor, weight))
        clusters_to_remove = {cluster_of[neighbor] for neighbor in list(residual[vertex].keys())}
        return edges_to_add, clusters_to_remove

    nearest_neighbor, nearest_weight = nearest_sampled_edge
    edges_to_add.append((vertex, nearest_neighbor, nearest_weight))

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
        edges_to_add.append((vertex, neighbor, weight))

    clusters_to_remove = marked_clusters
    return edges_to_add, clusters_to_remove


def parallel_baswana_sen_spanner(
    graph: WeightedGraph,
    t: float,
    num_threads: int = 4,
    seed: int | None = None,
    repair: bool = True,
) -> tuple[WeightedGraph, ParallelCRCWRunStats]:
    """
    Parallel Baswana-Sen spanner using thread pool for vertex processing.
    Uses CRCW PRAM model with thread-safe synchronization.
    """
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
    lock = threading.Lock()

    for _iteration in range(1, k):
        sampled_centers = _sample_clusters(previous_cluster_centers, sample_probability, rng)
        is_sampled_cluster = [False] * (n + 1)
        for center in sampled_centers:
            is_sampled_cluster[center] = True

        sampled_tree_edges: list[tuple[int, int, float]] = []
        for u, v, w in previous_cluster_tree_edges:
            if is_sampled_cluster[u]:
                with lock:
                    cluster_of[v] = u
                sampled_tree_edges.append((u, v, w))
            elif is_sampled_cluster[v]:
                with lock:
                    cluster_of[u] = v
                sampled_tree_edges.append((u, v, w))

        # Parallel processing of vertices
        with ThreadPoolExecutor(max_workers=num_threads) as executor:
            futures = {}
            for vertex in range(1, n + 1):
                if is_sampled_cluster[cluster_of[vertex]]:
                    continue
                future = executor.submit(
                    _process_vertex_parallel,
                    vertex,
                    residual,
                    is_sampled_cluster,
                    cluster_of,
                    lock,
                )
                futures[vertex] = future

            # Collect results from parallel execution
            for vertex, future in futures.items():
                edges_to_add, clusters_to_remove = future.result()
                with lock:
                    for u, v, w in edges_to_add:
                        spanner.add_edge(u, v, w)

                    if vertex in clusters_to_remove or not (1 <= vertex <= n):
                        for neighbor in list(residual[vertex].keys()):
                            _remove_edge(residual, vertex, neighbor)
                    else:
                        _remove_vertex_edges_to_clusters(residual, vertex, clusters_to_remove, cluster_of)

        # Sequential phase: update edges within sampled clusters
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
    # Phase 2: Process remaining vertices in parallel
    with ThreadPoolExecutor(max_workers=num_threads) as executor:
        futures = {}
        for vertex in range(1, n + 1):
            future = executor.submit(
                _min_edges_by_cluster,
                residual,
                vertex,
                cluster_of,
            )
            futures[vertex] = future

        for vertex, future in futures.items():
            min_edges = future.result()
            with lock:
                for neighbor, weight in min_edges.values():
                    spanner.add_edge(vertex, neighbor, weight)

    phase2_end = time.perf_counter()
    phase2_edges = spanner.edge_count() - phase1_edges

    repaired_edges = 0
    if repair:
        repaired_edges = augment_to_t_spanner(graph, spanner, t)

    total_edges = spanner.edge_count()
    phase1_ms = (phase1_end - phase1_start) * 1000.0
    phase2_ms = (phase2_end - phase2_start) * 1000.0
    total_time_ms = phase1_ms + phase2_ms

    # PRAM complexity estimation
    iterations = max(1, k - 1)
    processors = min(num_threads, max(1, 2 * graph.edge_count()))
    pram_steps = int(5 * iterations + max(1, math.ceil(math.log2(max(2, graph.n)))))
    total_work = processors * pram_steps
    baseline_size_upper_bound = odd_stretch_size_upper_bound(n, t)

    stats = ParallelCRCWRunStats(
        algorithm="parallel",
        t=t,
        k=k,
        n=n,
        original_edges=graph.edge_count(),
        phase1_edges=phase1_edges,
        phase2_edges=max(0, phase2_edges),
        total_edges=total_edges,
        phase1_time_ms=phase1_ms,
        phase2_time_ms=phase2_ms,
        total_time_ms=total_time_ms,
        final_cluster_count=len(previous_cluster_centers) if k > 1 else n,
        repaired_edges=repaired_edges,
        random_seed=seed,
        processors_used=processors,
        pram_time_steps_estimate=pram_steps,
        total_work_estimate=total_work,
        hash_space_estimate=max(1, graph.edge_count()),
        baseline_time_work_units=float(max(1, total_work)),
        baseline_size_upper_bound=baseline_size_upper_bound,
        baseline_space_work_units=linear_space_work_units(n, graph.edge_count()),
        size_to_baseline_ratio=(float(total_edges) / baseline_size_upper_bound) if baseline_size_upper_bound > 0 else 0.0,
    )
    return spanner, stats
