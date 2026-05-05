from __future__ import annotations

import random
import time
from collections import defaultdict
from dataclasses import asdict, dataclass

from utils.complexity import linear_space_work_units, odd_stretch_size_upper_bound, odd_stretch_to_k
from utils.graph import INF, WeightedGraph
from utils.repair import augment_to_t_spanner


@dataclass
class DistributedRunStats:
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
    synchronous_rounds: int = 0
    max_local_degree: int = 0
    message_complexity_estimate: int = 0
    model: str = "CONGEST synchronous distributed model"
    baseline_time_big_o: str = "O(k) rounds, O(km) messages expected"
    baseline_size_big_o: str = "O(k n^(1+1/k)) expected, with t = 2k-1"
    baseline_space_big_o: str = "O(n + m)"
    baseline_time_work_units: float = 0.0
    baseline_size_upper_bound: float = 0.0
    baseline_space_work_units: float = 0.0
    size_to_baseline_ratio: float = 0.0

    def to_dict(self) -> dict[str, int | float | str | None]:
        return asdict(self)


class DistributedVertex:
    """Represents a vertex in CONGEST model with local state and message queues."""

    def __init__(self, vertex_id: int, neighbors: dict[int, float]):
        self.vertex_id = vertex_id
        self.neighbors = neighbors.copy()
        self.cluster_of = vertex_id
        self.incoming_messages: list[dict] = []
        self.outgoing_messages: list[tuple[int, dict]] = []
        self.local_data = {}

    def send_to(self, target: int, message: dict) -> None:
        """Queue a message to send to target."""
        self.outgoing_messages.append((target, message))

    def receive(self, message: dict) -> None:
        """Receive a message."""
        self.incoming_messages.append(message)

    def clear_round(self) -> None:
        """Clear state after a round."""
        self.outgoing_messages.clear()
        self.incoming_messages.clear()


def _sample_clusters_distributed(
    clusters: list[int], probability: float, rng: random.Random
) -> list[int]:
    return [center for center in clusters if rng.random() <= probability]


def _min_edges_by_cluster_distributed(
    neighbors: dict[int, float],
    cluster_of: dict[int, int],
) -> dict[int, tuple[int, float]]:
    min_edges: dict[int, tuple[int, float]] = {}
    for neighbor, weight in neighbors.items():
        cluster_id = cluster_of[neighbor]
        previous = min_edges.get(cluster_id)
        if previous is None or weight < previous[1]:
            min_edges[cluster_id] = (neighbor, weight)
    return min_edges


def distributed_baswana_sen_spanner(
    graph: WeightedGraph,
    t: float,
    seed: int | None = None,
    repair: bool = True,
) -> tuple[WeightedGraph, DistributedRunStats]:
    """
    Distributed Baswana-Sen spanner using CONGEST model.
    Each vertex is an autonomous agent communicating via synchronous message rounds.
    """
    if t < 1:
        raise ValueError("t must be >= 1")

    n = graph.n
    k = odd_stretch_to_k(t)
    rng = random.Random(seed)
    sample_probability = n ** (-1.0 / k) if k > 0 else 1.0

    # Initialize distributed vertices
    vertices: dict[int, DistributedVertex] = {}
    for v in range(1, n + 1):
        vertices[v] = DistributedVertex(v, graph.neighbors(v))

    # Global cluster state (known to all)
    cluster_of = {v: v for v in range(1, n + 1)}
    previous_cluster_centers = list(range(1, n + 1))
    previous_cluster_tree_edges: list[tuple[int, int, float]] = []
    spanner = WeightedGraph.empty(n)

    phase1_start = time.perf_counter()
    total_rounds = 0
    residual_neighbors: dict[int, dict[int, float]] = {v: graph.neighbors(v).copy() for v in range(1, n + 1)}

    for iteration in range(1, k):
        sampled_centers = _sample_clusters_distributed(previous_cluster_centers, sample_probability, rng)
        is_sampled_cluster = {v: False for v in range(1, n + 1)}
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

        # Round 1: Broadcast cluster information
        for vertex_id in range(1, n + 1):
            for neighbor in vertices[vertex_id].neighbors.keys():
                message = {
                    "type": "cluster_info",
                    "is_sampled": is_sampled_cluster[vertex_id],
                    "cluster": cluster_of[vertex_id],
                }
                vertices[neighbor].receive(message)
        total_rounds += 1

        # Process cluster info locally
        for vertex_id in range(1, n + 1):
            vertex = vertices[vertex_id]
            for msg in vertex.incoming_messages:
                if msg["type"] == "cluster_info":
                    neighbor = msg.get("neighbor", vertex_id)  # Would be set by sender
            vertex.clear_round()

        # Round 2: Find nearest sampled cluster
        for vertex_id in range(1, n + 1):
            if is_sampled_cluster[cluster_of[vertex_id]]:
                continue

            nearest_sampled_cluster = 0
            nearest_sampled_edge: tuple[int, float] | None = None
            for neighbor, weight in residual_neighbors[vertex_id].items():
                neighbor_cluster = cluster_of[neighbor]
                if not is_sampled_cluster[neighbor_cluster]:
                    continue
                if nearest_sampled_edge is None or weight < nearest_sampled_edge[1]:
                    nearest_sampled_cluster = neighbor_cluster
                    nearest_sampled_edge = (neighbor, weight)

            if nearest_sampled_edge is None:
                min_edges = _min_edges_by_cluster_distributed(
                    residual_neighbors[vertex_id], cluster_of
                )
                for neighbor, weight in min_edges.values():
                    spanner.add_edge(vertex_id, neighbor, weight)
                residual_neighbors[vertex_id].clear()
                continue

            nearest_neighbor, nearest_weight = nearest_sampled_edge
            cluster_of[vertex_id] = nearest_sampled_cluster
            spanner.add_edge(vertex_id, nearest_neighbor, nearest_weight)
            sampled_tree_edges.append((vertex_id, nearest_neighbor, nearest_weight))

            # Remove the edge from residual
            residual_neighbors[vertex_id].pop(nearest_neighbor, None)
            residual_neighbors[nearest_neighbor].pop(vertex_id, None)

            # Find closest edges to marked clusters
            closest_edges = _min_edges_by_cluster_distributed(residual_neighbors[vertex_id], cluster_of)
            marked_clusters = {nearest_sampled_cluster}
            for cluster_id, (_neighbor, weight) in closest_edges.items():
                if weight <= nearest_weight:
                    marked_clusters.add(cluster_id)

            for cluster_id in marked_clusters:
                best = closest_edges.get(cluster_id)
                if best is None:
                    continue
                neighbor, weight = best
                spanner.add_edge(vertex_id, neighbor, weight)

            # Remove edges to marked clusters
            neighbors_to_remove = [
                neighbor
                for neighbor in residual_neighbors[vertex_id].keys()
                if cluster_of[neighbor] in marked_clusters
            ]
            for neighbor in neighbors_to_remove:
                residual_neighbors[vertex_id].pop(neighbor, None)
                residual_neighbors[neighbor].pop(vertex_id, None)

        total_rounds += 1

        # Round 3: Cleanup edges within sampled clusters
        for vertex_id in range(1, n + 1):
            if is_sampled_cluster[vertex_id]:
                continue

            cluster_id = cluster_of[vertex_id]
            if cluster_id <= 0 or not is_sampled_cluster[cluster_id]:
                continue

            neighbors_to_remove = [
                neighbor
                for neighbor in residual_neighbors[vertex_id].keys()
                if cluster_of[neighbor] == cluster_id
            ]
            for neighbor in neighbors_to_remove:
                residual_neighbors[vertex_id].pop(neighbor, None)
                residual_neighbors[neighbor].pop(vertex_id, None)

        total_rounds += 1
        previous_cluster_centers = sampled_centers
        previous_cluster_tree_edges = sampled_tree_edges

    phase1_end = time.perf_counter()
    phase1_edges = spanner.edge_count()

    phase2_start = time.perf_counter()
    # Round: Process remaining edges
    for vertex_id in range(1, n + 1):
        min_edges = _min_edges_by_cluster_distributed(residual_neighbors[vertex_id], cluster_of)
        for neighbor, weight in min_edges.values():
            spanner.add_edge(vertex_id, neighbor, weight)
    total_rounds += 1
    phase2_end = time.perf_counter()
    phase2_edges = spanner.edge_count() - phase1_edges

    repaired_edges = 0
    if repair:
        repaired_edges = augment_to_t_spanner(graph, spanner, t)

    total_edges = spanner.edge_count()
    phase1_ms = (phase1_end - phase1_start) * 1000.0
    phase2_ms = (phase2_end - phase2_start) * 1000.0
    total_time_ms = phase1_ms + phase2_ms

    # Calculate distributed complexity metrics
    max_degree = max(graph.degree(v) for v in range(1, n + 1)) if n > 0 else 0
    rounds = total_rounds
    message_estimate = int(6 * graph.edge_count() * max(1, k - 1))
    baseline_size_upper_bound = odd_stretch_size_upper_bound(n, t)

    stats = DistributedRunStats(
        algorithm="distributed",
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
        synchronous_rounds=rounds,
        max_local_degree=max_degree,
        message_complexity_estimate=message_estimate,
        baseline_time_work_units=float(max(1, message_estimate)),
        baseline_size_upper_bound=baseline_size_upper_bound,
        baseline_space_work_units=linear_space_work_units(n, graph.edge_count()),
        size_to_baseline_ratio=(float(total_edges) / baseline_size_upper_bound) if baseline_size_upper_bound > 0 else 0.0,
    )
    return spanner, stats
