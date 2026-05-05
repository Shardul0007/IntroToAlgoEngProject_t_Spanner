from __future__ import annotations

import heapq
import math
import random
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from utils.complexity import linear_space_work_units, odd_stretch_size_upper_bound, odd_stretch_to_k
from utils.graph import INF, WeightedGraph
from utils.repair import augment_to_t_spanner


@dataclass
class ExternalMemoryRunStats:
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
    block_size_edges: int = 4096
    scan_passes: int = 0
    sort_passes: int = 0
    block_transfers_estimate: int = 0
    actual_disk_io_blocks: int = 0
    model: str = "Aggarwal-Vitter external-memory model"
    baseline_time_big_o: str = "O(sort(m + n)) over O(k) iterations"
    baseline_size_big_o: str = "O(k n^(1+1/k)) expected, with t = 2k-1"
    baseline_space_big_o: str = "O(n + m) total footprint"
    baseline_time_work_units: float = 0.0
    baseline_size_upper_bound: float = 0.0
    baseline_space_work_units: float = 0.0
    size_to_baseline_ratio: float = 0.0

    def to_dict(self) -> dict[str, int | float | str | None]:
        return asdict(self)


class ExternalMemoryBuffer:
    """Simulates disk blocks with main memory buffer."""

    def __init__(self, block_size: int):
        self.block_size = block_size
        self.blocks: dict[int, list] = {}
        self.block_count = 0
        self.io_operations = 0
        self.scratch_file = tempfile.NamedTemporaryFile(mode="w+b", delete=False)

    def allocate_block(self) -> int:
        """Allocate a new block."""
        block_id = self.block_count
        self.blocks[block_id] = []
        self.block_count += 1
        return block_id

    def write_block(self, block_id: int, data: list) -> None:
        """Write data to block."""
        self.blocks[block_id] = data[: self.block_size]
        self.io_operations += 1

    def read_block(self, block_id: int) -> list:
        """Read data from block."""
        self.io_operations += 1
        return self.blocks.get(block_id, []).copy()

    def flush_to_disk(self) -> None:
        """Simulate flushing buffer to disk."""
        self.io_operations += 1

    def cleanup(self) -> None:
        """Clean up temporary resources."""
        try:
            self.scratch_file.close()
            Path(self.scratch_file.name).unlink()
        except Exception:
            pass


def _sample_clusters_external(
    clusters: list[int], probability: float, rng: random.Random
) -> list[int]:
    return [center for center in clusters if rng.random() <= probability]


def _min_edges_by_cluster_external(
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


def _sort_edges_in_external_memory(
    edges: list[tuple[int, int, float]],
    buffer: ExternalMemoryBuffer,
) -> list[tuple[int, int, float]]:
    """
    Sort edges using external memory model with disk I/O simulation.
    Implements a K-way merge sort where K is bounded by block size.
    """
    if len(edges) <= buffer.block_size * 4:
        return sorted(edges)

    # Split edges into blocks
    blocks = []
    for i in range(0, len(edges), buffer.block_size):
        chunk = sorted(edges[i : i + buffer.block_size])
        block_id = buffer.allocate_block()
        buffer.write_block(block_id, chunk)
        blocks.append(block_id)

    # K-way merge
    heap: list[tuple[tuple[float, int, int], int, int, int]] = []
    block_iterators: dict[int, int] = {}

    for block_idx, block_id in enumerate(blocks):
        block_data = buffer.read_block(block_id)
        if block_data:
            edge = block_data[0]
            heapq.heappush(heap, (edge[2:], block_idx, 0, block_id))
            block_iterators[block_idx] = 0

    result = []
    while heap:
        key, block_idx, pos, block_id = heapq.heappop(heap)
        block_data = buffer.read_block(block_id)
        edge = block_data[pos]
        result.append(edge)

        pos += 1
        if pos < len(block_data):
            next_edge = block_data[pos]
            heapq.heappush(heap, (next_edge[2:], block_idx, pos, block_id))

    return result


def external_memory_baswana_sen_spanner(
    graph: WeightedGraph,
    t: float,
    block_size_edges: int = 4096,
    seed: int | None = None,
    repair: bool = True,
) -> tuple[WeightedGraph, ExternalMemoryRunStats]:
    """
    External-memory Baswana-Sen spanner using Aggarwal-Vitter I/O model.
    Simulates disk blocks and uses external sorting for edge processing.
    """
    if t < 1:
        raise ValueError("t must be >= 1")

    n = graph.n
    k = odd_stretch_to_k(t)
    rng = random.Random(seed)
    sample_probability = n ** (-1.0 / k) if k > 0 else 1.0

    # Initialize external memory buffer
    buffer = ExternalMemoryBuffer(block_size_edges)

    # Initialize state
    cluster_of = {v: v for v in range(1, n + 1)}
    previous_cluster_centers = list(range(1, n + 1))
    previous_cluster_tree_edges: list[tuple[int, int, float]] = []
    spanner = WeightedGraph.empty(n)
    residual_neighbors: dict[int, dict[int, float]] = {v: graph.neighbors(v).copy() for v in range(1, n + 1)}

    phase1_start = time.perf_counter()
    total_scan_passes = 0
    total_sort_passes = 0

    for iteration in range(1, k):
        sampled_centers = _sample_clusters_external(previous_cluster_centers, sample_probability, rng)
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

        # Process edges using external memory
        vertex_edges: dict[int, list[tuple[int, int, float]]] = {}
        for v in range(1, n + 1):
            vertex_edges[v] = [(v, u, w) for u, w in residual_neighbors[v].items()]

        # Scan pass 1: Read all edges
        all_edges = []
        for v in range(1, n + 1):
            all_edges.extend(vertex_edges[v])
        total_scan_passes += 1

        # Sort edges by source and weight (external sorting)
        all_edges = _sort_edges_in_external_memory(all_edges, buffer)
        total_sort_passes += 1

        # Process sorted edges
        for u in range(1, n + 1):
            if is_sampled_cluster[cluster_of[u]]:
                continue

            u_edges = [e for e in all_edges if e[0] == u]

            nearest_sampled_cluster = 0
            nearest_sampled_edge: tuple[int, float] | None = None
            for _u, v, w in u_edges:
                neighbor_cluster = cluster_of[v]
                if not is_sampled_cluster[neighbor_cluster]:
                    continue
                if nearest_sampled_edge is None or w < nearest_sampled_edge[1]:
                    nearest_sampled_cluster = neighbor_cluster
                    nearest_sampled_edge = (v, w)

            if nearest_sampled_edge is None:
                min_edges = _min_edges_by_cluster_external(residual_neighbors[u], cluster_of)
                for v, w in min_edges.values():
                    spanner.add_edge(u, v, w)
                residual_neighbors[u].clear()
                continue

            nearest_neighbor, nearest_weight = nearest_sampled_edge
            cluster_of[u] = nearest_sampled_cluster
            spanner.add_edge(u, nearest_neighbor, nearest_weight)
            sampled_tree_edges.append((u, nearest_neighbor, nearest_weight))

            # Remove edge from residual
            residual_neighbors[u].pop(nearest_neighbor, None)
            residual_neighbors[nearest_neighbor].pop(u, None)

            # Find closest edges
            closest_edges = _min_edges_by_cluster_external(residual_neighbors[u], cluster_of)
            marked_clusters = {nearest_sampled_cluster}
            for cluster_id, (_v, w) in closest_edges.items():
                if w <= nearest_weight:
                    marked_clusters.add(cluster_id)

            for cluster_id in marked_clusters:
                best = closest_edges.get(cluster_id)
                if best is None:
                    continue
                v, w = best
                spanner.add_edge(u, v, w)

            # Remove edges to marked clusters
            neighbors_to_remove = [
                v
                for v in residual_neighbors[u].keys()
                if cluster_of[v] in marked_clusters
            ]
            for v in neighbors_to_remove:
                residual_neighbors[u].pop(v, None)
                residual_neighbors[v].pop(u, None)

        # Cleanup edges within sampled clusters
        for u in range(1, n + 1):
            if is_sampled_cluster[u]:
                continue

            cluster_id = cluster_of[u]
            if cluster_id <= 0 or not is_sampled_cluster[cluster_id]:
                continue

            neighbors_to_remove = [
                v
                for v in residual_neighbors[u].keys()
                if cluster_of[v] == cluster_id
            ]
            for v in neighbors_to_remove:
                residual_neighbors[u].pop(v, None)
                residual_neighbors[v].pop(u, None)

        total_scan_passes += 1

        previous_cluster_centers = sampled_centers
        previous_cluster_tree_edges = sampled_tree_edges

    phase1_end = time.perf_counter()
    phase1_edges = spanner.edge_count()

    phase2_start = time.perf_counter()
    # Phase 2: Scan pass for remaining edges
    for u in range(1, n + 1):
        min_edges = _min_edges_by_cluster_external(residual_neighbors[u], cluster_of)
        for v, w in min_edges.values():
            spanner.add_edge(u, v, w)
    total_scan_passes += 1

    phase2_end = time.perf_counter()
    phase2_edges = spanner.edge_count() - phase1_edges

    repaired_edges = 0
    if repair:
        repaired_edges = augment_to_t_spanner(graph, spanner, t)

    total_edges = spanner.edge_count()
    phase1_ms = (phase1_end - phase1_start) * 1000.0
    phase2_ms = (phase2_end - phase2_start) * 1000.0
    total_time_ms = phase1_ms + phase2_ms

    # Calculate I/O complexity
    iterations = max(0, k - 1)
    theoretical_scan_passes = 4 * iterations + 2
    theoretical_sort_passes = 2 * iterations
    items = graph.edge_count() + graph.n
    blocks_per_pass = math.ceil(max(1, items) / max(1, block_size_edges))
    block_transfers_estimate = blocks_per_pass * (theoretical_scan_passes + theoretical_sort_passes)
    baseline_size_upper_bound = odd_stretch_size_upper_bound(n, t)

    buffer.cleanup()

    stats = ExternalMemoryRunStats(
        algorithm="external_memory",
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
        block_size_edges=block_size_edges,
        scan_passes=total_scan_passes,
        sort_passes=total_sort_passes,
        block_transfers_estimate=block_transfers_estimate,
        actual_disk_io_blocks=buffer.io_operations,
        baseline_time_work_units=float(max(1, block_transfers_estimate)),
        baseline_size_upper_bound=baseline_size_upper_bound,
        baseline_space_work_units=linear_space_work_units(n, graph.edge_count()),
        size_to_baseline_ratio=(float(total_edges) / baseline_size_upper_bound) if baseline_size_upper_bound > 0 else 0.0,
    )
    return spanner, stats
