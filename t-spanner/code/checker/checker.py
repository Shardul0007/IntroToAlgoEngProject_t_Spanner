from __future__ import annotations

from dataclasses import asdict, dataclass

from utils.graph import INF, WeightedGraph
from utils.shortest_paths import all_pairs_dijkstra, floyd_warshall


@dataclass
class CheckerResult:
    status: str
    t: float
    n: int
    original_edges: int
    spanner_edges: int
    max_stretch: float
    avg_stretch: float
    violating_pairs: int
    disconnected_pairs_original: int
    disconnected_pairs_spanner: int

    def to_dict(self) -> dict[str, float | int | str]:
        payload = asdict(self)
        payload["sparsity_ratio"] = (
            float(self.spanner_edges) / float(self.original_edges) if self.original_edges else 0.0
        )
        return payload


def _all_pairs_distances(graph: WeightedGraph, prefer_floyd_when_n_le: int = 140) -> list[list[float]]:
    if graph.n <= prefer_floyd_when_n_le:
        return floyd_warshall(graph)
    return all_pairs_dijkstra(graph)


def check_t_spanner(original: WeightedGraph, spanner: WeightedGraph, t: float) -> CheckerResult:
    if original.n != spanner.n:
        raise ValueError("original and spanner must have the same number of vertices")

    n = original.n
    d_orig = _all_pairs_distances(original)
    d_span = _all_pairs_distances(spanner)

    violating_pairs = 0
    disconnected_pairs_original = 0
    disconnected_pairs_spanner = 0
    max_stretch = 1.0
    stretch_total = 0.0
    stretch_count = 0

    for u in range(1, n + 1):
        for v in range(1, n + 1):
            if u == v:
                continue
            d_uv = d_orig[u][v]
            d_sp = d_span[u][v]
            if d_uv == INF:
                disconnected_pairs_original += 1
                continue
            if d_sp == INF:
                disconnected_pairs_spanner += 1
                violating_pairs += 1
                continue
            stretch = d_sp / d_uv
            if stretch > max_stretch:
                max_stretch = stretch
            stretch_total += stretch
            stretch_count += 1
            if d_sp > t * d_uv + 1e-9:
                violating_pairs += 1

    avg_stretch = (stretch_total / stretch_count) if stretch_count else 1.0
    status = "YES" if violating_pairs == 0 else "NO"

    return CheckerResult(
        status=status,
        t=t,
        n=n,
        original_edges=original.edge_count(),
        spanner_edges=spanner.edge_count(),
        max_stretch=max_stretch,
        avg_stretch=avg_stretch,
        violating_pairs=violating_pairs,
        disconnected_pairs_original=disconnected_pairs_original,
        disconnected_pairs_spanner=disconnected_pairs_spanner,
    )


def summarize_path_lengths(graph: WeightedGraph) -> dict[str, float]:
    dist = _all_pairs_distances(graph)
    n = graph.n

    path_lengths: list[float] = []
    disconnected = 0
    for i in range(1, n + 1):
        for j in range(1, n + 1):
            if i == j:
                continue
            if dist[i][j] == INF:
                disconnected += 1
            else:
                path_lengths.append(dist[i][j])

    if not path_lengths:
        return {
            "connected": 0.0,
            "avg_path_len": INF,
            "min_path_len": INF,
            "max_path_len": INF,
            "disconnected_pairs": float(disconnected),
        }

    return {
        "connected": 1.0 if disconnected == 0 else 0.0,
        "avg_path_len": float(sum(path_lengths) / len(path_lengths)),
        "min_path_len": float(min(path_lengths)),
        "max_path_len": float(max(path_lengths)),
        "disconnected_pairs": float(disconnected),
    }
