from __future__ import annotations

from utils.graph import WeightedGraph
from utils.shortest_paths import dijkstra


def augment_to_t_spanner(original: WeightedGraph, spanner: WeightedGraph, t: float) -> int:
    """Greedy augmentation so every original edge has t-stretch in the spanner.

    Returns the number of edges added.
    """

    repaired = 0
    for u, v, w in original.sorted_edges():
        dist = dijkstra(spanner, u)[v]
        if dist > t * w + 1e-9:
            spanner.add_edge(u, v, w)
            repaired += 1
    return repaired
