from __future__ import annotations

import heapq
from typing import Iterable

from .graph import INF, WeightedGraph


def dijkstra(graph: WeightedGraph, source: int, limit: float | None = None) -> list[float]:
    dist = [INF] * (graph.n + 1)
    dist[source] = 0.0
    pq: list[tuple[float, int]] = [(0.0, source)]

    while pq:
        d_u, u = heapq.heappop(pq)
        if d_u > dist[u]:
            continue
        if limit is not None and d_u > limit:
            break
        for v, w in graph.neighbors(u).items():
            cand = d_u + w
            if limit is not None and cand > limit:
                continue
            if cand < dist[v]:
                dist[v] = cand
                heapq.heappush(pq, (cand, v))

    return dist


def dijkstra_with_parent(graph: WeightedGraph, source: int) -> tuple[list[float], list[int]]:
    dist = [INF] * (graph.n + 1)
    parent = [-1] * (graph.n + 1)
    dist[source] = 0.0
    pq: list[tuple[float, int]] = [(0.0, source)]

    while pq:
        d_u, u = heapq.heappop(pq)
        if d_u > dist[u]:
            continue
        for v, w in graph.neighbors(u).items():
            cand = d_u + w
            if cand < dist[v]:
                dist[v] = cand
                parent[v] = u
                heapq.heappush(pq, (cand, v))

    return dist, parent


def floyd_warshall(graph: WeightedGraph) -> list[list[float]]:
    """Compute all-pairs shortest paths using Floyd-Warshall algorithm."""
    n = graph.n
    dist = [[INF] * (n + 1) for _ in range(n + 1)]

    for u in range(1, n + 1):
        dist[u][u] = 0.0
        for v, w in graph.neighbors(u).items():
            if u < v:
                dist[u][v] = w
                dist[v][u] = w

    for k in range(1, n + 1):
        for i in range(1, n + 1):
            for j in range(1, n + 1):
                if dist[i][k] + dist[k][j] < dist[i][j]:
                    dist[i][j] = dist[i][k] + dist[k][j]

    return dist


def all_pairs_dijkstra(graph: WeightedGraph) -> list[list[float]]:
    """Compute all-pairs shortest paths by running Dijkstra from each vertex."""
    n = graph.n
    dist = [[INF] * (n + 1) for _ in range(n + 1)]

    for source in range(1, n + 1):
        dist[source] = dijkstra(graph, source)

    return dist
