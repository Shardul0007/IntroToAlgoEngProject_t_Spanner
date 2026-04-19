from __future__ import annotations

import heapq
from typing import Iterable

from .graph import INF, WeightedGraph


def dijkstra(graph: WeightedGraph, source: int) -> list[float]:
    dist = [INF] * (graph.n + 1)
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


def reconstruct_path(parent: list[int], source: int, target: int) -> list[int]:
    if source == target:
        return [source]
    if target <= 0 or target >= len(parent):
        return []
    path = []
    cur = target
    seen = set()
    while cur != -1 and cur not in seen:
        seen.add(cur)
        path.append(cur)
        if cur == source:
            path.reverse()
            return path
        cur = parent[cur]
    return []


def shortest_path_vertices(graph: WeightedGraph, source: int, target: int) -> list[int]:
    dist, parent = dijkstra_with_parent(graph, source)
    if dist[target] == INF:
        return []
    return reconstruct_path(parent, source, target)


def all_pairs_dijkstra(graph: WeightedGraph) -> list[list[float]]:
    result: list[list[float]] = [[INF] * (graph.n + 1) for _ in range(graph.n + 1)]
    for source in range(1, graph.n + 1):
        result[source] = dijkstra(graph, source)
    return result


def floyd_warshall(graph: WeightedGraph) -> list[list[float]]:
    n = graph.n
    dist = [[INF] * (n + 1) for _ in range(n + 1)]

    for u in range(1, n + 1):
        dist[u][u] = 0.0
    for u, v, w in graph.edges():
        if w < dist[u][v]:
            dist[u][v] = w
            dist[v][u] = w

    for k in range(1, n + 1):
        for i in range(1, n + 1):
            dik = dist[i][k]
            if dik == INF:
                continue
            row_i = dist[i]
            row_k = dist[k]
            for j in range(1, n + 1):
                alt = dik + row_k[j]
                if alt < row_i[j]:
                    row_i[j] = alt

    return dist


def induced_subgraph(graph: WeightedGraph, vertices: Iterable[int]) -> WeightedGraph:
    keep = set(vertices)
    mapping = {v: idx + 1 for idx, v in enumerate(sorted(keep))}
    sub = WeightedGraph.empty(len(mapping))
    for u, v, w in graph.edges():
        if u in keep and v in keep:
            sub.add_edge(mapping[u], mapping[v], w)
    return sub