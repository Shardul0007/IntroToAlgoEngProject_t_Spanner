from __future__ import annotations

import math
import random

from utils.graph import WeightedGraph


def _random_weight(rng: random.Random, w_min: int, w_max: int) -> int:
    return rng.randint(w_min, w_max)


def _connected_components(graph: WeightedGraph) -> list[list[int]]:
    seen = [False] * (graph.n + 1)
    components: list[list[int]] = []
    for start in range(1, graph.n + 1):
        if seen[start]:
            continue
        stack = [start]
        seen[start] = True
        component: list[int] = []
        while stack:
            u = stack.pop()
            component.append(u)
            for v in graph.neighbors(u).keys():
                if not seen[v]:
                    seen[v] = True
                    stack.append(v)
        components.append(component)
    return components


def _ensure_connected_randomly(
    graph: WeightedGraph,
    rng: random.Random,
    w_min: int,
    w_max: int,
) -> None:
    components = _connected_components(graph)
    if len(components) <= 1:
        return
    base = components[0]
    for component in components[1:]:
        u = rng.choice(base)
        v = rng.choice(component)
        graph.add_edge(u, v, _random_weight(rng, w_min, w_max))
        base.extend(component)


def _generate_random_tree(n: int, rng: random.Random, w_min: int, w_max: int) -> WeightedGraph:
    graph = WeightedGraph.empty(n)
    for v in range(2, n + 1):
        parent = rng.randint(1, v - 1)
        graph.add_edge(v, parent, _random_weight(rng, w_min, w_max))
    return graph


def _grid_neighbors(index: int, rows: int, cols: int, n: int) -> list[int]:
    r = (index - 1) // cols
    c = (index - 1) % cols
    neighbors: list[int] = []
    if r > 0:
        up = index - cols
        if 1 <= up <= n:
            neighbors.append(up)
    if r + 1 < rows:
        down = index + cols
        if 1 <= down <= n:
            neighbors.append(down)
    if c > 0:
        left = index - 1
        if 1 <= left <= n and (left - 1) // cols == r:
            neighbors.append(left)
    if c + 1 < cols:
        right = index + 1
        if 1 <= right <= n and (right - 1) // cols == r:
            neighbors.append(right)
    return neighbors


def generate_tree_graph(
    n: int,
    w_min: int = 1,
    w_max: int = 100,
    seed: int | None = None,
) -> WeightedGraph:
    if n < 2:
        raise ValueError("n must be >= 2")
    rng = random.Random(seed)
    return _generate_random_tree(n, rng, w_min, w_max)


def generate_complete_graph(
    n: int,
    w_min: int = 1,
    w_max: int = 100,
    seed: int | None = None,
) -> WeightedGraph:
    if n < 2:
        raise ValueError("n must be >= 2")
    rng = random.Random(seed)
    graph = WeightedGraph.empty(n)
    for u in range(1, n + 1):
        for v in range(u + 1, n + 1):
            graph.add_edge(u, v, _random_weight(rng, w_min, w_max))
    return graph


def generate_erdos_renyi_graph(
    n: int,
    p: float = 0.2,
    w_min: int = 1,
    w_max: int = 100,
    seed: int | None = None,
) -> WeightedGraph:
    if n < 2:
        raise ValueError("n must be >= 2")
    p = max(0.0, min(1.0, float(p)))
    rng = random.Random(seed)
    graph = WeightedGraph.empty(n)

    for u in range(1, n + 1):
        for v in range(u + 1, n + 1):
            if rng.random() <= p:
                graph.add_edge(u, v, _random_weight(rng, w_min, w_max))

    _ensure_connected_randomly(graph, rng, w_min, w_max)
    return graph


def generate_grid_graph(
    n: int,
    w_min: int = 1,
    w_max: int = 100,
    seed: int | None = None,
) -> WeightedGraph:
    """Generate a near-square 2D grid graph with exactly n vertices."""
    if n < 2:
        raise ValueError("n must be >= 2")
    rng = random.Random(seed)
    cols = max(1, int(math.ceil(math.sqrt(n))))
    rows = int(math.ceil(n / cols))

    graph = WeightedGraph.empty(n)
    for u in range(1, n + 1):
        for v in _grid_neighbors(u, rows, cols, n):
            if u < v:
                graph.add_edge(u, v, _random_weight(rng, w_min, w_max))
    return graph


def generate_barabasi_albert_graph(
    n: int,
    m_attach: int = 2,
    w_min: int = 1,
    w_max: int = 100,
    seed: int | None = None,
) -> WeightedGraph:
    """Preferential-attachment graph with heavy-tailed degree distribution."""
    if n < 3:
        raise ValueError("n must be >= 3")
    m_attach = max(1, min(m_attach, n - 1))
    rng = random.Random(seed)

    graph = WeightedGraph.empty(n)

    init_nodes = max(2, m_attach + 1)
    for u in range(1, init_nodes + 1):
        for v in range(u + 1, init_nodes + 1):
            graph.add_edge(u, v, _random_weight(rng, w_min, w_max))

    repeated_nodes: list[int] = []
    for u in range(1, init_nodes + 1):
        repeated_nodes.extend([u] * max(1, graph.degree(u)))

    for new_node in range(init_nodes + 1, n + 1):
        targets: set[int] = set()
        while len(targets) < m_attach:
            if repeated_nodes:
                targets.add(rng.choice(repeated_nodes))
            else:
                targets.add(rng.randint(1, new_node - 1))

        for target in targets:
            graph.add_edge(new_node, target, _random_weight(rng, w_min, w_max))

        repeated_nodes.extend([new_node] * len(targets))
        for target in targets:
            repeated_nodes.append(target)

    return graph


def generate_watts_strogatz_graph(
    n: int,
    k_nearest: int = 4,
    rewiring_prob: float = 0.2,
    w_min: int = 1,
    w_max: int = 100,
    seed: int | None = None,
) -> WeightedGraph:
    """Small-world graph via Watts-Strogatz rewiring process."""
    if n < 4:
        raise ValueError("n must be >= 4")

    rng = random.Random(seed)
    p = max(0.0, min(1.0, float(rewiring_prob)))
    k = max(2, min(k_nearest, n - 1))
    if k % 2 == 1:
        k -= 1

    graph = WeightedGraph.empty(n)
    half = k // 2

    # Ring lattice
    for u in range(1, n + 1):
        for step in range(1, half + 1):
            v = ((u - 1 + step) % n) + 1
            graph.add_edge(u, v, _random_weight(rng, w_min, w_max))

    # Rewire clockwise edges
    for u in range(1, n + 1):
        for step in range(1, half + 1):
            v = ((u - 1 + step) % n) + 1
            if rng.random() > p:
                continue
            graph.remove_edge(u, v)

            candidates = [x for x in range(1, n + 1) if x != u and not graph.has_edge(u, x)]
            if not candidates:
                graph.add_edge(u, v, _random_weight(rng, w_min, w_max))
                continue
            new_v = rng.choice(candidates)
            graph.add_edge(u, new_v, _random_weight(rng, w_min, w_max))

    _ensure_connected_randomly(graph, rng, w_min, w_max)
    return graph
