from __future__ import annotations

import math
import random
from pathlib import Path

import networkx as nx

from .graph import WeightedGraph, write_graph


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
        comp: list[int] = []
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in graph.neighbors(u).keys():
                if not seen[v]:
                    seen[v] = True
                    stack.append(v)
        components.append(comp)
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
    for comp in components[1:]:
        u = rng.choice(base)
        v = rng.choice(comp)
        graph.add_edge(u, v, _random_weight(rng, w_min, w_max))
        base.extend(comp)


def generate_random_tree(n: int, rng: random.Random, w_min: int, w_max: int) -> WeightedGraph:
    graph = WeightedGraph.empty(n)
    for v in range(2, n + 1):
        parent = rng.randint(1, v - 1)
        graph.add_edge(v, parent, _random_weight(rng, w_min, w_max))
    return graph


def generate_grid_graph(
    width: int,
    height: int,
    diagonals: bool = False,
    w_min: int = 1,
    w_max: int = 100,
    seed: int | None = None,
) -> WeightedGraph:
    if width < 1 or height < 1:
        raise ValueError("width and height must be >= 1")

    rng = random.Random(seed)
    n = width * height
    graph = WeightedGraph.empty(n)

    def vid(x: int, y: int) -> int:
        return y * width + x + 1

    for y in range(height):
        for x in range(width):
            u = vid(x, y)
            if x + 1 < width:
                graph.add_edge(u, vid(x + 1, y), _random_weight(rng, w_min, w_max))
            if y + 1 < height:
                graph.add_edge(u, vid(x, y + 1), _random_weight(rng, w_min, w_max))
            if diagonals and x + 1 < width and y + 1 < height:
                graph.add_edge(u, vid(x + 1, y + 1), _random_weight(rng, w_min, w_max))
            if diagonals and x - 1 >= 0 and y + 1 < height:
                graph.add_edge(u, vid(x - 1, y + 1), _random_weight(rng, w_min, w_max))

    # Grids are connected by construction.
    return graph


def generate_small_world_graph(
    n: int,
    k_nei: int = 6,
    beta: float = 0.2,
    w_min: int = 1,
    w_max: int = 100,
    seed: int | None = None,
) -> WeightedGraph:
    if n < 3:
        raise ValueError("n must be >= 3")
    k_nei = int(max(2, k_nei))
    if k_nei >= n:
        k_nei = n - 1
    if k_nei % 2 == 1:
        k_nei += 1
        if k_nei >= n:
            k_nei = n - 1 if (n - 1) % 2 == 0 else n - 2
    beta = max(0.0, min(1.0, float(beta)))

    rng = random.Random(seed)
    g_nx = nx.watts_strogatz_graph(n=n, k=k_nei, p=beta, seed=seed)
    graph = WeightedGraph.empty(n)
    for u, v in g_nx.edges():
        graph.add_edge(u + 1, v + 1, _random_weight(rng, w_min, w_max))
    _ensure_connected_randomly(graph, rng, w_min=w_min, w_max=w_max)
    return graph


def generate_scale_free_graph(
    n: int,
    m_attach: int = 2,
    w_min: int = 1,
    w_max: int = 100,
    seed: int | None = None,
) -> WeightedGraph:
    if n < 3:
        raise ValueError("n must be >= 3")
    m_attach = int(max(1, m_attach))
    if m_attach >= n:
        m_attach = n - 1

    rng = random.Random(seed)
    g_nx = nx.barabasi_albert_graph(n=n, m=m_attach, seed=seed)
    graph = WeightedGraph.empty(n)
    for u, v in g_nx.edges():
        graph.add_edge(u + 1, v + 1, _random_weight(rng, w_min, w_max))
    # BA graphs are connected by construction for m>=1.
    return graph


def generate_sbm_graph(
    n: int,
    blocks: int = 4,
    p_in: float = 0.25,
    p_out: float = 0.02,
    w_min: int = 1,
    w_max: int = 100,
    seed: int | None = None,
) -> WeightedGraph:
    if n < 4:
        raise ValueError("n must be >= 4")
    blocks = int(max(2, blocks))
    p_in = max(0.0, min(1.0, float(p_in)))
    p_out = max(0.0, min(1.0, float(p_out)))

    rng = random.Random(seed)
    # Balanced blocks.
    sizes = [n // blocks] * blocks
    for i in range(n % blocks):
        sizes[i] += 1

    probs = [[p_out for _ in range(blocks)] for _ in range(blocks)]
    for i in range(blocks):
        probs[i][i] = p_in

    g_nx = nx.stochastic_block_model(sizes=sizes, p=probs, seed=seed)
    graph = WeightedGraph.empty(n)
    for u, v in g_nx.edges():
        graph.add_edge(u + 1, v + 1, _random_weight(rng, w_min, w_max))

    # SBM may be disconnected for low probabilities.
    _ensure_connected_randomly(graph, rng, w_min=w_min, w_max=w_max)
    return graph


def generate_geometric_knn_graph(
    n: int,
    k_nearest: int = 8,
    scale: float = 100.0,
    jitter: float = 0.0,
    seed: int | None = None,
) -> WeightedGraph:
    """Random geometric graph via k-nearest neighbors with Euclidean weights.

    - Samples points uniformly in [0,1]^2
    - Connects each vertex to its k nearest neighbors
    - Weight is approx Euclidean distance * scale, with optional random jitter
    - Ensures connectedness by connecting components with nearest cross edges
    """
    if n < 2:
        raise ValueError("n must be >= 2")
    k_nearest = int(max(1, k_nearest))
    if k_nearest >= n:
        k_nearest = n - 1
    rng = random.Random(seed)
    points = [(rng.random(), rng.random()) for _ in range(n)]

    def weight(i: int, j: int) -> float:
        (x1, y1), (x2, y2) = points[i], points[j]
        d = math.hypot(x1 - x2, y1 - y2)
        if jitter > 0:
            d = max(1e-9, d + rng.uniform(-jitter, jitter))
        return max(1.0, d * scale)

    graph = WeightedGraph.empty(n)
    for i in range(n):
        dists = []
        for j in range(n):
            if i == j:
                continue
            dists.append((weight(i, j), j))
        dists.sort(key=lambda x: x[0])
        for w, j in dists[:k_nearest]:
            graph.add_edge(i + 1, j + 1, w)

    # Connect components by adding the closest pair across components.
    while True:
        comps = _connected_components(graph)
        if len(comps) <= 1:
            break
        base = comps[0]
        best = None  # (w, u, v)
        base_set = set(base)
        for comp in comps[1:]:
            for u in base:
                for v in comp:
                    w = weight(u - 1, v - 1)
                    if best is None or w < best[0]:
                        best = (w, u, v)
        if best is None:
            # Fallback to a random edge if something went wrong.
            other = comps[1]
            u = rng.choice(base)
            v = rng.choice(other)
            graph.add_edge(u, v, weight(u - 1, v - 1))
        else:
            w, u, v = best
            graph.add_edge(u, v, w)
    return graph


def generate_dense_graph(
    n: int,
    density: float = 0.7,
    w_min: int = 1,
    w_max: int = 100,
    seed: int | None = None,
) -> WeightedGraph:
    if n < 2:
        raise ValueError("n must be >= 2")
    density = max(0.0, min(1.0, density))
    rng = random.Random(seed)

    graph = generate_random_tree(n, rng, w_min, w_max)

    for u in range(1, n + 1):
        for v in range(u + 1, n + 1):
            if graph.has_edge(u, v):
                continue
            if rng.random() <= density:
                graph.add_edge(u, v, _random_weight(rng, w_min, w_max))

    return graph


def generate_sparse_graph(
    n: int,
    avg_degree: float = 3.0,
    w_min: int = 1,
    w_max: int = 100,
    seed: int | None = None,
) -> WeightedGraph:
    if n < 2:
        raise ValueError("n must be >= 2")
    avg_degree = max(2.0, avg_degree)
    rng = random.Random(seed)

    graph = generate_random_tree(n, rng, w_min, w_max)

    target_edges = max(n - 1, int(math.ceil(avg_degree * n / 2.0)))
    max_edges = n * (n - 1) // 2
    target_edges = min(target_edges, max_edges)

    while graph.edge_count() < target_edges:
        u = rng.randint(1, n)
        v = rng.randint(1, n)
        if u == v:
            continue
        if graph.has_edge(u, v):
            continue
        graph.add_edge(u, v, _random_weight(rng, w_min, w_max))

    return graph


def export_generated_graphs(
    out_dir: str | Path,
    kind: str,
    count: int,
    n: int,
    seed: int = 1,
    **kwargs,
) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    filepaths: list[Path] = []
    for idx in range(count):
        s = seed + idx
        if kind == "dense":
            graph = generate_dense_graph(n=n, seed=s, **kwargs)
        elif kind == "sparse":
            graph = generate_sparse_graph(n=n, seed=s, **kwargs)
        elif kind == "small_world":
            graph = generate_small_world_graph(n=n, seed=s, **kwargs)
        elif kind == "scale_free":
            graph = generate_scale_free_graph(n=n, seed=s, **kwargs)
        elif kind == "sbm":
            graph = generate_sbm_graph(n=n, seed=s, **kwargs)
        elif kind == "geometric_knn":
            graph = generate_geometric_knn_graph(n=n, seed=s, **kwargs)
        else:
            raise ValueError(
                "kind must be one of: dense, sparse, small_world, scale_free, sbm, geometric_knn"
            )

        path = out_dir / f"{kind}-n{n}-sample{idx + 1}.txt"
        write_graph(graph, path)
        filepaths.append(path)

    return filepaths