from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

INF = float("inf")
Edge = tuple[int, int, float]


@dataclass
class WeightedGraph:
    """Undirected weighted simple graph with 1-indexed vertices."""

    n: int
    adj: list[dict[int, float]]

    @classmethod
    def empty(cls, n: int) -> "WeightedGraph":
        return cls(n=n, adj=[{} for _ in range(n + 1)])

    @classmethod
    def from_edges(cls, n: int, edges: Iterable[Edge]) -> "WeightedGraph":
        graph = cls.empty(n)
        for u, v, w in edges:
            graph.add_edge(u, v, w)
        return graph

    def copy(self) -> "WeightedGraph":
        return WeightedGraph(n=self.n, adj=[nbrs.copy() for nbrs in self.adj])

    def add_edge(self, u: int, v: int, w: float) -> None:
        if u == v:
            return
        if not (1 <= u <= self.n and 1 <= v <= self.n):
            raise ValueError(f"invalid edge ({u}, {v}) for n={self.n}")
        if w <= 0:
            raise ValueError("edge weights must be positive")

        prev = self.adj[u].get(v)
        if prev is None or w < prev:
            self.adj[u][v] = w
            self.adj[v][u] = w

    def remove_edge(self, u: int, v: int) -> None:
        self.adj[u].pop(v, None)
        self.adj[v].pop(u, None)

    def neighbors(self, u: int) -> dict[int, float]:
        return self.adj[u]

    def has_edge(self, u: int, v: int) -> bool:
        return v in self.adj[u]

    def edge_weight(self, u: int, v: int) -> float:
        return self.adj[u][v]

    def degree(self, u: int) -> int:
        return len(self.adj[u])

    def edge_count(self) -> int:
        return sum(len(nbrs) for nbrs in self.adj[1:]) // 2

    def edges(self) -> Iterator[Edge]:
        for u in range(1, self.n + 1):
            for v, w in self.adj[u].items():
                if u < v:
                    yield (u, v, w)

    def sorted_edges(self) -> list[Edge]:
        return sorted(self.edges(), key=lambda e: (e[2], e[0], e[1]))


def canonical_edge(u: int, v: int, w: float) -> Edge:
    if u < v:
        return (u, v, w)
    return (v, u, w)


def read_graph(path: str | Path) -> WeightedGraph:
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        header = handle.readline().strip().split()
        if len(header) < 2:
            raise ValueError(f"invalid graph header in {path}")
        n, m = int(header[0]), int(header[1])
        graph = WeightedGraph.empty(n)
        for line_no, line in enumerate(handle, start=2):
            if not line.strip():
                continue
            parts = line.split()
            if len(parts) < 3:
                raise ValueError(f"invalid edge line {line_no} in {path}: {line.strip()}")
            u, v, w = int(parts[0]), int(parts[1]), float(parts[2])
            graph.add_edge(u, v, w)

    actual_edges = graph.edge_count()
    if actual_edges != m:
        # Keep the file usable while still making the mismatch visible.
        print(f"[warn] declared edges={m}, loaded unique undirected edges={actual_edges} from {path}")
    return graph


def write_graph(graph: WeightedGraph, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    edges = list(graph.edges())
    with path.open("w", encoding="utf-8") as handle:
        handle.write(f"{graph.n} {len(edges)}\n")
        for u, v, w in edges:
            if float(w).is_integer():
                w_out = str(int(w))
            else:
                w_out = f"{w:.6f}".rstrip("0").rstrip(".")
            handle.write(f"{u} {v} {w_out}\n")


def graph_from_text(text: str) -> WeightedGraph:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        raise ValueError("empty graph text")
    n, _m = map(int, lines[0].split()[:2])
    graph = WeightedGraph.empty(n)
    for line in lines[1:]:
        u, v, w = line.split()[:3]
        graph.add_edge(int(u), int(v), float(w))
    return graph


def graph_to_text(graph: WeightedGraph) -> str:
    edges = list(graph.edges())
    out = [f"{graph.n} {len(edges)}"]
    for u, v, w in edges:
        if float(w).is_integer():
            w_out = str(int(w))
        else:
            w_out = f"{w:.6f}".rstrip("0").rstrip(".")
        out.append(f"{u} {v} {w_out}")
    return "\n".join(out) + "\n"