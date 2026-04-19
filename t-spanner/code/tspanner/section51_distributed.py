from __future__ import annotations

from dataclasses import asdict, dataclass

from .baswana_sen import SpannerRunStats, baswana_sen_spanner
from .graph import WeightedGraph


@dataclass
class DistributedRunStats:
    base: SpannerRunStats
    synchronous_rounds: int
    local_processors_per_vertex: int
    message_complexity_estimate: int
    model: str = "CONGEST-like synchronous simulation"

    def to_dict(self) -> dict[str, int | float | str | None]:
        payload = self.base.to_dict()
        payload.update(
            {
                "algorithm": "distributed_baswana_sen",
                "synchronous_rounds": self.synchronous_rounds,
                "local_processors_per_vertex": self.local_processors_per_vertex,
                "message_complexity_estimate": self.message_complexity_estimate,
                "distributed_model": self.model,
            }
        )
        return payload


def distributed_baswana_sen_spanner(
    graph: WeightedGraph,
    t: int,
    seed: int | None = None,
    repair: bool = True,
) -> tuple[WeightedGraph, DistributedRunStats]:
    """Section 5.1 style distributed simulation with round/message accounting."""
    spanner, base = baswana_sen_spanner(graph=graph, t=t, seed=seed, repair=repair)

    k = base.k
    rounds = max(1, 4 * max(0, k - 1) + 1)
    max_degree = max(graph.degree(v) for v in range(1, graph.n + 1)) if graph.n > 0 else 0

    # Coarse message estimate:
    # each iteration scans live adjacency a constant number of times.
    message_estimate = int(6 * graph.edge_count() * max(1, k - 1))

    stats = DistributedRunStats(
        base=base,
        synchronous_rounds=rounds,
        local_processors_per_vertex=max_degree,
        message_complexity_estimate=message_estimate,
    )
    return spanner, stats