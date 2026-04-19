from __future__ import annotations

import math
from dataclasses import dataclass

from .baswana_sen import SpannerRunStats, baswana_sen_spanner
from .graph import WeightedGraph


@dataclass
class ExternalMemoryRunStats:
    base: SpannerRunStats
    block_size_edges: int
    scan_passes: int
    sort_passes: int
    block_transfers_estimate: int
    model: str = "Aggarwal-Vitter external-memory simulation"

    def to_dict(self) -> dict[str, int | float | str | None]:
        payload = self.base.to_dict()
        payload.update(
            {
                "algorithm": "external_memory_baswana_sen",
                "block_size_edges": self.block_size_edges,
                "scan_passes": self.scan_passes,
                "sort_passes": self.sort_passes,
                "block_transfers_estimate": self.block_transfers_estimate,
                "external_memory_model": self.model,
            }
        )
        return payload


def external_memory_baswana_sen_spanner(
    graph: WeightedGraph,
    t: int,
    block_size_edges: int = 4096,
    seed: int | None = None,
    repair: bool = True,
) -> tuple[WeightedGraph, ExternalMemoryRunStats]:
    """Section 5.2 style simulation with scan/sort I/O accounting."""
    spanner, base = baswana_sen_spanner(graph=graph, t=t, seed=seed, repair=repair)

    iterations = max(0, base.k - 1)
    scan_passes = 4 * iterations + 2
    sort_passes = 2 * iterations

    items = graph.edge_count() + graph.n
    blocks_per_pass = math.ceil(max(1, items) / max(1, block_size_edges))
    block_transfers_estimate = blocks_per_pass * (scan_passes + sort_passes)

    stats = ExternalMemoryRunStats(
        base=base,
        block_size_edges=block_size_edges,
        scan_passes=scan_passes,
        sort_passes=sort_passes,
        block_transfers_estimate=block_transfers_estimate,
    )
    return spanner, stats