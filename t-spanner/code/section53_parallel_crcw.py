from __future__ import annotations

import math
from dataclasses import dataclass

from .baswana_sen import SpannerRunStats, baswana_sen_spanner
from .graph import WeightedGraph


@dataclass
class ParallelCRCWRunStats:
    base: SpannerRunStats
    processors_used: int
    pram_time_steps_estimate: int
    total_work_estimate: int
    hash_space_estimate: int
    model: str = "CRCW PRAM priority write simulation"

    def to_dict(self) -> dict[str, int | float | str | None]:
        payload = self.base.to_dict()
        payload.update(
            {
                "algorithm": "parallel_crcw_baswana_sen",
                "processors_used": self.processors_used,
                "pram_time_steps_estimate": self.pram_time_steps_estimate,
                "total_work_estimate": self.total_work_estimate,
                "hash_space_estimate": self.hash_space_estimate,
                "parallel_model": self.model,
            }
        )
        return payload


def parallel_crcw_baswana_sen_spanner(
    graph: WeightedGraph,
    t: int,
    seed: int | None = None,
    repair: bool = True,
) -> tuple[WeightedGraph, ParallelCRCWRunStats]:
    """Section 5.3 style CRCW-PRAM simulation with parallel work accounting."""
    spanner, base = baswana_sen_spanner(graph=graph, t=t, seed=seed, repair=repair)

    iterations = max(1, base.k - 1)
    processors = max(1, 2 * graph.edge_count())

    # One O(1) parallel phase per major sub-step + a logarithmic overhead for hashing.
    pram_steps = int(5 * iterations + max(1, math.ceil(math.log2(max(2, graph.n)))))
    total_work = processors * pram_steps
    hash_space = max(1, graph.edge_count())

    stats = ParallelCRCWRunStats(
        base=base,
        processors_used=processors,
        pram_time_steps_estimate=pram_steps,
        total_work_estimate=total_work,
        hash_space_estimate=hash_space,
    )
    return spanner, stats