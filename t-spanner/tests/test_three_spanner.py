import pytest

from checker import check_t_spanner
from three_spanner import three_spanner_spanner
from utils.graph import WeightedGraph


def test_three_spanner_matches_checker_on_weighted_graph() -> None:
    graph = WeightedGraph.from_edges(
        6,
        [
            (1, 2, 1),
            (2, 3, 2),
            (3, 4, 1),
            (4, 5, 2),
            (5, 6, 1),
            (1, 6, 6),
            (2, 5, 3),
            (1, 3, 4),
            (3, 6, 4),
        ],
    )
    spanner, stats = three_spanner_spanner(graph, t=3, seed=19)
    result = check_t_spanner(graph, spanner, t=3)

    assert result.status == "YES"
    assert stats.total_edges <= graph.edge_count()
    assert stats.baseline_time_work_units > 0
    assert stats.baseline_space_work_units > 0


def test_three_spanner_rejects_non_three_stretch_values() -> None:
    graph = WeightedGraph.from_edges(3, [(1, 2, 1), (2, 3, 1), (1, 3, 2)])
    with pytest.raises(ValueError):
        three_spanner_spanner(graph, t=5, seed=1)
