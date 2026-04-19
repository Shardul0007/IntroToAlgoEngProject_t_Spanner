from tspanner.checker import check_t_spanner
from tspanner.graph import WeightedGraph


def test_checker_detects_valid_spanner() -> None:
    graph = WeightedGraph.from_edges(
        4,
        [
            (1, 2, 1),
            (2, 3, 2),
            (3, 4, 1),
            (1, 4, 5),
            (2, 4, 2),
        ],
    )
    spanner = WeightedGraph.from_edges(4, [(1, 2, 1), (2, 3, 2), (3, 4, 1), (2, 4, 2)])
    result = check_t_spanner(graph, spanner, t=3)
    assert result.status == "YES"


def test_checker_detects_invalid_spanner() -> None:
    graph = WeightedGraph.from_edges(3, [(1, 2, 1), (2, 3, 1), (1, 3, 2)])
    spanner = WeightedGraph.from_edges(3, [(1, 2, 1)])
    result = check_t_spanner(graph, spanner, t=1)
    assert result.status == "NO"