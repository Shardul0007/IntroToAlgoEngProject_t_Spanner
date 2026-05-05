import pytest

from generators import generate_erdos_renyi_graph
from runner import run_algorithm


@pytest.mark.parametrize(
    ("algorithm", "t"),
    [
        ("greedy_althofer", 1.0),
        ("greedy_althofer", 1.5),
        ("greedy_althofer", 2.0),
        ("greedy_althofer", 3.0),
        ("greedy_althofer", 5.0),
        ("greedy_althofer", 10.0),
        ("baswana_sen", 1.0),
        ("baswana_sen", 1.5),
        ("baswana_sen", 2.0),
        ("baswana_sen", 3.0),
        ("baswana_sen", 5.0),
        ("baswana_sen", 10.0),
        ("external_memory", 1.0),
        ("external_memory", 1.5),
        ("external_memory", 2.0),
        ("external_memory", 3.0),
        ("external_memory", 5.0),
        ("external_memory", 10.0),
        ("distributed", 1.0),
        ("distributed", 1.5),
        ("distributed", 2.0),
        ("distributed", 3.0),
        ("distributed", 5.0),
        ("distributed", 10.0),
        ("parallel", 1.0),
        ("parallel", 1.5),
        ("parallel", 2.0),
        ("parallel", 3.0),
        ("parallel", 5.0),
        ("parallel", 10.0),
        ("three_spanner", 3.0),
    ],
)
def test_all_algorithms_produce_valid_spanners_on_small_graph(algorithm: str, t: float) -> None:
    graph = generate_erdos_renyi_graph(n=10, p=0.35, seed=42)
    _spanner, metrics = run_algorithm(algorithm, graph, t=t, seed=100)
    assert metrics["check_status"] == "YES", f"{algorithm} failed correctness"
    assert metrics["total_edges"] <= graph.edge_count()


@pytest.mark.parametrize(
    ("algorithm", "t"),
    [
        ("greedy_althofer", 1.0),
        ("greedy_althofer", 1.5),
        ("greedy_althofer", 2.0),
        ("greedy_althofer", 3.0),
        ("greedy_althofer", 5.0),
        ("greedy_althofer", 10.0),
        ("baswana_sen", 1.0),
        ("baswana_sen", 1.5),
        ("baswana_sen", 2.0),
        ("baswana_sen", 3.0),
        ("baswana_sen", 5.0),
        ("baswana_sen", 10.0),
        ("external_memory", 1.0),
        ("external_memory", 1.5),
        ("external_memory", 2.0),
        ("external_memory", 3.0),
        ("external_memory", 5.0),
        ("external_memory", 10.0),
        ("distributed", 1.0),
        ("distributed", 1.5),
        ("distributed", 2.0),
        ("distributed", 3.0),
        ("distributed", 5.0),
        ("distributed", 10.0),
        ("parallel", 1.0),
        ("parallel", 1.5),
        ("parallel", 2.0),
        ("parallel", 3.0),
        ("parallel", 5.0),
        ("parallel", 10.0),
        ("three_spanner", 3.0),
    ],
)
def test_all_algorithms_expose_baseline_metrics(algorithm: str, t: float) -> None:
    graph = generate_erdos_renyi_graph(n=12, p=0.3, seed=7)
    _spanner, metrics = run_algorithm(algorithm, graph, t=t, seed=200)

    assert metrics["baseline_time_big_o"]
    assert metrics["baseline_size_big_o"]
    assert metrics["baseline_space_big_o"]
    assert metrics["baseline_time_work_units"] > 0
    assert metrics["baseline_size_upper_bound"] > 0
    assert metrics["baseline_space_work_units"] > 0
    assert metrics["size_to_baseline_ratio"] >= 0
