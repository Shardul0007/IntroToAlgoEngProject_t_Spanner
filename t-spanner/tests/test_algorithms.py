from generators import generate_erdos_renyi_graph
from runner import run_algorithm


def test_all_algorithms_produce_valid_spanners_on_small_graph() -> None:
    graph = generate_erdos_renyi_graph(n=10, p=0.35, seed=42)
    t = 5
    algorithms = [
        "greedy_althofer",
        "baswana_sen",
        "external_memory",
        "distributed",
        "parallel",
    ]

    for idx, algorithm in enumerate(algorithms):
        _spanner, metrics = run_algorithm(algorithm, graph, t=t, seed=100 + idx)
        assert metrics["check_status"] == "YES", f"{algorithm} failed correctness"
        assert metrics["total_edges"] <= graph.edge_count()
