from tspanner.generators import generate_dense_graph
from tspanner.runner import run_algorithm


def test_all_algorithms_produce_valid_spanners_on_small_graph() -> None:
    graph = generate_dense_graph(n=10, density=0.6, seed=42)
    t = 5
    algorithms = [
        "baswana_sen",
        "distributed",
        "external_memory",
        "parallel_crcw",
        "greedy_althofer",
        "thorup_zwick_like",
    ]

    for idx, algo in enumerate(algorithms):
        _spanner, metrics = run_algorithm(algo, graph, t=t, seed=100 + idx)
        assert metrics["check_status"] == "YES", f"{algo} failed correctness"
        assert metrics["total_edges"] <= graph.edge_count()