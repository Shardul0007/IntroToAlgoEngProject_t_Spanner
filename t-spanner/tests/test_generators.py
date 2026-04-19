from tspanner.generators import generate_dense_graph, generate_sparse_graph


def test_dense_generator_returns_connected_like_graph() -> None:
    graph = generate_dense_graph(n=20, density=0.8, seed=7)
    assert graph.n == 20
    assert graph.edge_count() >= 19


def test_sparse_generator_hits_reasonable_edge_count() -> None:
    graph = generate_sparse_graph(n=30, avg_degree=3.2, seed=11)
    expected_edges = int((3.2 * 30) / 2)
    assert graph.edge_count() >= 29
    assert abs(graph.edge_count() - expected_edges) <= 10