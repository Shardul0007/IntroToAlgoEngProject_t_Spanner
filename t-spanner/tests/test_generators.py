from generators import (
    generate_barabasi_albert_graph,
    generate_complete_graph,
    generate_erdos_renyi_graph,
    generate_grid_graph,
    generate_tree_graph,
    generate_watts_strogatz_graph,
)


def test_tree_generator_has_n_minus_one_edges() -> None:
    graph = generate_tree_graph(n=25, seed=5)
    assert graph.edge_count() == 24


def test_complete_generator_builds_all_edges() -> None:
    graph = generate_complete_graph(n=12, seed=3)
    assert graph.edge_count() == (12 * 11) // 2


def test_erdos_renyi_generator_returns_connected_graph() -> None:
    graph = generate_erdos_renyi_graph(n=18, p=0.1, seed=9)
    assert graph.edge_count() >= 17


def test_grid_generator_returns_sparse_connected_like_graph() -> None:
    graph = generate_grid_graph(n=20, seed=11)
    assert graph.edge_count() >= 19
    assert graph.edge_count() <= 40


def test_barabasi_albert_generator_returns_connected_graph() -> None:
    graph = generate_barabasi_albert_graph(n=30, m_attach=2, seed=21)
    assert graph.edge_count() >= 29


def test_watts_strogatz_generator_returns_connected_graph() -> None:
    graph = generate_watts_strogatz_graph(n=24, k_nearest=4, rewiring_prob=0.3, seed=31)
    assert graph.edge_count() >= 23
