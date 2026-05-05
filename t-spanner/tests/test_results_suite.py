import pytest

from runner.results_suite_impl import _build_family_specs, _effective_erdos_probability


def test_practical_size_profile_uses_larger_graphs_than_legacy_defaults() -> None:
    specs = _build_family_specs(graphs_per_family=3, n_values=None, size_profile="practical")
    by_name = {spec.name: spec for spec in specs}

    assert max(by_name["trees"].n_values) > 64
    assert max(by_name["grid_graphs"].n_values) > 64
    assert max(by_name["complete_graphs"].n_values) == 64
    assert "barabasi_albert" not in by_name
    assert "watts_strogatz" not in by_name


def test_effective_erdos_probability_caps_large_dense_instances() -> None:
    capped = _effective_erdos_probability(base_probability=0.4, n=512, max_expected_degree=12.0)
    assert capped == pytest.approx(12.0 / 511.0)
    assert capped < 0.4
