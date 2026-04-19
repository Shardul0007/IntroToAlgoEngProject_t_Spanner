from __future__ import annotations

import argparse
import random
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
from tspanner.generators import (
    generate_dense_graph,
    generate_geometric_knn_graph,
    generate_grid_graph,
    generate_scale_free_graph,
    generate_sbm_graph,
    generate_small_world_graph,
    generate_sparse_graph,
)
from tspanner.graph import write_graph


@dataclass(frozen=True)
class Bucket:
    name: str
    n_min: int
    n_max: int
    count: int


def _rand_even(rng: random.Random, lo: int, hi: int) -> int:
    x = rng.randint(lo, hi)
    if x % 2 == 1:
        x += 1
    return x


def _choose_n(rng: random.Random, n_min: int, n_max: int) -> int:
    return rng.randint(n_min, n_max)


def _safe_dir_name(value: str) -> str:
    return value.replace(".", "p").replace(" ", "_")


def generate_one(rng: random.Random, n: int, w_min: int, w_max: int) -> tuple[str, object]:
    """Return (family, graph)."""

    # For large n, avoid dense graphs.
    if n <= 300:
        families = [
            "dense",
            "sparse",
            "geometric_knn",
            "small_world",
            "scale_free",
            "sbm",
            "grid",
            "grid_diag",
        ]
        weights = [2, 3, 2, 2, 2, 2, 1, 1]
    elif n <= 1000:
        families = [
            "sparse",
            "geometric_knn",
            "small_world",
            "scale_free",
            "sbm",
            "grid",
            "grid_diag",
        ]
        weights = [4, 3, 3, 3, 3, 1, 1]
    else:
        families = [
            "sparse",
            "geometric_knn",
            "small_world",
            "scale_free",
            "sbm",
            "grid",
            "grid_diag",
        ]
        weights = [5, 4, 4, 4, 4, 1, 1]

    family = rng.choices(families, weights=weights, k=1)[0]

    if family == "dense":
        density = rng.choice([0.2, 0.4, 0.6, 0.8])
        graph = generate_dense_graph(n=n, density=density, w_min=w_min, w_max=w_max, seed=rng.randint(0, 10**9))
        return f"dense-density{_safe_dir_name(str(density))}", graph

    if family == "sparse":
        avg_degree = rng.choice([3.0, 4.0, 6.0, 8.0, 10.0]) if n <= 1000 else rng.choice([4.0, 6.0, 8.0])
        graph = generate_sparse_graph(
            n=n,
            avg_degree=avg_degree,
            w_min=w_min,
            w_max=w_max,
            seed=rng.randint(0, 10**9),
        )
        return f"sparse-avgdeg{_safe_dir_name(str(avg_degree))}", graph

    if family == "geometric_knn":
        k_nearest = rng.choice([4, 6, 8, 10, 12]) if n <= 1000 else rng.choice([6, 8, 10, 12, 16])
        graph = generate_geometric_knn_graph(
            n=n,
            k_nearest=k_nearest,
            scale=100.0,
            jitter=0.0,
            seed=rng.randint(0, 10**9),
        )
        return f"geometric_knn-k{k_nearest}", graph

    if family == "small_world":
        k_nei = _rand_even(rng, 4, 16) if n <= 1000 else _rand_even(rng, 6, 24)
        beta = rng.choice([0.05, 0.1, 0.2, 0.3])
        graph = generate_small_world_graph(
            n=n,
            k_nei=k_nei,
            beta=beta,
            w_min=w_min,
            w_max=w_max,
            seed=rng.randint(0, 10**9),
        )
        return f"small_world-k{k_nei}-beta{_safe_dir_name(str(beta))}", graph

    if family == "scale_free":
        m_attach = rng.choice([1, 2, 3, 4]) if n <= 1000 else rng.choice([2, 3, 4, 5])
        graph = generate_scale_free_graph(
            n=n,
            m_attach=m_attach,
            w_min=w_min,
            w_max=w_max,
            seed=rng.randint(0, 10**9),
        )
        return f"scale_free-m{m_attach}", graph

    if family == "sbm":
        blocks = rng.choice([3, 4, 5, 6])
        p_in, p_out = rng.choice([(0.35, 0.02), (0.45, 0.03), (0.55, 0.05)])
        graph = generate_sbm_graph(
            n=n,
            blocks=blocks,
            p_in=p_in,
            p_out=p_out,
            w_min=w_min,
            w_max=w_max,
            seed=rng.randint(0, 10**9),
        )
        return f"sbm-b{blocks}-pin{_safe_dir_name(str(p_in))}-pout{_safe_dir_name(str(p_out))}", graph

    if family in {"grid", "grid_diag"}:
        # Make a near-square grid with ~n vertices.
        side = max(2, int(round(n**0.5)))
        width = side
        height = max(2, (n + side - 1) // side)
        diagonals = family == "grid_diag"
        graph = generate_grid_graph(
            width=width,
            height=height,
            diagonals=diagonals,
            w_min=w_min,
            w_max=w_max,
            seed=rng.randint(0, 10**9),
        )
        fam = "grid_diag" if diagonals else "grid"
        return f"{fam}-w{width}-h{height}", graph

    raise AssertionError("unreachable")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate requested datasets in size buckets (connected weighted graphs)."
    )
    parser.add_argument(
        "--out-root",
        default=str(ROOT / "datasets" / "generated"),
        help="Output root (default: datasets/generated)",
    )
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--w-min", type=int, default=1)
    parser.add_argument("--w-max", type=int, default=100)

    parser.add_argument("--small-count", type=int, default=25, help="graphs with n<=300")
    parser.add_argument("--mid-count", type=int, default=25, help="graphs with 300<n<=1000")
    parser.add_argument("--large-count", type=int, default=30, help="graphs with 1000<n<=5000")
    parser.add_argument("--extra-count", type=int, default=20, help="extra random graphs")

    parser.add_argument("--small-n-min", type=int, default=30)
    parser.add_argument("--small-n-max", type=int, default=300)
    parser.add_argument("--mid-n-min", type=int, default=301)
    parser.add_argument("--mid-n-max", type=int, default=1000)
    parser.add_argument("--large-n-min", type=int, default=1001)
    parser.add_argument("--large-n-max", type=int, default=5000)

    args = parser.parse_args()

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    buckets = [
        Bucket("requested_small", args.small_n_min, args.small_n_max, args.small_count),
        Bucket("requested_mid", args.mid_n_min, args.mid_n_max, args.mid_count),
        Bucket("requested_large", args.large_n_min, args.large_n_max, args.large_count),
    ]

    rng = random.Random(args.seed)

    total = 0

    for bucket in buckets:
        out_dir = out_root / bucket.name
        out_dir.mkdir(parents=True, exist_ok=True)

        for i in range(bucket.count):
            n = _choose_n(rng, bucket.n_min, bucket.n_max)
            family_tag, graph = generate_one(rng, n=n, w_min=args.w_min, w_max=args.w_max)
            filename = f"{bucket.name}-{family_tag}-n{graph.n}-sample{i+1}.txt"
            write_graph(graph, out_dir / filename)
            total += 1

    # Extra bucket (free-form n across all ranges)
    extra_dir = out_root / "requested_extra"
    extra_dir.mkdir(parents=True, exist_ok=True)
    for i in range(args.extra_count):
        n = rng.choice(
            [
                rng.randint(args.small_n_min, args.small_n_max),
                rng.randint(args.mid_n_min, args.mid_n_max),
                rng.randint(args.large_n_min, args.large_n_max),
            ]
        )
        family_tag, graph = generate_one(rng, n=n, w_min=args.w_min, w_max=args.w_max)
        filename = f"requested_extra-{family_tag}-n{graph.n}-sample{i+1}.txt"
        write_graph(graph, extra_dir / filename)
        total += 1

    print(f"generated {total} graphs under {out_root}")


if __name__ == "__main__":
    main()
