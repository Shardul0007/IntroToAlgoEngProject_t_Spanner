from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
from tspanner.generators import (
    export_generated_graphs,
    generate_grid_graph,
)
from tspanner.graph import write_graph


@dataclass(frozen=True)
class SweepSpec:
    family: str
    n: int
    params: dict[str, object]


def parse_csv_ints(value: str) -> list[int]:
    parts = [p.strip() for p in value.split(",") if p.strip()]
    return [int(p) for p in parts]


def parse_csv_str(value: str) -> list[str]:
    return [p.strip() for p in value.split(",") if p.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Generate lots of synthetic weighted connected graphs across multiple families. "
            "Outputs to datasets/generated/<family>/ in the repo's standard text format."
        )
    )
    parser.add_argument(
        "--out-root",
        default=str(ROOT / "datasets" / "generated"),
        help="root output directory (default: datasets/generated)",
    )
    parser.add_argument(
        "--families",
        default="dense,sparse,geometric_knn,small_world,scale_free,sbm,grid",
        help="comma-separated families",
    )
    parser.add_argument(
        "--n-values",
        default="30,50,80,120",
        help="comma-separated vertex counts",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=5,
        help="graphs per (family, n, parameter-setting)",
    )
    parser.add_argument("--seed", type=int, default=1)

    # Common weight range for non-geometric families
    parser.add_argument("--w-min", type=int, default=1)
    parser.add_argument("--w-max", type=int, default=100)

    args = parser.parse_args()

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    families = set(parse_csv_str(args.families))
    n_values = parse_csv_ints(args.n_values)

    specs: list[SweepSpec] = []

    # Parameter grids (small but diverse; adjust freely).
    for n in n_values:
        if "dense" in families:
            for density in (0.2, 0.5, 0.8):
                specs.append(SweepSpec("dense", n, {"density": density, "w_min": args.w_min, "w_max": args.w_max}))

        if "sparse" in families:
            for avg_degree in (3.0, 5.0, 8.0):
                specs.append(
                    SweepSpec(
                        "sparse",
                        n,
                        {"avg_degree": avg_degree, "w_min": args.w_min, "w_max": args.w_max},
                    )
                )

        if "geometric_knn" in families:
            for k_nearest in (4, 8, 12):
                specs.append(
                    SweepSpec(
                        "geometric_knn",
                        n,
                        {"k_nearest": k_nearest, "scale": 100.0, "jitter": 0.0},
                    )
                )

        if "small_world" in families:
            for k_nei in (4, 8, 12):
                for beta in (0.1, 0.3):
                    specs.append(
                        SweepSpec(
                            "small_world",
                            n,
                            {"k_nei": k_nei, "beta": beta, "w_min": args.w_min, "w_max": args.w_max},
                        )
                    )

        if "scale_free" in families:
            for m_attach in (2, 3, 4):
                specs.append(
                    SweepSpec(
                        "scale_free",
                        n,
                        {"m_attach": m_attach, "w_min": args.w_min, "w_max": args.w_max},
                    )
                )

        if "sbm" in families:
            for blocks in (3, 5):
                for p_in, p_out in ((0.35, 0.03), (0.50, 0.05)):
                    specs.append(
                        SweepSpec(
                            "sbm",
                            n,
                            {
                                "blocks": blocks,
                                "p_in": p_in,
                                "p_out": p_out,
                                "w_min": args.w_min,
                                "w_max": args.w_max,
                            },
                        )
                    )

        if "grid" in families:
            # Choose a near-square grid close to n.
            side = max(2, int(round(n**0.5)))
            width = side
            height = max(2, int(math.ceil(n / side)))
            # Use two variants: orthogonal and diagonal grid.
            specs.append(SweepSpec("grid", width * height, {"width": width, "height": height, "diagonals": False}))
            specs.append(SweepSpec("grid_diag", width * height, {"width": width, "height": height, "diagonals": True}))

    total = 0
    for spec_idx, spec in enumerate(specs):
        base_seed = args.seed + 100000 * spec_idx
        family_dir = out_root / spec.family
        family_dir.mkdir(parents=True, exist_ok=True)

        if spec.family in {"dense", "sparse", "geometric_knn", "small_world", "scale_free", "sbm"}:
            paths = export_generated_graphs(
                out_dir=family_dir,
                kind=spec.family,
                count=args.count,
                n=spec.n,
                seed=base_seed,
                **spec.params,
            )
            # Rename to include params for readability.
            for i, p in enumerate(paths):
                parts = [spec.family, f"n{spec.n}"]
                for k, v in spec.params.items():
                    if k in {"w_min", "w_max"}:
                        continue
                    parts.append(f"{k}{v}")
                parts.append(f"sample{i+1}")
                new_name = "-".join(str(x).replace(".", "p") for x in parts) + ".txt"
                new_path = family_dir / new_name
                p.replace(new_path)
            total += len(paths)

        elif spec.family in {"grid", "grid_diag"}:
            for i in range(args.count):
                seed = base_seed + i
                graph = generate_grid_graph(
                    width=int(spec.params["width"]),
                    height=int(spec.params["height"]),
                    diagonals=bool(spec.params["diagonals"]),
                    w_min=args.w_min,
                    w_max=args.w_max,
                    seed=seed,
                )
                name = f"{spec.family}-w{spec.params['width']}-h{spec.params['height']}-n{graph.n}-sample{i+1}.txt"
                write_graph(graph, family_dir / name)
                total += 1
        else:
            raise SystemExit(f"Unknown family in spec: {spec.family}")

    print(f"generated {total} graphs under {out_root}")


if __name__ == "__main__":
    main()
