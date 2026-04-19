from __future__ import annotations

from pathlib import Path

import typer

from .generators import export_generated_graphs, generate_dense_graph, generate_sparse_graph
from .graph import read_graph, write_graph
from .plotting import create_standard_plots
from .runner import ALGORITHM_NAMES, benchmark_dataset, run_and_export

app = typer.Typer(help="t-spanner project CLI")


@app.command("generate-graph")
def generate_graph(
    kind: str = typer.Argument(..., help="dense or sparse"),
    n: int = typer.Argument(..., help="number of vertices"),
    out_path: Path = typer.Argument(..., help="output graph file"),
    density: float = typer.Option(0.7, help="edge probability for dense generator"),
    avg_degree: float = typer.Option(3.0, help="target average degree for sparse generator"),
    seed: int = typer.Option(1, help="random seed"),
) -> None:
    if kind == "dense":
        graph = generate_dense_graph(n=n, density=density, seed=seed)
    elif kind == "sparse":
        graph = generate_sparse_graph(n=n, avg_degree=avg_degree, seed=seed)
    else:
        raise typer.BadParameter("kind must be 'dense' or 'sparse'")

    write_graph(graph, out_path)
    typer.echo(f"wrote {kind} graph to {out_path} with n={graph.n}, m={graph.edge_count()}")


@app.command("generate-dataset")
def generate_dataset(
    kind: str = typer.Argument(..., help="dense or sparse"),
    count: int = typer.Argument(..., help="number of graphs"),
    n: int = typer.Argument(..., help="vertices per graph"),
    out_dir: Path = typer.Argument(..., help="output directory"),
    density: float = typer.Option(0.7, help="edge probability for dense graphs"),
    avg_degree: float = typer.Option(3.0, help="target average degree for sparse graphs"),
    seed: int = typer.Option(1, help="base random seed"),
) -> None:
    kwargs = {"density": density} if kind == "dense" else {"avg_degree": avg_degree}
    paths = export_generated_graphs(
        out_dir=out_dir,
        kind=kind,
        count=count,
        n=n,
        seed=seed,
        **kwargs,
    )
    typer.echo(f"generated {len(paths)} graphs in {out_dir}")


@app.command("run")
def run_single(
    algorithm: str = typer.Argument(..., help=f"one of: {sorted(ALGORITHM_NAMES)}"),
    graph_path: Path = typer.Argument(..., help="input graph file"),
    t: int = typer.Argument(..., help="target stretch"),
    out_dir: Path = typer.Argument(..., help="output directory"),
    seed: int = typer.Option(1, help="random seed"),
) -> None:
    if algorithm not in ALGORITHM_NAMES:
        raise typer.BadParameter(f"unknown algorithm '{algorithm}'")

    out_dir.mkdir(parents=True, exist_ok=True)
    base = graph_path.stem
    out_graph = out_dir / f"{base}.{algorithm}.spanner.txt"
    out_metrics = out_dir / f"{base}.{algorithm}.metrics.json"
    metrics = run_and_export(
        algorithm=algorithm,
        graph_path=graph_path,
        t=t,
        out_graph_path=out_graph,
        out_metrics_path=out_metrics,
        seed=seed,
    )
    typer.echo(f"wrote spanner to {out_graph}")
    typer.echo(f"wrote metrics to {out_metrics}")
    typer.echo(f"status={metrics.get('check_status')} max_stretch={metrics.get('check_max_stretch')}")


@app.command("benchmark")
def run_benchmark(
    dataset_glob: str = typer.Argument(..., help="glob for graph files, e.g. datasets/generated/sparse/*.txt"),
    algorithms: str = typer.Option(
        "baswana_sen,distributed,external_memory,parallel_crcw,greedy_althofer,thorup_zwick_like",
        help="comma-separated algorithm list",
    ),
    t_values: str = typer.Option("3,5,7", help="comma-separated t values"),
    out_csv: Path = typer.Option(Path("metrics/benchmarks/benchmark.csv"), help="output csv path"),
    plots_dir: Path = typer.Option(Path("artifacts/plots"), help="output plot directory"),
    seed: int = typer.Option(1, help="base random seed"),
    no_check: bool = typer.Option(False, "--no-check", help="skip t-spanner correctness checking"),
    no_repair: bool = typer.Option(False, "--no-repair", help="disable exactness repair/augmentation"),
    check_max_n: int | None = typer.Option(
        None,
        "--check-max-n",
        help="if set, skip correctness checks when n > this",
    ),
    repair_max_n: int | None = typer.Option(
        None,
        "--repair-max-n",
        help="if set, disable repair when n > this",
    ),
) -> None:
    dataset_paths = sorted(Path().glob(dataset_glob))
    if not dataset_paths:
        raise typer.BadParameter(f"no dataset files matched '{dataset_glob}'")

    algo_list = [a.strip() for a in algorithms.split(",") if a.strip()]
    for algo in algo_list:
        if algo not in ALGORITHM_NAMES:
            raise typer.BadParameter(f"unknown algorithm '{algo}'")

    t_list = [int(v.strip()) for v in t_values.split(",") if v.strip()]
    rows = benchmark_dataset(
        dataset_paths,
        algo_list,
        t_list,
        out_csv=out_csv,
        seed=seed,
        check=not no_check,
        repair=not no_repair,
        check_max_n=check_max_n,
        repair_max_n=repair_max_n,
    )
    plots = create_standard_plots(out_csv, plots_dir)

    typer.echo(f"wrote {len(rows)} benchmark rows to {out_csv}")
    for plot in plots:
        typer.echo(f"wrote plot {plot}")


if __name__ == "__main__":
    app()


def main() -> None:
    """Console entry point for `tspanner` and `python -m tspanner`."""

    app()