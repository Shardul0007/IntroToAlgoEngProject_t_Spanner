from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


def _load_rows(csv_path: str | Path) -> list[dict[str, str]]:
    with Path(csv_path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _safe_float(value: str) -> float:
    try:
        if value is None:
            return math.nan
        s = str(value).strip()
        if not s:
            return math.nan
        return float(s)
    except (TypeError, ValueError):
        return math.nan


def _mean_ignore_nan(values: list[float]) -> float:
    clean = [v for v in values if v is not None and math.isfinite(v)]
    if not clean:
        return math.nan
    return float(sum(clean) / len(clean))


def _has_any_finite_metric(rows: list[dict[str, str]], metric_key: str) -> bool:
    for row in rows:
        value = _safe_float(row.get(metric_key, ""))
        if math.isfinite(value):
            return True
    return False


def _group_metric_by_algo_and_t(rows: list[dict[str, str]], metric_key: str) -> dict[str, dict[int, list[float]]]:
    grouped: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        algo = row.get("algorithm", "unknown")
        t = int(float(row.get("t", "0")))
        grouped[algo][t].append(_safe_float(row.get(metric_key, "")))
    return grouped


def plot_metric_by_t(
    csv_path: str | Path,
    metric_key: str,
    out_png: str | Path,
    title: str,
    ylabel: str,
) -> None:
    rows = _load_rows(csv_path)
    grouped = _group_metric_by_algo_and_t(rows, metric_key)

    plt.figure(figsize=(10, 6))
    for algo, t_map in sorted(grouped.items()):
        ts = sorted(t_map)
        vals = [_mean_ignore_nan(t_map[t]) for t in ts]
        xs, ys = [], []
        for x, y in zip(ts, vals):
            if math.isfinite(y):
                xs.append(x)
                ys.append(y)
        if xs:
            plt.plot(xs, ys, marker="o", label=algo)

    plt.title(title)
    plt.xlabel("t")
    plt.ylabel(ylabel)
    plt.grid(True, alpha=0.3)

    handles, labels = plt.gca().get_legend_handles_labels()
    if handles and labels:
        plt.legend()

    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_png, dpi=180)
    plt.close()


def plot_metric_vs_expected_by_t(
    csv_path: str | Path,
    actual_metric_key: str,
    expected_metric_key: str,
    out_png: str | Path,
    title: str,
    ylabel: str,
    *,
    scale_expected_to_actual: bool,
) -> None:
    rows = _load_rows(csv_path)
    grouped_actual = _group_metric_by_algo_and_t(rows, actual_metric_key)
    grouped_expected = _group_metric_by_algo_and_t(rows, expected_metric_key)

    plt.figure(figsize=(11, 6))

    for algo in sorted(set(grouped_actual.keys()) | set(grouped_expected.keys())):
        actual_map = grouped_actual.get(algo, {})
        expected_map = grouped_expected.get(algo, {})
        ts = sorted(set(actual_map.keys()) | set(expected_map.keys()))

        actual_pairs = [(t, _mean_ignore_nan(actual_map.get(t, []))) for t in ts]
        expected_pairs = [(t, _mean_ignore_nan(expected_map.get(t, []))) for t in ts]

        xs_actual = [t for t, y in actual_pairs if math.isfinite(y)]
        ys_actual = [y for _, y in actual_pairs if math.isfinite(y)]
        if xs_actual:
            plt.plot(xs_actual, ys_actual, marker="o", linewidth=2.0, label=f"{algo} actual")

        xs_expected = [t for t, y in expected_pairs if math.isfinite(y)]
        ys_expected = [y for _, y in expected_pairs if math.isfinite(y)]

        if xs_expected and ys_expected:
            if scale_expected_to_actual:
                paired = []
                actual_by_t = {t: y for t, y in actual_pairs if math.isfinite(y)}
                for t, expected_y in expected_pairs:
                    actual_y = actual_by_t.get(t)
                    if actual_y is None:
                        continue
                    if expected_y <= 0 or not math.isfinite(expected_y):
                        continue
                    paired.append(actual_y / expected_y)

                scale = _mean_ignore_nan(paired) if paired else math.nan
                if math.isfinite(scale):
                    ys_expected = [y * scale for y in ys_expected]

            plt.plot(
                xs_expected,
                ys_expected,
                linestyle="--",
                linewidth=2.0,
                alpha=0.85,
                label=f"{algo} expected",
            )

    plt.title(title)
    plt.xlabel("t")
    plt.ylabel(ylabel)
    plt.grid(True, alpha=0.3)

    handles, labels = plt.gca().get_legend_handles_labels()
    if handles and labels:
        plt.legend(ncol=2)

    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_png, dpi=180)
    plt.close()


def create_standard_plots(csv_path: str | Path, out_dir: str | Path) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = _load_rows(csv_path)

    plots = []

    plot_metric_by_t(
        csv_path,
        "total_edges",
        out_dir / "sparsity_by_t.png",
        "Spanner Sparsity vs t",
        "Total Edges (lower is better)",
    )
    plots.append(out_dir / "sparsity_by_t.png")

    if _has_any_finite_metric(rows, "baseline_size_upper_bound"):
        plot_metric_vs_expected_by_t(
            csv_path,
            "total_edges",
            "baseline_size_upper_bound",
            out_dir / "sparsity_vs_expected_by_t.png",
            "Spanner Sparsity: Actual vs Expected",
            "Edges",
            scale_expected_to_actual=False,
        )
        plots.append(out_dir / "sparsity_vs_expected_by_t.png")

    plot_metric_by_t(
        csv_path,
        "total_time_ms",
        out_dir / "runtime_by_t.png",
        "Algorithm Runtime vs t",
        "Total Time (ms)",
    )
    plots.append(out_dir / "runtime_by_t.png")

    if _has_any_finite_metric(rows, "baseline_time_work_units"):
        plot_metric_vs_expected_by_t(
            csv_path,
            "total_time_ms",
            "baseline_time_work_units",
            out_dir / "runtime_vs_expected_by_t.png",
            "Runtime: Actual vs Expected Complexity",
            "Time (ms), expected curves scaled per algorithm",
            scale_expected_to_actual=True,
        )
        plots.append(out_dir / "runtime_vs_expected_by_t.png")

    plot_metric_by_t(
        csv_path,
        "avg_stretch",
        out_dir / "avg_stretch_by_t.png",
        "Average Stretch vs t",
        "Average Path Stretch",
    )
    plots.append(out_dir / "avg_stretch_by_t.png")

    plot_metric_by_t(
        csv_path,
        "max_stretch",
        out_dir / "max_stretch_by_t.png",
        "Maximum Stretch vs t",
        "Maximum Path Stretch",
    )
    plots.append(out_dir / "max_stretch_by_t.png")

    if _has_any_finite_metric(rows, "baseline_size_upper_bound"):
        plot_metric_by_t(
            csv_path,
            "baseline_size_upper_bound",
            out_dir / "baseline_size_upper_bound_by_t.png",
            "Theoretical Size Baseline vs t",
            "Baseline Upper Bound (k n^(1+1/k))",
        )
        plots.append(out_dir / "baseline_size_upper_bound_by_t.png")

    if _has_any_finite_metric(rows, "size_to_baseline_ratio"):
        plot_metric_by_t(
            csv_path,
            "size_to_baseline_ratio",
            out_dir / "size_to_baseline_ratio_by_t.png",
            "Observed Size / Theoretical Baseline vs t",
            "Ratio (observed edges / baseline upper bound)",
        )
        plots.append(out_dir / "size_to_baseline_ratio_by_t.png")

    if _has_any_finite_metric(rows, "baseline_time_work_units"):
        plot_metric_by_t(
            csv_path,
            "baseline_time_work_units",
            out_dir / "baseline_time_work_units_by_t.png",
            "Theoretical Time Baseline Proxy vs t",
            "Baseline Work Units",
        )
        plots.append(out_dir / "baseline_time_work_units_by_t.png")

    return plots
