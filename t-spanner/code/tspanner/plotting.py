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


def plot_metric_by_t(
    csv_path: str | Path,
    metric_key: str,
    out_png: str | Path,
    title: str,
    ylabel: str,
) -> None:
    rows = _load_rows(csv_path)
    grouped: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))

    for row in rows:
        algo = row.get("algorithm", "unknown")
        t = int(float(row.get("t", "0")))
        grouped[algo][t].append(_safe_float(row.get(metric_key, "")))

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


def create_standard_plots(csv_path: str | Path, out_dir: str | Path) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    outputs = [
        out_dir / "runtime_vs_t.png",
        out_dir / "edges_vs_t.png",
        out_dir / "max_stretch_vs_t.png",
    ]

    plot_metric_by_t(
        csv_path=csv_path,
        metric_key="total_time_ms",
        out_png=outputs[0],
        title="Runtime vs t",
        ylabel="Runtime (ms)",
    )
    plot_metric_by_t(
        csv_path=csv_path,
        metric_key="total_edges",
        out_png=outputs[1],
        title="Spanner Edges vs t",
        ylabel="Edges in Spanner",
    )
    plot_metric_by_t(
        csv_path=csv_path,
        metric_key="check_max_stretch",
        out_png=outputs[2],
        title="Max Stretch vs t",
        ylabel="Max Stretch",
    )

    return outputs