from __future__ import annotations

import argparse
import json
from pathlib import Path

from tspanner.checker import check_t_spanner
from tspanner.graph import read_graph


def main() -> None:
    parser = argparse.ArgumentParser(description="Check t-spanner correctness using Floyd-Warshall/Dijkstra")
    parser.add_argument("--original", required=True, help="path to original graph file")
    parser.add_argument("--spanner", required=True, help="path to spanner graph file")
    parser.add_argument("--t", required=True, type=int, help="target stretch t")
    parser.add_argument("--out", default="", help="optional output json file")
    args = parser.parse_args()

    original = read_graph(args.original)
    spanner = read_graph(args.spanner)

    result = check_t_spanner(original, spanner, args.t).to_dict()
    payload = json.dumps(result, indent=2)
    print(payload)

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(payload + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()