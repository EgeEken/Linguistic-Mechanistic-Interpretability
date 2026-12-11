import argparse
import csv
from pathlib import Path

from analysis import plot


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Reproduce Study 0 figures from aggregate CSV files.")
    parser.add_argument("--results", type=Path, default=Path("results/qwen35"))
    parser.add_argument("--out", type=Path, default=Path("figures"))
    args = parser.parse_args()

    tables = []
    for name, floats in (
        ("alignment", ("difference", "lo", "hi")),
        ("geometry", ("heldout_separation",)),
        ("rank", ("heldout_auc",)),
    ):
        with (args.results / f"{name}.csv").open(encoding="utf-8", newline="") as source:
            rows = list(csv.DictReader(source))
        for row in rows:
            row["layer"] = int(row["layer"])
            if name == "rank":
                row["rank"] = int(row["rank"])
            for key in floats:
                row[key] = float(row[key]) if row[key] else float("nan")
        tables.append(rows)

    args.out.mkdir(parents=True, exist_ok=True)
    plot(args.out, *tables)
