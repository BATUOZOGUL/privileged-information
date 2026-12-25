"""Run the experiments and write their results as JSON files."""

import argparse
import json
from pathlib import Path

from .experiments import EXPERIMENTS
from .plots import plot_budgets


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiments", nargs="*", help=f"any of: {', '.join(EXPERIMENTS)}")
    parser.add_argument("--data", type=Path, default=Path("data"), help="folder with the datasets")
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--jobs", type=int, default=4, help="processor cores to use")
    options = parser.parse_args()
    if unknown := set(options.experiments) - set(EXPERIMENTS):
        parser.error(f"unknown experiment: {', '.join(sorted(unknown))}")

    options.results.mkdir(parents=True, exist_ok=True)
    for name in options.experiments or EXPERIMENTS:
        print(f"Running {name} ...", flush=True)
        result = EXPERIMENTS[name](options.data, options.jobs)
        text = json.dumps(result, indent=2, default=float)
        (options.results / f"{name}.json").write_text(text + "\n", encoding="utf-8")
        print(text, flush=True)
        if "budgets" in result:
            plot_budgets(result, options.results / "feature-budget.png")


if __name__ == "__main__":
    main()
