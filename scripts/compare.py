"""Compare saved reports without contacting any provider."""

import argparse
import json
from pathlib import Path

from open_banking_optimization.evaluation.paired import paired_comparison
from open_banking_optimization.tracking.register import compare, replay, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "reports",
        type=Path,
        nargs="+",
        help="Reference report.json followed by candidates",
    )
    parser.add_argument("--samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    records = []
    comparisons = []
    reference = None
    for path in args.reports:
        if path.name != "report.json":
            parser.error("Pass individual report.json files")
        config = json.loads(path.read_text(encoding="utf-8"))["config"]
        result = replay(path.parent)
        if reference is None:
            reference = result.predictions
        else:
            for field in ("dataset", "cohort", "labels", "split"):
                if config[field] != records[0]["config"][field]:
                    parser.error(f"Cannot pair reports with different {field}")
            comparisons.append(
                {
                    "candidate": str(path),
                    **paired_comparison(
                        reference,
                        result.predictions,
                        config["labels"],
                        samples=args.samples,
                        seed=args.seed,
                    ),
                }
            )
        records.append({"config": config, **result.model_dump(exclude={"predictions"})})
    output = {
        **compare(records),
        "reference": str(args.reports[0]),
        "paired": comparisons,
    }
    if args.output:
        write_json(args.output, output)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
