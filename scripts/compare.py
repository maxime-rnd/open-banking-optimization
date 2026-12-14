"""Compare runs offline after varying a single factor."""

import json
import sys
from pathlib import Path

from open_banking_optimization.tracking.register import compare, replay


def main():
    records = []
    for report in sys.argv[1:]:
        path = Path(report)
        result = replay(path.parent)
        config = json.loads(path.read_text(encoding="utf-8"))["config"]
        records.append({"config": config, **result.model_dump(exclude={"predictions"})})
    print(json.dumps(compare(records), indent=2))


if __name__ == "__main__":
    main()
