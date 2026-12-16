# Open Banking Optimization

[Research tracker](TODO.md) · [Run history](PROGRESS.md)

Use Python 3.11+ and uv. Run from the repository root.

```sh
uv sync
uv run python -m pytest
uv run python scripts/benchmark.py
uv build
```

```python
from open_banking_optimization import Dataset

dataset = Dataset.from_directory("data/dataset_1")
print(len(dataset.train), len(dataset.eval), len(dataset.test))
row = dataset.train[0]
print(row.description, dataset.labels[row.uuid])
```

- `schemas.py` defines immutable transaction and prediction records.
- `datasets.py` separates the CSV target from the five predictor fields and rejects duplicate IDs.
- `predictors/base.py` defines the shared interface. The TF-IDF baseline lives in
  `predictors/classical.py`. All inference endpoints use the OpenAI Python SDK.
- [Baseline register](configs/models/README.md) covers named models, Tev, versioned prompts,
  metric definitions, control reuse and offline comparisons. The default run is offline.
- Install the pinned environment with `uv sync --locked`.

## Compare prompt versions

```sh
uv run python scripts/benchmark.py --model-type llm --model-name company-model --prompt-version 1.1.0 --dry-run
uv run python scripts/benchmark.py --config configs/experiments/tev.toml --dry-run
```

See the [model guide](configs/models/README.md) for live runs, template publishing and the binary decision utility.

## Research layout

Keep reusable methods in `src/open_banking_optimization/` and study-specific
code in [experiments](experiments/). Each WP directory corresponds to a section
of [TODO.md](TODO.md). The new research packages reserve import paths for future work.
Keep dataset, model and experiment definitions in [configs](configs/).
The current benchmark still runs directly from `scripts/benchmark.py`.
Use [papers](papers/) for reading notes, [notebooks](notebooks/) for exploration
and [reports](reports/) for local outputs.

Run `uv run python scripts/generate_data.py` to overwrite the four synthetic CSVs.
Debits are negative and credits positive. Dataset 1 contains chronological train,
validation and test splits (1000/200/300). Dataset 2 has 300 test transactions
with different merchants and wording. Reserve both test sets for final evaluation.

### Synthetic merchant categories

The sixth CSV column, `label`, describes the merchant sector for both debits and credits.
The loader maps labels by UUID and passes only the five input fields to predictors.
Five-column files remain supported for unlabeled inference.

| Label | Dataset 1 | Dataset 2 |
|---|---|---|
| groceries | MARCHE LUNE | Green Basket |
| transport | VELO BLEU | City Wheels |
| dining | CAFE MISTRAL | Bean House |
| entertainment | STUDIO NORD | West Media |

The benchmark fits on dataset_1/train and scores dataset_1/eval. Each merchant
has one fixed category and appears in both splits. Perfect scores here only
demonstrate recognition of familiar merchants. The business taxonomy is pending.

## Optimization studies

See [WP1-WP3 and feature engineering](experiments/STUDIES.md) and [the Python defaults](configs/config.py). Start with `uv run python scripts/study.py prompts --limit 4` against local Ollama.
