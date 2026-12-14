# Open Banking Optimization

## 2026-12-14

- Consolidated the package under `src/open_banking_optimization` and updated Poetry,
  imports, tests and README. Dataset supports train/eval/test and test-only folders.
- Verified with Python and PYTHONPATH=src using `python -m unittest discover -s tests`.
  Five tests passed, including split overlap rejection and a hand-checked macro F1.
- Ran `python scripts/benchmark.py` once. B01 uses NumPy TF-IDF and logistic regression
  on descriptions from dataset_1 (1,000 train, 200 eval). Output is local at
  `reports/b01_direction_eval.json`. Both accuracy and macro F1 were 1.0 because
  synthetic prefixes reveal transaction direction. This only checks pipeline wiring.
  No test split was scored. The script overwrites this report on rerun.
- Poetry installation and live API adapters remain unverified. No Git revision available.

## 2026-12-14 · Research tracker

Added [TODO.md](TODO.md) with the reading queue, baselines, experiments and evidence
requirements. Link checks do not imply completed reviews. No new model runs.

## 2026-12-14 · Migration to uv

Replaced Poetry with uv_build and a standard dev dependency group. With uv 0.13.15
and Python 3.12.14, `uv build --offline` produced an sdist and wheel. Installed the
wheel with uv in a temporary environment inheriting existing runtime dependencies.
All five unittest cases passed against the installed package.

F04 remains open. PyPI DNS resolution failed during `uv lock` and pytest was
unavailable offline. Run `uv sync` with registry access, retain uv.lock and verify
`uv run --locked python -m pytest` in the clean environment.

## 2026-12-14 · Development tools

Verified Ruff and ty in the uv dev group. The existing lockfile predates both
additions. PyPI DNS failed and the offline cache was incomplete. During F04 run
`uv sync`, then `uv run ruff check` and `uv run ty check`.

## 2026-12-14 · Code quality

Ruff 0.17.7 check and format verification, ty 1.4.0 over src, scripts and tests,
and five unittest tests passed. Used VS Code extension binaries and Python 3.12
because uv sync could not reach PyPI. F04 remains open.

## 2026-12-14 · GitHub repository

Confirmed [maxime-rnd/open-banking-optimization](https://github.com/maxime-rnd/open-banking-optimization)
as the public project repository. GitHub reported write access and no branches.
Local Git initialization was blocked by permissions on .git. No origin or push yet.

## 2026-12-14 · D02 and B01

Added four synthetic merchant categories to all 1,800 rows. Verified unchanged
inputs across all splits. Labels are keyed by UUID outside predictor inputs.
Ruff, ty and six tests passed. GitHub main initialized through the connector.
The local uv.lock still needs a refresh for the development tools via uv sync.

Run cba9b557-094e-4f00-9fc0-4e5779ec98c0 via `uv run python scripts/benchmark.py`.
TF-IDF logistic regression trained on 1,000 descriptions and scored 200 eval rows.
Accuracy and macro-F1 were both 1.0 because the four merchants repeat with fixed
labels. Neither test set was scored. Reports remain local under reports/.

## 2026-12-14 · Research package layout

Moved predictors and evaluation into packages with compatible imports. Added
configuration directories, WP1-WP8 study folders, reading and report locations,
and placeholder modules. No new experiments or API adapters were implemented.
Verified all package imports from the built wheel, Ruff, ty and six unit tests.

## Next

Confirm the business taxonomy and add run metadata before broader comparisons.
