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

## 2026-12-14 · Baseline register and I03

Run 03f4ae0d9df34743958ee1631d6301ff used 1,000 training and the same 200 eval
rows for B01 and B02. Neither test set was scored. Reports and UUID-level predictions
are local in reports/register/<run>/<baseline>/. Both scored 1.0 on accuracy,
macro/weighted F1, ROC-AUC, PR-AUC and all four empirical recall caps. AURC was
zero and coverage at 95% accuracy was 100%. All outputs were valid.

| Model | ECE | Brier | NLL | p50 / p95 / p99 ms |
|---|---:|---:|---:|---|
| B01 | 0.02595 | 0.001464 | 0.02652 | 0.037 / 0.060 / 0.093 |
| B02 | 0.00000285 | 1.08e-11 | 0.00000285 | 0.698 / 1.232 / 1.433 |

Same merchants repeat. With 148-152 negatives per class, 0.1% allows zero false
positives. These results do not establish production calibration or risk performance.
Matched B02 seed 43 run a2801b1f55a14d5aa53830525f03af73 gave zero sample variance
in accuracy and both F1 scores vs seed 42. A deterministic fit can ignore seed changes.

OpenAI SDK 3.31.0, LightGBM 4.7.0 and scikit-learn 1.9.1 used from installed
packages. All 12 tests passed, including mocked B03-B09 requests and B04/B07 reuse.
Ollama timed out and registry DNS blocked lock refresh. No real API benchmark yet.

## 2026-12-14 · Named benchmarks and prompt releases

Added validated CLI/TOML variants, immutable merchant-category 1.0.0 and 1.1.0
templates, release hashes and snapshots, plus SystemOne choice and binary calls
through the OpenAI SDK. Legacy IDs remain available for old automation.
Verified 16 tests, lint, types, packaged JSON, a chat dry run and five offline
eval rows. Version changes produced separate mock calls and exact repeats reused
the control. The local Ollama server accepted the route but returned model not
found. DNS blocked the Tev pull. B10 has no live scores.

## 2026-12-14 · F04 and I04

Refreshed uv.lock and verified uv sync --locked on Linux with Python 3.12.16,
uv 0.13.15, Ruff 0.17.7 and ty 1.4.0. All 20 tests passed. Checked remote
main through GitHub because direct cloning failed TLS verification.
The paired comparison now checks dataset identity, taxonomy, UUID order and truth.
Run 8458406cddf34d8e91f1bbac70e8c049 used 200 eval rows. B02 vs B01 had
200 ties, no discordant outcomes and zero macro-F1 difference across 2,000
bootstrap replicates (seed 42). No test rows scored or API credits consumed.

## Next

Validate live decision models and compare on a richer development set.

## 2026-12-16

Added TXT prompt releases (including decision state), configs/study.toml, a budgeted
OpenAI SDK study runner, search adaptations, definition variants, retrieval and
feature selection. See [commands and limitations](experiments/STUDIES.md).
Local artifacts under reports/studies/ are excluded from Git. No test split was
scored. No paid endpoint was used. Synthetic pilots only, no research sign-off.

- Manual pilot 1d5575f920954fa79ce873cfa6fded66 used eight eval rows.
- Candidate pilot c10ea5ad561044699971c0bf5ca0b923 used Qwen3 4B as optimizer,
  four development rows from train, 20 new candidates plus the parent per target
  and four eval rows. 88 search requests per source, 208 total. Unknown prices.
  Macro-F1 on Qwen / Tev was 0.100 / 0.250 from Qwen and 0.100 / 0.375 from Tev.
  Best manual scores were 0.100 / 0.333. Tev is a proxy, Jev remains unverified.
- Transfer pilots: OPRO abc44b07, ProTeGi 7764a344, MIPROv2 ef9142e2,
  TextGrad b97f3a3a, GEPA definitions 3c153603 and joint 19741c2b.
  Earlier duplicate proposals and runaway critiques prompted structured outputs.
- Label pilots 7bbde504 and 4f51cd9d cover the eight catalog and runtime variants.
  Retrieval 23530ab7 covers all selectors at k=3 and five MMR settings on one row.
- Feature pilots on the same 40 eval rows, one round each: baseline macro-F1
  0.736, tree-guided 0.736 (87917cc0), CAAFE-style 0.784 (9f59b0bf),
  interactions 1.000 (63076f69). The latter selected contains:studio, a synthetic
  shortcut. Do not extrapolate to new merchants.
- Ruff and ty passed. 26 unittest tests passed with a separate local Python 3.12
  runtime. The Windows project venv launcher was inaccessible to uv.
- Next: richer merchant groups, full paired runs with matched pricing, more seeds,
  Jev and external implementation comparisons.

### 2026-12-16 | Python study configuration

Replaced configs/study.toml with configs/config.py. Verified all seven sections
against the previous defaults. Partial Python overrides and CLI options retain
per-study isolation. Remote access still requires a CLI opt-in. Baseline benchmark
TOML files are unchanged. Ruff, ty and 27 unittest tests passed. No model calls.
