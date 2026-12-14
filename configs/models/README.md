# Named benchmarks

Run from the repository root. Without arguments the script compares both TF-IDF models.
Select a method with `--model-type`, an API deployment with `--model-name` and a compatible
`--strategy`. Internal research IDs remain in reports for traceability.

| Type | Strategy | Default model environment variable |
|---|---|---|
| tfidf-logistic, tfidf-lightgbm | supervised | Offline |
| embedding | supervised, frozen embeddings and logistic regression | EMBEDDING_MODEL |
| llm | zero-shot, few-shot, logprobs | LLM_MODEL |
| jev | zero-shot, few-shot via a chat-compatible gateway | JEV_MODEL |
| local | zero-shot chat on loopback | LOCAL_MODEL |
| decision | zero-shot SystemOne choices, including Tev | DECISION_MODEL |

```sh
uv run python scripts/benchmark.py --help
uv run python scripts/benchmark.py --model-type tfidf-lightgbm --seed 42
uv run python scripts/benchmark.py --model-type llm --model-name company-model --strategy few-shot --shots-per-class 2 --prompt-version 1.1.0 --temperature 0 --top-p 0.9 --max-tokens 32 --limit 10 --dry-run
uv run python scripts/benchmark.py --config configs/experiments/chat.toml --model-name company-model --dry-run
```

[Chat matrix](../experiments/chat.toml) compares two strategies. [Tev matrix](../experiments/tev.toml)
compares two releases. Add one [[models]] section per variant. CLI model flags override every
entry. [run] supports data, output, limit and target. Paths resolve from the working directory.
Evaluation always uses the same ordered eval rows. `--limit` caps evaluation only.

Use OPENAI_BASE_URL including /v1 and OPENAI_API_KEY for the company gateway.
Alternatively set PREFIX_BASE_URL and PREFIX_API_KEY using the uppercase model type.
`--base-url` overrides the URL and requires the provider-specific credential by default.
`--api-key-env` names a credential variable. Never pass a key as an argument.
Use `--prices INPUT OUTPUT` for rates per million tokens, `--timeout` for seconds,
`--batch-size` for training embeddings and `--top-logprobs` for codebook scoring.

Replace `--dry-run` with `--allow-api --max-calls N` for live runs. The cap counts
logical requests before control reuse, including training embedding batches.
There are no automatic retries or monetary limit. Use a versioned deployment ID.
Successful zero-shot runs with identical settings are reused unless `--repeat` is set.

## Ollama and Tev

Start Ollama locally. The default Tev endpoint is http://127.0.0.1:11434/v1.
The OpenAI SDK posts to /systemone under this base, using the
[Tev decision contract](https://ollama.com/library/tev1:0.8b).
The binary utility asks one question and prints P(true) and the decision at 0.5.
The benchmark uses a choice question over the training taxonomy (2-26 labels).
Provider confidence measures concentration and is recorded separately from the selected probability.

```sh
ollama pull tev1:0.8b
uv run python scripts/ask.py "Le client demande un remboursement" --ask "Est-ce une demande de facturation ?"
uv run python scripts/benchmark.py --model-type decision --model-name tev1:0.8b --prompt-version 1.1.0 --limit 10 --allow-api --max-calls 10
uv run python scripts/benchmark.py --config configs/experiments/tev.toml --allow-api --max-calls 20
```

## Prompt releases

```python
from pathlib import Path
from open_banking_optimization import Prompt

prompt = Prompt.load("merchant-category", "1.1.0")
messages = prompt.render("CAFE MISTRAL", ["dining", "transport"])
print(prompt.sha256)
custom = Prompt(
    name="merchant-fr",
    version="1.0.0",
    system="Choisir une seule cle parmi {labels}.",
    user="Libelle bancaire : {description}",
    decision_question="Quelle est la categorie du commercant ?",
)
custom.publish(Path("configs/prompts"))
```

Use `--prompt-dir configs/prompts --prompt-name merchant-fr --prompt-version 1.0.0`
and optionally `--prompt-sha256` for a pinned release. Publish once per name and
semantic version. Unknown versions fail. Templates are immutable Pydantic values.
The system template requires one {labels} placeholder and the user template one
{description} placeholder. Few-shot messages apply the same user template to
the first N training examples per class. SystemOne uses decision_question plus
the rendered user state and the actual class keys. Report configs include the
release, template snapshot, checksum, label order, example UUIDs and generation settings.
Never embed secrets or private examples in templates.

## Outputs and interpretation

Each run creates a new reports/register/<run>/comparison.json pointing to report.json
and predictions.jsonl for each model, including reused controls in their original run.
Predictions retain UUID, truth, output, error category, timing, available usage,
model ID and optional scores. No descriptions, credentials or full API responses are saved.
Templates are included in local reports.
Use `open_banking_optimization.tracking.register.replay(folder)` to rescore offline.

- Classification uses all rows. Errors count as misses and occupy the last confusion
  column. Rows are true classes, columns are predictions. Macro-F1 includes every
  declared class with zero for undefined F1. Weighted F1 uses reference support.
- Full distributions enable one-vs-rest macro ROC-AUC, trapezoidal PR-AUC and
  average precision separately. Exclude classes missing positives or negatives.
  Recall at FPR 0.001, 0.01, 0.05 and 0.20 takes the highest observed recall within
  each cap, without interpolation. Inspect per-class negative counts and FPR steps.
- Brier sums squared class errors per row. NLL uses natural logs with a 1e-15 floor.
  ECE uses ten equal-width bins on predicted-class confidence. AURC averages selective
  error at successive coverages with random ordering within ties. Coverage at
  `--target 0.95` accepts whole confidence ties and divides by all requested rows.
  These are descriptive eval metrics, not deployable threshold estimates.
- Missing metrics are null. Inspect probability_rows and confidence_rows for denominators.
  Logprob scoring requests 20 top tokens by default. Multi-word labels map to exact A-T codes. Require a single
  emitted code and all options in the returned scores. Record raw code logprobs and
  normalize only over allowed codes. Missing options fail explicitly. Other chat models
  may expose structured message fields class_probabilities or class_logprobs keyed by
  every label. Generated confidence text is never treated as measured probability.
- P50/P95/P99 measure per-row wall time including failures, excluding training.
  Set PREFIX_PRICES to input,output rates per million tokens in a single currency,
  for example `LLM_PRICES=1.5,4`. Cost per 1,000 uses complete evaluation usage only.
  B03 training token counts and estimated embedding cost are separate.
- Run `uv run python scripts/compare.py path1/report.json path2/report.json` for
  sample variance of accuracy and both F1 scores across seed, prompt or model variants.
  It checks ordered UUIDs and truth, holds other settings fixed within baseline,
  and averages repeats of each variant. Empty groups indicate insufficient comparisons.


## Paired evaluation

Run `uv run scripts/compare.py reference/report.json candidate/report.json --samples 2000 --seed 42 --output paired.json`.
Each candidate is compared with the first report. The output path must be new.
Use the same dataset, split, taxonomy, ordered UUIDs and ground truth for all runs.
Macro-F1 is primary. Secondary metrics are weighted F1 and accuracy. Positive deltas
favor the candidate. Missing predictions and errors count as misses. Both correct
or both wrong is a tie for accuracy. The two-sided exact McNemar test concerns
accuracy only and returns 1 without discordant pairs.

Intervals are 95% paired row-bootstrap percentiles with fixed classes, including
absent classes as zero F1. They describe row sampling variability, not variation
between merchants, seeds or prompts. Repeated merchants can make intervals too
narrow. Identical predictions yield zero-width intervals, not proof of equivalence.
Treat multiple comparisons as exploratory. No multiplicity adjustment is applied.
