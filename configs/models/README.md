# Baseline register

Run `uv run python scripts/benchmark.py` from the project root for B01 and B02.
All runs fit or select examples from train and use the same ordered eval rows.
`--limit N` takes the first N evaluation rows only. Test rows never enter fitting or scoring.

| ID | Method | Model variable |
|---|---|---|
| B01 | TF-IDF and NumPy softmax regression | Offline |
| B02 | TF-IDF and LightGBM | Offline |
| B03 | Frozen embeddings in batches of 32 for training, logistic regression | EMBEDDING_MODEL |
| B04 / B05 | Zero-shot / first train example per class | LLM_MODEL |
| B06 | Single-token codebook, class logprobs | LLM_MODEL |
| B07 / B08 | Jev through a chat-compatible gateway, zero-shot / same fixed examples | JEV_MODEL |
| B09 | Local chat model on loopback | LOCAL_MODEL |

## Connecting an endpoint

Set OPENAI_BASE_URL including the API version path and OPENAI_API_KEY in the process environment.
Supply model IDs above. To isolate providers, set both PREFIX_BASE_URL and PREFIX_API_KEY
for the relevant prefix (LLM, EMBEDDING, JEV or LOCAL). A custom URL requires its own key.
Use approved endpoints for all transmitted descriptions and examples. No secrets go in configs.
Only use B07/B08 when the gateway maps chat completions to Jev with these semantics.
B08 additionally requires demonstration support. B09 does not verify quantization.

PowerShell example for an already running Ollama server with installed models.
Replace example model IDs with available names.

```powershell
$env:LOCAL_BASE_URL = "http://127.0.0.1:11434/v1"
$env:LOCAL_API_KEY = "ollama"
$env:LOCAL_MODEL = "qwen2.5:0.5b"
$env:EMBEDDING_BASE_URL = $env:LOCAL_BASE_URL
$env:EMBEDDING_API_KEY = "ollama"
$env:EMBEDDING_MODEL = "all-minilm"
uv run python scripts/benchmark.py --baselines B01 B02 B03 B09 --limit 10 --allow-api --max-calls 52
```

With a configured company gateway, try
`uv run python scripts/benchmark.py --baselines B04 B05 --limit 5 --allow-api --max-calls 10`.
Requests use the OpenAI client with zero automatic retries. The cap counts logical requests,
including embedding training batches. No monetary ceiling is enforced. The cap is checked
before cache lookup. B04/B07 reuse completed, error-free controls matching configuration,
code and dataset hashes. Use versioned model IDs and `--repeat` for fresh measurements.
Use `--seed` only with endpoints that support it. Chat temperature is zero.

## Outputs and interpretation

Each run creates a new reports/register/<run>/comparison.json pointing to report.json
and predictions.jsonl for each model, including reused controls in their original run.
Predictions retain UUID, truth, output, error category, timing, available usage,
model ID and optional scores. No descriptions, credentials or full API responses are saved.
A prompt hash identifies variants. Keep the actual prompt in a controlled config.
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
  B06 requests 20 top tokens. Multi-word labels map to exact A-T codes. Require a single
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
