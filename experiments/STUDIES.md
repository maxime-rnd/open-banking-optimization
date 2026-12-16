# Optimization studies

Run from the repository root. Edit [configs/config.py](../configs/config.py)
or pass a Python file with --config to override individual keys. The CLI has
the highest priority. Only literal section dictionaries are read. Imports,
function calls and other executable statements are rejected. For example,
a local override file can contain just these two assignments.

```python
RUN = {"limit": 4, "max_calls": 32}
MODELS = {"llm": "qwen3:4b"}
```

Each run records its effective settings in config.json. Example commands

```bash
uv run python scripts/study.py prompts --config configs/config.py --limit 8
uv run python scripts/study.py prompts --method candidates --candidates 20 --dev-per-class 1 --limit 4 --max-calls 225
uv run python scripts/study.py prompts --method opro --candidates 2 --limit 4 --max-calls 140
uv run python scripts/study.py labels --targets decision --modes bare short long positive negative contrast ensemble dynamic
uv run python scripts/study.py prompts --method gepa --component labels --candidates 2 --limit 4 --max-calls 150
uv run python scripts/study.py retrieval --methods static tfidf bm25 semantic hybrid mmr --k 0 1 3 5 10 20 --orders similarity reverse random --limit 2 --max-calls 340
uv run python scripts/study.py features --features interactions --max-calls 0 --limit 40
uv run python scripts/study.py features --features octree --candidates 3 --max-calls 3 --limit 40
uv run python scripts/study.py features --features caafe --candidates 3 --max-calls 3 --limit 40
```

## Transport and budgets

The OpenAI SDK defaults to http://127.0.0.1:11434/v1. Configure each service
with LLM_BASE_URL, OPTIMIZER_BASE_URL, DECISION_BASE_URL or EMBEDDING_BASE_URL
and the matching *_API_KEY in the environment. Non-default endpoints require
explicit --allow-remote on the CLI. Never put secrets into configuration files. The decision
service must support SystemOne choice questions. Tev is a local proxy for Jev.
The optimizer needs structured JSON support. Qwen3 chat uses schema-constrained
output. Check your gateway before using private data.

The global max_calls cap covers optimization, embeddings and evaluation.
Set per-million rates in PRICES. Unknown token counts or prices leave costs
null. A cap violation stops execution and preserves completed arms. Inspect
reports/studies/<run>/config.json, usage.json, summary.json, individual
report.json, predictions.jsonl and trace.json. Local outputs can contain raw
descriptions. Do not publish them. Config paths are relative to the working
directory. Seeds control local sampling, not provider determinism.

## WP1 and WP2

Prompt releases live in src/open_banking_optimization/prompts/templates under
name/version. Create a new version with Prompt.publish. Use system.txt with
{labels}, user.txt with {description}, decision_question.txt and optionally
state.txt with {description}. Missing state falls back to user. Existing JSON
releases outside the package remain readable. The baseline benchmark and
the study CLI both accept --prompt-version.

Manual controls use 1.0.0 and the configured detailed release. For search,
the same optimizer edits a shared question with no demonstrations. The chat
wrapper enforces the output format. Select by macro-F1 on a fixed balanced
slice of train. Keep the parent if it ties for first. Evaluate frozen winners
on the same first N eval rows, including both directions of transfer.
transfer.json stores the rankings, target deltas and search usage separately.
The saved release and its selected definitions in the ranking form a pair.

These are lightweight adaptations, not reference implementations or DSPy runs:

| Method | Search policy |
|---|---|
| candidates | Generate 20 to 50 distinct edits in batches |
| opro | Condition on ranked history |
| protegi | Critique errors and alternate between two leading parents |
| gepa | Reflect on errors, sample the class-F1 Pareto frontier and recombine |
| miprov2 | Use a Gaussian process over instruction character features with an upper confidence bound, demonstrations frozen |
| textgrad | Apply textual feedback from a single classification loss stage |

Use --component labels for fixed wording or joint for simultaneous edits.
The labels study uses a fixed four-ID catalog, positive and negative examples,
contrastive definitions, three-way voting or input-dependent rewriting.
The default confusion pair is groceries and dining. comparison.json separates
equal request counts from equal known monetary cost against the better manual
control. Do not infer price parity from call counts. Search costs are separate.

## WP3

The chat-only sweep always includes zero-shot. Select static (seeded global
order filtered for duplicates), random, stratified, tfidf, bm25, semantic,
hybrid, mmr, hard or confusion. MMR diversity defaults to 0 through 1 in steps
of 0.25. Hard selection uses out-of-fold probability loss and lexical similarity.
Confusion pairs use a nearest neighbor and its strongest out-of-fold rival.
The training index removes normalized duplicates, including variations in
numbers. Self matches and normalized query matches are excluded. The synthetic
pool can be smaller than requested k. Inspect effective_k, ordered UUIDs,
selection_ms and the half-open usage offsets in each trace. Embeddings are
cached within a run. Context is conservatively estimated from UTF-8 bytes
of rendered messages plus a reserve of 64. Verify actual provider token counts.

## Feature engineering

Use a stratified 75/25 split inside train for greedy selection, then refit a
scaled logistic regression on all train and evaluate alongside the raw baseline.
CAAFE-style generation uses validation feedback. [OCTree](https://arxiv.org/abs/2406.08527)
also shows the optimizer a shallow decision tree fitted to the current features.
Both use restricted operations (log, product, stabilized ratio, contains).
Generated Python is never executed. The interactions control enumerates logs,
products and training vocabulary indicators without a model call.
features.json records accepted transforms and validation scores.
The small synthetic vocabulary makes word indicators unusually effective.
Validate on unseen merchants and dates before drawing conclusions.
