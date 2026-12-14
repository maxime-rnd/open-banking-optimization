# Open Banking Optimization

Use [maxime-rnd/open-banking-optimization](https://github.com/maxime-rnd/open-banking-optimization)
as the canonical public GitHub repository. Its default branch is `main`.

Use `open-banking-optimization` for the distribution and `open_banking_optimization`
for Python imports. Keep code, comments and project documentation in English.

## Resume work

1. Read the current request, TODO.md and PROGRESS.md. Inspect relevant files and local changes.
2. Check existing reports before running experiments. Reuse verified results when
   code, data, configuration and model versions are unchanged. If uncertain, record
   the gap and check only the affected step.
3. Run focused tests for changed behavior. For package or shared contract changes,
   run `uv run python -m pytest` from the root. Avoid reinstalling a working environment.
   Use `uv add` for dependencies and `uv add --dev` for development tools. Track uv.lock.
4. Update PROGRESS.md after meaningful changes. Record the date, changes, checks,
   limitations, artifact paths and next unfinished step. Never mark unverified work done.
   Sync TODO.md checkboxes, counts and date with the evidence. Keep experiment IDs stable.

## Experiments

- Always use the OpenAI Python client for chat, embeddings and remote model calls,
  including local Ollama and company gateways. Configure model IDs and endpoints externally.
- Use named model types, deployment names and explicit prompt versions for benchmarks.
  Publish new prompt versions instead of modifying existing releases.

- Keep five transaction inputs and a sixth CSV target, `label`. Separate labels by UUID before prediction.
- Fit on train, tune on eval and reserve both test splits for final evaluation.
- Do not regenerate CSVs or repeat paid API calls as part of routine startup.
- For new experiments, record the model, dataset fingerprint, split, configuration,
  seed and code revision when available. Preserve prior reports under distinct run IDs.
- Keep secrets, private transactions and raw provider payloads out of tracked files.
