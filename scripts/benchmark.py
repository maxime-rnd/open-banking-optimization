"""Run B01-B09 against a shared labeled evaluation cohort."""

import argparse
import json
import os
from decimal import Decimal
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

from openai import OpenAI

from open_banking_optimization import Dataset
from open_banking_optimization.evaluation import evaluate
from open_banking_optimization.predictors.classical import TfidfLogistic
from open_banking_optimization.predictors.jev import JevPredictor
from open_banking_optimization.predictors.llm import ChatPredictor
from open_banking_optimization.predictors.local import LocalPredictor
from open_banking_optimization.predictors.supervised import Supervised
from open_banking_optimization.tracking.register import (
    digest,
    save,
    write_json,
)

MODELS = {
    "B01": "tfidf-logistic",
    "B02": "tfidf-lightgbm",
    "B03": "EMBEDDING",
    "B04": "LLM",
    "B05": "LLM",
    "B06": "LLM",
    "B07": "JEV",
    "B08": "JEV",
    "B09": "LOCAL",
}


def settings(baseline):
    prefix = MODELS[baseline]
    if baseline in ("B01", "B02"):
        return prefix, None, None
    model = os.environ[f"{prefix}_MODEL"]
    base = os.getenv(f"{prefix}_BASE_URL") or os.environ["OPENAI_BASE_URL"]
    key = (
        os.environ[f"{prefix}_API_KEY"]
        if os.getenv(f"{prefix}_BASE_URL")
        else os.environ["OPENAI_API_KEY"]
    )
    price = os.getenv(f"{prefix}_PRICES")
    prices = None
    if price:
        a, b = map(Decimal, price.split(","))
        if any(not x.is_finite() or x < 0 for x in (a, b)):
            raise ValueError("Expected finite nonnegative prices")
        prices = (a, b)
    return model, OpenAI(api_key=key, base_url=base, max_retries=0, timeout=60), prices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baselines", nargs="+", choices=list(MODELS), default=["B01", "B02"]
    )
    parser.add_argument("--data", type=Path, default=Path("data/dataset_1"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--target", type=float, default=0.95)
    parser.add_argument("--prompt", default="What is the merchant category?")
    parser.add_argument("--allow-api", action="store_true")
    parser.add_argument("--max-calls", type=int, default=0)
    parser.add_argument("--repeat", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("reports/register"))
    args = parser.parse_args()
    if not 0 < args.target <= 1 or (args.limit is not None and args.limit < 1):
        parser.error("Use a positive sample size and a target in (0,1]")
    data = Dataset.from_directory(args.data)
    rows = data.eval[: args.limit]
    if not data.train or not rows or not data.labels:
        parser.error("A labeled train and eval split is required")
    train = {t.uuid: data.labels[t.uuid] for t in data.train}
    truth = {t.uuid: data.labels[t.uuid] for t in rows}
    labels = sorted(set(train.values()))
    if len(labels) < 2 or not set(truth.values()) <= set(labels):
        parser.error("Check training label coverage")
    baselines = list(dict.fromkeys(args.baselines))
    calls = sum(len(rows) for b in baselines if b not in ("B01", "B02"))
    if "B03" in baselines:
        calls += (len(train) + 31) // 32
    if calls and (not args.allow_api or calls > args.max_calls):
        parser.error(
            f"Upper bound {calls} requests. Set --allow-api and --max-calls explicitly."
        )
    if "B06" in baselines and len(labels) > 20:
        parser.error("B06 requires at most 20 labels")
    train_examples = [next(t for t in data.train if train[t.uuid] == x) for x in labels]
    cohort = digest(list(truth.items()))
    fingerprint = digest(
        [(t.model_dump(mode="json"), data.labels[t.uuid]) for t in (*data.train, *rows)]
    )
    root = args.output / uuid4().hex
    source = Path(__file__).resolve().parents[1] / "src" / "open_banking_optimization"
    code = digest(
        [
            p.read_text(encoding="utf-8")
            for p in [Path(__file__), *sorted(source.rglob("*.py"))]
        ]
    )
    versions = {k: version(k) for k in ("openai", "scikit-learn", "numpy", "lightgbm")}
    records = []
    for baseline in baselines:
        model, client, prices = settings(baseline)
        seed = args.seed if client else (args.seed if args.seed is not None else 42)
        examples = train_examples if baseline in ("B05", "B08") else []
        config = {
            "baseline": baseline,
            "model": model,
            "seed": seed if baseline not in ("B01", "B03") else None,
            "prompt": digest(args.prompt) if client and baseline != "B03" else None,
            "endpoint": digest(str(client.base_url)) if client else None,
            "labels": labels,
            "examples": [str(t.uuid) for t in examples],
            "target": args.target,
            "dataset": fingerprint,
            "cohort": cohort,
            "split": "eval",
            "code": code,
            "versions": versions,
            "prices": [str(x) for x in prices] if prices else None,
        }
        if baseline in ("B04", "B07") and not args.repeat:
            reused = False
            for path in args.output.glob(f"*/{baseline}/report.json"):
                cached = json.loads(path.read_text(encoding="utf-8"))
                if (
                    cached["config"] == config
                    and not cached["metrics"]["errors"]
                    and (path.parent / "predictions.jsonl").exists()
                ):
                    print(f"Reused {path}")
                    records.append((path, cached))
                    reused = True
                    break
            if reused:
                if client:
                    client.close()
                continue
        try:
            if baseline == "B01":
                predictor = TfidfLogistic().fit(data.train, train)
            elif baseline in ("B02", "B03"):
                predictor = Supervised(
                    seed if seed is not None else 42, client, model
                ).fit(data.train, train)
            else:
                if client is None:
                    raise ValueError("Missing OpenAI client")
                adapter = (
                    JevPredictor
                    if baseline in ("B07", "B08")
                    else LocalPredictor
                    if baseline == "B09"
                    else ChatPredictor
                )
                predictor = adapter(
                    client,
                    model,
                    seed=args.seed,
                    logprobs=baseline == "B06",
                    examples=[(t.description, train[t.uuid]) for t in examples],
                )
            report = evaluate(
                predictor,
                rows,
                truth,
                question=args.prompt,
                labels=labels,
                target=args.target,
                prices=prices,
            )
            result = save(
                root / baseline,
                config,
                report,
                getattr(predictor, "training_tokens", None),
            )
            records.append((root / baseline / "report.json", result))
            print(
                f"{baseline} n={len(rows)} accuracy={report.accuracy:.4f} macro_f1={report.macro_f1:.4f} errors={report.metrics['errors']}"
            )
        finally:
            if client:
                client.close()
    root.mkdir(exist_ok=True, parents=True)
    write_json(
        root / "comparison.json",
        {
            "cohort": cohort,
            "reports": [str(p.relative_to(args.output)) for p, _ in records],
            "scores": [
                {
                    "baseline": r["config"]["baseline"],
                    **{k: r[k] for k in ("accuracy", "macro_f1", "weighted_f1")},
                    "metrics": r["metrics"],
                }
                for _, r in records
            ],
        },
    )
    print(root)


if __name__ == "__main__":
    main()
