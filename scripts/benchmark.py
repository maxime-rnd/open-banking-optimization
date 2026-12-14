"""Compare named models and versioned prompts against a shared labeled evaluation cohort."""

import argparse
import json
import tomllib
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

from openai import OpenAI

from open_banking_optimization import Dataset
from open_banking_optimization.benchmark import (
    METHODS,
    MODEL_TYPES,
    STRATEGIES,
    ModelConfig,
)
from open_banking_optimization.evaluation import evaluate
from open_banking_optimization.predictors.classical import TfidfLogistic
from open_banking_optimization.predictors.decision import DecisionPredictor
from open_banking_optimization.predictors.jev import JevPredictor
from open_banking_optimization.predictors.llm import ChatPredictor
from open_banking_optimization.predictors.local import LocalPredictor
from open_banking_optimization.predictors.supervised import Supervised
from open_banking_optimization.tracking.register import (
    digest,
    save,
    write_json,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--config",
        type=Path,
        help="TOML with [[models]] entries and optional [run] options",
    )
    parser.add_argument(
        "--baselines", nargs="+", choices=list(METHODS.values()), help=argparse.SUPPRESS
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate configuration and show request counts without sending data",
    )
    model = parser.add_argument_group("Model options (override TOML entries)")
    model.add_argument("--model-type", choices=MODEL_TYPES)
    model.add_argument("--model-name", help="Deployment ID, e.g. tev1:0.8b")
    model.add_argument("--strategy", choices=STRATEGIES)
    model.add_argument("--base-url", help="API base including /v1")
    model.add_argument(
        "--api-key-env", help="Name of the environment variable containing the key"
    )
    model.add_argument(
        "--prices", nargs=2, metavar=("INPUT", "OUTPUT"), help="Cost per million tokens"
    )
    model.add_argument("--timeout", type=float)
    model.add_argument("--seed", type=int)
    model.add_argument("--batch-size", type=int, help="Training embedding batch size")
    model.add_argument("--temperature", type=float)
    model.add_argument("--top-p", type=float)
    model.add_argument("--max-tokens", type=int)
    model.add_argument("--top-logprobs", type=int)
    model.add_argument("--shots-per-class", type=int)
    model.add_argument("--prompt-name", help="Default merchant-category")
    model.add_argument("--prompt-version", help="Exact semantic version, default 1.0.0")
    model.add_argument(
        "--prompt-dir", type=Path, help="Custom prompt registry directory"
    )
    model.add_argument("--prompt-sha256", help="Require an exact prompt fingerprint")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--target", type=float)
    parser.add_argument("--allow-api", action="store_true")
    parser.add_argument("--max-calls", type=int, default=0)
    parser.add_argument("--repeat", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    overrides = {
        k: v
        for k, v in vars(args).items()
        if k in ModelConfig.model_fields and v is not None
    }
    try:
        doc = (
            tomllib.loads(args.config.read_text(encoding="utf-8"))
            if args.config
            else {}
        )
        run = doc.get("run", {})
        if (
            set(doc) - {"run", "models"}
            or not isinstance(run, dict)
            or set(run) - {"data", "output", "limit", "target"}
        ):
            parser.error(
                "Expected [[models]] and optional [run] with data/output/limit/target"
            )
        args.data = args.data or Path(run.get("data", "data/dataset_1"))
        args.output = args.output or Path(run.get("output", "reports/register"))
        if args.limit is None:
            args.limit = run.get("limit")
        if args.target is None:
            args.target = run.get("target", 0.95)
        if not 0 < args.target <= 1 or (
            args.limit is not None and (type(args.limit) is not int or args.limit < 1)
        ):
            parser.error("Use a positive sample size and a target in (0,1]")
        if args.baselines:
            if args.config or overrides:
                parser.error("Legacy IDs cannot be mixed with named settings")
            entries = [
                {"model_type": kind, "strategy": mode}
                for b in dict.fromkeys(args.baselines)
                for (kind, mode), bid in METHODS.items()
                if bid == b
            ]
        elif args.config:
            entries = doc.get("models")
            if (
                not isinstance(entries, list)
                or not entries
                or not all(isinstance(v, dict) for v in entries)
            ):
                parser.error("Provide at least one [[models]] section")
        elif overrides:
            entries = [{}]
        else:
            entries = [
                {"model_type": "tfidf-logistic"},
                {"model_type": "tfidf-lightgbm"},
            ]
        models = [ModelConfig.model_validate({**item, **overrides}) for item in entries]
    except (ValueError, TypeError, OSError) as exc:
        parser.error(str(exc))
    return parser, args, models


def main():
    parser, args, models = parse_args()
    data = Dataset.from_directory(args.data)
    rows = data.eval[: args.limit]
    if not data.train or not rows or not data.labels:
        parser.error("A labeled train and eval split is required")
    train = {t.uuid: data.labels[t.uuid] for t in data.train}
    truth = {t.uuid: data.labels[t.uuid] for t in rows}
    labels = sorted(set(train.values()))
    if len(labels) < 2 or not set(truth.values()) <= set(labels):
        parser.error("Check training label coverage")
    plans = []
    calls = 0
    for index, spec in enumerate(models, 1):
        try:
            prompt = spec.load_prompt()
            name, connection, prices = spec.resolve(preview=args.dry_run)
        except ValueError as exc:
            parser.error(str(exc))
        if spec.mode == "logprobs" and len(labels) > spec.top_logprobs:
            parser.error("top_logprobs must cover every class")
        if spec.model_type == "decision" and not 2 <= len(labels) <= 26:
            parser.error("SystemOne choice requires 2-26 labels")
        examples = []
        if spec.mode == "few-shot":
            for label in labels:
                group = [t for t in data.train if train[t.uuid] == label][
                    : spec.shots_per_class
                ]
                if len(group) < spec.shots_per_class:
                    parser.error(f"Insufficient training examples for {label}")
                examples.extend(group)
        count = len(rows) if spec.remote else 0
        if spec.model_type == "embedding":
            count += (len(train) + spec.batch_size - 1) // spec.batch_size
        calls += count
        folder = (
            spec.baseline
            if args.baselines
            else f"{index:02d}-{spec.model_type}-{spec.mode}"
        )
        print(
            f"{folder} model={name} prompt={prompt.name + '@' + prompt.version if prompt else 'none'} rows={len(rows)} calls<={count}"
        )
        plans.append((spec, name, connection, prices, prompt, examples, folder))
    if args.dry_run:
        print(f"Maximum requests: {calls}")
        return
    if calls and (not args.allow_api or calls > args.max_calls):
        parser.error(
            f"Upper bound {calls} requests. Set --allow-api and --max-calls explicitly."
        )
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
    for spec, model, connection, prices, prompt, examples, folder in plans:
        baseline = spec.baseline
        client = OpenAI(**connection) if connection else None
        seed = (
            spec.seed
            if spec.seed is not None
            else (42 if spec.model_type == "tfidf-lightgbm" else None)
        )
        config = {
            "baseline": baseline,
            "model_type": spec.model_type,
            "strategy": spec.mode,
            "model": model,
            "seed": seed,
            "prompt": {**prompt.model_dump(), "sha256": prompt.sha256}
            if prompt
            else None,
            "generation": spec.generation(),
            "batch_size": spec.batch_size if spec.model_type == "embedding" else None,
            "timeout": spec.timeout if client else None,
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
        if spec.mode == "zero-shot" and not args.repeat:
            reused = False
            for path in args.output.glob("*/*/report.json"):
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
            if spec.model_type == "tfidf-logistic":
                predictor = TfidfLogistic().fit(data.train, train)
            elif spec.model_type in ("tfidf-lightgbm", "embedding"):
                predictor = Supervised(
                    seed if seed is not None else 42,
                    client,
                    model,
                    batch_size=spec.batch_size,
                ).fit(data.train, train)
            elif spec.model_type == "decision" and client is not None:
                predictor = DecisionPredictor(client, model, prompt)
            else:
                if client is None:
                    raise ValueError("Missing OpenAI client")
                adapter = {
                    "jev": JevPredictor,
                    "local": LocalPredictor,
                    "llm": ChatPredictor,
                }[spec.model_type]
                predictor = adapter(
                    client,
                    model,
                    seed=spec.seed,
                    prompt=prompt,
                    **spec.generation(),
                    logprobs=spec.mode == "logprobs",
                    examples=[(t.description, train[t.uuid]) for t in examples],
                )
            report = evaluate(
                predictor,
                rows,
                truth,
                question="",
                labels=labels,
                target=args.target,
                prices=prices,
            )
            result = save(
                root / folder,
                config,
                report,
                getattr(predictor, "training_tokens", None),
            )
            records.append((root / folder / "report.json", result))
            print(
                f"{folder} n={len(rows)} accuracy={report.accuracy:.4f} macro_f1={report.macro_f1:.4f} errors={report.metrics['errors']}"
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
                    "model": r["config"]["model"],
                    "model_type": r["config"]["model_type"],
                    "strategy": r["config"]["strategy"],
                    "prompt": r["config"]["prompt"],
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
