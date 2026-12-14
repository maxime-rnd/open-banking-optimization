"""Immutable benchmark records and paired robustness comparisons."""

import json
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import mean, variance

from ..evaluation import Report
from ..evaluation.metrics import summarize
from ..schemas import PredictionResult


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def write_json(path: Path, data):
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, indent=2, allow_nan=False, default=str)


def save(
    folder: Path, config: dict, report: Report, training_tokens: int | None = None
):
    folder.mkdir(parents=True, exist_ok=False)
    with (folder / "predictions.jsonl").open("x", encoding="utf-8") as stream:
        for p in report.predictions:
            stream.write(p.model_dump_json() + "\n")
    summary = {
        "config": config,
        "training_input_tokens": training_tokens,
        "training_embedding_cost": training_tokens
        * float(config["prices"][0])
        / 1_000_000
        if training_tokens is not None and config.get("prices")
        else None,
        **report.model_dump(exclude={"predictions"}),
    }
    write_json(folder / "report.json", summary)
    return summary


def replay(folder: Path):
    config = json.loads((folder / "report.json").read_text(encoding="utf-8"))["config"]
    rows = [
        PredictionResult.model_validate_json(line)
        for line in (folder / "predictions.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    if digest([(r.uuid, r.expected) for r in rows]) != config["cohort"]:
        raise ValueError("Prediction rows do not match the recorded evaluation cohort")
    return summarize(rows, config["labels"], config["target"])


def compare(records):
    """Report sample variance across one changed factor with all others held fixed."""
    if len({r["config"]["cohort"] for r in records}) != 1:
        raise ValueError("Cannot compare different evaluation cohorts")
    output = {}
    for axis in ("seed", "prompt", "model"):
        grouped = defaultdict(list)
        for record in records:
            cfg = record["config"].copy()
            if axis == "model":
                cfg.pop("endpoint", None)
                cfg.pop("prices", None)
            if axis == "seed" and cfg["seed"] is None:
                continue
            if axis == "prompt" and cfg["prompt"] is None:
                continue
            value = cfg.pop(axis)
            if axis == "prompt" and isinstance(value, dict):
                value = f"{value['name']}@{value['version']}#{value['sha256']}"
            grouped[digest(cfg)].append((value, record))
        output[axis] = []
        for key, group in grouped.items():
            variants = {v for v, _ in group}
            if len(variants) < 2:
                continue
            scores = {}
            for metric in ("accuracy", "macro_f1", "weighted_f1"):
                values = [
                    mean(r[metric] for v, r in group if v == variant)
                    for variant in variants
                ]
                scores[metric] = variance(values)
            output[axis].append(
                {
                    "fixed_config": key,
                    "baseline": group[0][1]["config"]["baseline"],
                    "values": sorted(variants),
                    "sample_variance": scores,
                }
            )
    return output
