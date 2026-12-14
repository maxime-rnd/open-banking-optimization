from collections import Counter
from collections.abc import Mapping, Sequence
from decimal import Decimal
from time import perf_counter
from typing import Any
from uuid import UUID

import numpy as np
from pydantic import BaseModel
from sklearn.metrics import (
    auc,
    average_precision_score,
    precision_recall_curve,
    roc_curve,
)

from ..predictors import Predictor
from ..schemas import PredictionResult, Transaction

FPRS = (0.001, 0.01, 0.05, 0.20)


class Report(BaseModel):
    accuracy: float
    macro_f1: float
    weighted_f1: float
    metrics: dict[str, Any]
    predictions: list[PredictionResult]


def ranking(y, scores):
    pos = int(y.sum())
    neg = len(y) - pos
    out = {"positives": pos, "negatives": neg, "fpr_step": 1 / neg if neg else None}
    if not pos or not neg:
        return out
    fpr, tpr, _ = roc_curve(y, scores, drop_intermediate=False)
    precision, recall, _ = precision_recall_curve(y, scores)
    out.update(
        roc_auc=float(auc(fpr, tpr)),
        pr_auc=float(auc(recall, precision)),
        average_precision=float(average_precision_score(y, scores)),
    )
    for cap in FPRS:
        out[f"recall_at_fpr_{cap:g}"] = float(max(tpr[fpr <= cap]))
    return out


def selective(confidence, correct, total, target):
    # Average risk over random orderings inside each confidence tie.
    order = np.argsort(-confidence)
    conf = confidence[order]
    hits = correct[order]
    ends = np.flatnonzero(np.r_[conf[:-1] != conf[1:], True]) + 1
    prev = successes = covered = 0
    risks = []
    for end in ends:
        count = end - prev
        new = int(hits[prev:end].sum())
        k = np.arange(1, count + 1)
        risks.extend(1 - (successes + k * new / count) / (prev + k))
        successes += new
        if successes / end >= target:
            covered = int(end)
        prev = end
    bins = np.minimum((conf * 10).astype(int), 9)
    ece = sum(
        abs(float((conf[bins == b] - hits[bins == b]).sum())) for b in range(10)
    ) / len(conf)
    return {
        "ece": ece,
        "aurc": float(np.mean(risks)),
        "coverage_at_target_accuracy": covered / total,
    }


def summarize(
    predictions: Sequence[PredictionResult], labels: Sequence[str], target: float = 0.95
) -> Report:
    n, k = len(predictions), len(labels)
    if not n or k < 2 or len(set(labels)) != k or not 0 < target <= 1:
        raise ValueError("Invalid sample, taxonomy or accuracy target")
    matrix = np.zeros((k, k + 1), dtype=int)
    scored, targets, conf, hits = [], [], [], []
    for p in predictions:
        if p.expected is None or p.expected not in labels:
            raise ValueError("Missing or unknown reference")
        i = labels.index(p.expected)
        j = (
            labels.index(p.label)
            if p.label in labels and p.label is not None and not p.error
            else k
        )
        matrix[i, j] += 1
        if j == k:
            continue
        c = p.confidence
        if p.probabilities is not None:
            if set(p.probabilities) != set(labels):
                raise ValueError("Probability keys differ from taxonomy")
            v = np.array([p.probabilities[x] for x in labels])
            if (
                not np.isfinite(v).all()
                or v.min() < 0
                or v.max() > 1
                or not np.isclose(v.sum(), 1)
            ):
                raise ValueError("Invalid class distribution")
            scored.append(v)
            targets.append(i)
            c = v[j]
        if c is not None:
            conf.append(c)
            hits.append(int(i == j))
    tp = matrix.diagonal()
    support = matrix.sum(axis=1)
    count = matrix[:, :k].sum(axis=0)
    f1 = 2 * tp / np.maximum(support + count, 1)
    invalid = int(matrix[:, -1].sum())
    metrics: dict[str, Any] = {
        "n": n,
        "labels": list(labels),
        "confusion_with_invalid_column": matrix.tolist(),
        "valid_rate": (n - invalid) / n,
        "error_rate": invalid / n,
        "errors": invalid,
        "error_counts": dict(
            Counter(
                p.error or "invalid_label"
                for p in predictions
                if p.error or p.label not in labels
            )
        ),
        "probability_rows": len(scored),
        "logprob_rows": sum(p.logprobs is not None for p in predictions),
        "token_logprob_rows": sum(p.token_logprob is not None for p in predictions),
        "confidence_rows": len(conf),
        "target_accuracy": target,
        "roc_auc": None,
        "pr_auc": None,
        "average_precision": None,
        "ece": None,
        "brier": None,
        "nll": None,
        "aurc": None,
        "coverage_at_target_accuracy": None,
        "per_class": {
            x: {
                "support": int(support[i]),
                "precision": float(tp[i] / max(count[i], 1)),
                "recall": float(tp[i] / max(support[i], 1)),
                "f1": float(f1[i]),
            }
            for i, x in enumerate(labels)
        },
    }
    keys = [
        "roc_auc",
        "pr_auc",
        "average_precision",
        *(f"recall_at_fpr_{f:g}" for f in FPRS),
    ]
    metrics.update(dict.fromkeys(keys))
    if scored:
        probs = np.stack(scored)
        y = np.eye(k)[targets]
        metrics["brier"] = float(np.square(probs - y).sum(axis=1).mean())
        metrics["nll"] = float(-np.log(np.clip(probs[y == 1], 1e-15, 1)).mean())
        ranks = [ranking(y[:, i], probs[:, i]) for i in range(k)]
        for label, rank in zip(labels, ranks, strict=True):
            metrics["per_class"][label].update(rank)
        for key in keys:
            values = [r[key] for r in ranks if key in r]
            metrics[key] = float(np.mean(values)) if values else None
    if conf:
        metrics.update(selective(np.array(conf), np.array(hits), n, target))
    lat = [p.latency_ms for p in predictions if p.latency_ms is not None]
    for q in (50, 95, 99):
        metrics[f"p{q}_ms"] = float(np.percentile(lat, q)) if lat else None
    for field in ("input_tokens", "output_tokens", "cost"):
        values = [
            getattr(p, field) for p in predictions if getattr(p, field) is not None
        ]
        metrics[field + "_rows"] = len(values)
        metrics[field] = (
            (float(sum(values)) if field == "cost" else sum(values))
            if len(values) == n
            else None
        )
    metrics["total_tokens"] = (
        metrics["input_tokens"] + metrics["output_tokens"]
        if metrics["input_tokens"] is not None and metrics["output_tokens"] is not None
        else None
    )
    metrics["cost_per_1000"] = (
        metrics["cost"] * 1000 / n if metrics["cost"] is not None else None
    )
    return Report(
        accuracy=float(tp.sum() / n),
        macro_f1=float(f1.mean()),
        weighted_f1=float(f1 @ support / n),
        metrics=metrics,
        predictions=list(predictions),
    )


def evaluate(
    model: Predictor,
    rows: Sequence[Transaction],
    truth: Mapping[UUID, str],
    *,
    question: str,
    labels: Sequence[str],
    target: float = 0.95,
    prices: tuple[Decimal, Decimal] | None = None,
) -> Report:
    if (
        not rows
        or len(set(labels)) != len(labels)
        or any(truth[r.uuid] not in labels for r in rows)
    ):
        raise ValueError("Check evaluation rows and label vocabulary")
    predictions = []
    for row in rows:
        start = perf_counter()
        result = model.predict(row, question=question, labels=labels)
        if result.uuid != row.uuid:
            raise ValueError("Prediction UUID mismatch")
        if result.label not in labels and not result.error:
            result = result.model_copy(update={"error": "invalid_label", "label": None})
        cost = result.cost
        if (
            prices
            and result.input_tokens is not None
            and result.output_tokens is not None
        ):
            cost = (
                prices[0] * result.input_tokens + prices[1] * result.output_tokens
            ) / 1_000_000
        predictions.append(
            result.model_copy(
                update={
                    "expected": truth[row.uuid],
                    "cost": cost,
                    "latency_ms": result.latency_ms
                    if result.latency_ms is not None
                    else (perf_counter() - start) * 1000,
                }
            )
        )
    return summarize(predictions, labels, target)
