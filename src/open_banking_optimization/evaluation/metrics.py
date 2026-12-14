from collections.abc import Mapping, Sequence
from time import perf_counter
from uuid import UUID

from pydantic import BaseModel

from ..predictors import Predictor
from ..schemas import PredictionResult, Transaction


class Report(BaseModel):
    accuracy: float
    macro_f1: float
    predictions: list[PredictionResult]


def evaluate(
    model: Predictor,
    rows: Sequence[Transaction],
    truth: Mapping[UUID, str],
    *,
    question: str,
    labels: Sequence[str],
) -> Report:
    """Score over the entire declared taxonomy, including absent classes."""
    expected = [truth[row.uuid] for row in rows]
    if not rows or len(set(labels)) != len(labels) or not set(expected) <= set(labels):
        raise ValueError("Check evaluation rows and label vocabulary")
    predictions = []
    for row in rows:
        start = perf_counter()
        result = model.predict(row, question=question, labels=labels)
        if result.latency_ms is None:
            result = result.model_copy(
                update={"latency_ms": (perf_counter() - start) * 1000}
            )
        if result.uuid != row.uuid or result.label not in labels:
            raise ValueError("Invalid prediction UUID or label")
        predictions.append(result)
    actual = [p.label for p in predictions]
    correct = [a for a, b in zip(actual, expected, strict=True) if a == b]
    scores = []
    for label in labels:
        denominator = actual.count(label) + expected.count(label)
        scores.append(2 * correct.count(label) / denominator if denominator else 0.0)
    return Report(
        accuracy=len(correct) / len(rows),
        macro_f1=sum(scores) / len(scores),
        predictions=predictions,
    )
