import re
from collections.abc import Mapping, Sequence
from uuid import UUID

import numpy as np

from ..schemas import PredictionResult, Transaction
from .base import Predictor


class TfidfLogistic(Predictor):
    """Small dense multiclass baseline for short synthetic descriptions."""

    @staticmethod
    def _tokens(row: Transaction) -> list[str]:
        return re.findall(r"[^\W\d_]+", row.description.casefold())

    def _counts(self, rows: Sequence[Transaction]) -> np.ndarray:
        counts = np.zeros((len(rows), len(self.vocabulary)))
        for i, row in enumerate(rows):
            for token in self._tokens(row):
                if token in self.vocabulary:
                    counts[i, self.vocabulary[token]] += 1
        return counts

    def _features(self, counts: np.ndarray) -> np.ndarray:
        x = counts * self.idf
        norm = np.linalg.norm(x, axis=1, keepdims=True)
        return np.column_stack((x / np.maximum(norm, 1e-12), np.ones(len(x))))

    def fit(
        self, train: Sequence[Transaction], truth: Mapping[UUID, str]
    ) -> "TfidfLogistic":
        targets = [truth[row.uuid] for row in train]
        self.labels = sorted(set(targets))
        if len(self.labels) < 2:
            raise ValueError("Training requires at least two classes")
        words = sorted({word for row in train for word in self._tokens(row)})
        self.vocabulary = {word: i for i, word in enumerate(words)}
        counts = self._counts(train)
        self.idf = 1 + np.log((1 + len(train)) / (1 + (counts > 0).sum(axis=0)))
        x = self._features(counts)
        y = np.eye(len(self.labels))[[self.labels.index(t) for t in targets]]
        self.weights = np.zeros((x.shape[1], len(self.labels)))
        for _ in range(200):
            self.weights -= x.T @ (self._softmax(x) - y) / len(train)
        return self

    def _softmax(self, x: np.ndarray) -> np.ndarray:
        logits = x @ self.weights
        scores = np.exp(logits - logits.max(axis=1, keepdims=True))
        return scores / scores.sum(axis=1, keepdims=True)

    def predict(
        self, transaction: Transaction, *, question: str, labels: Sequence[str]
    ) -> PredictionResult:
        if not hasattr(self, "weights"):
            raise ValueError("Call fit before predict")
        if sorted(labels) != self.labels:
            raise ValueError("Labels must match the fitted classes")
        scores = self._softmax(self._features(self._counts([transaction])))[0]
        return PredictionResult(
            uuid=transaction.uuid,
            label=self.labels[int(scores.argmax())],
            confidence=float(scores.max()),
            probability_source="softmax",
            probabilities=dict(zip(self.labels, scores.tolist(), strict=True)),
        )
