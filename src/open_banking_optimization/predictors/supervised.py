from collections.abc import Sequence

import numpy as np
from openai import APIError, OpenAI
from sklearn.linear_model import LogisticRegression

from ..schemas import PredictionResult, Transaction
from .base import Predictor


class Supervised(Predictor):
    def __init__(
        self,
        seed: int,
        client: OpenAI | None = None,
        model: str = "",
        *,
        batch_size: int = 32,
    ):
        self.batch_size = batch_size
        self.seed, self.client, self.model = seed, client, model
        self.training_tokens: int | None = 0 if client else None

    def embed(self, texts):
        if self.client is None:
            raise ValueError("An embedding client is required")
        response = self.client.embeddings.create(
            model=self.model, input=texts, encoding_format="float"
        )
        ordered = sorted(response.data, key=lambda r: r.index)
        if [r.index for r in ordered] != list(range(len(texts))):
            raise ValueError("Embedding response indices do not match request")
        vectors = np.array([r.embedding for r in ordered])
        if vectors.ndim != 2 or not vectors.shape[1] or not np.isfinite(vectors).all():
            raise ValueError("Invalid embedding")
        return vectors, response.usage.prompt_tokens if response.usage else None

    def fit(self, train, truth):
        texts = [t.description for t in train]
        y = [truth[t.uuid] for t in train]
        self.labels = sorted(set(y))
        if self.client is None:
            from lightgbm import LGBMClassifier
            from sklearn.feature_extraction.text import TfidfVectorizer

            self.vectorizer = TfidfVectorizer(token_pattern=r"(?u)\b[^\W\d_]+\b")
            x = self.vectorizer.fit_transform(texts)
            self.estimator = LGBMClassifier(
                random_state=self.seed, n_jobs=1, verbosity=-1
            )
        else:
            batches = []
            for start in range(0, len(texts), self.batch_size):
                vectors, tokens = self.embed(texts[start : start + self.batch_size])
                batches.append(vectors)
                self.training_tokens = (
                    self.training_tokens + tokens
                    if tokens is not None and self.training_tokens is not None
                    else None
                )
            x = np.vstack(batches)
            self.estimator = LogisticRegression(max_iter=1000, random_state=self.seed)
        self.estimator.fit(x, y)
        return self

    def predict(
        self, transaction: Transaction, *, question: str, labels: Sequence[str]
    ) -> PredictionResult:
        if sorted(labels) != self.labels:
            raise ValueError("Unexpected classes")
        tokens = None
        if self.client is None:
            x = self.vectorizer.transform([transaction.description])
        else:
            try:
                x, tokens = self.embed([transaction.description])
            except (APIError, ValueError) as exc:
                return PredictionResult(uuid=transaction.uuid, error=type(exc).__name__)
        scores = np.asarray(self.estimator.predict_proba(x))[0]
        return PredictionResult(
            uuid=transaction.uuid,
            label=self.labels[int(scores.argmax())],
            probabilities=dict(zip(self.labels, scores.tolist(), strict=True)),
            confidence=float(scores.max()),
            input_tokens=tokens,
            output_tokens=0 if self.client else None,
            probability_source="predict_proba",
        )
