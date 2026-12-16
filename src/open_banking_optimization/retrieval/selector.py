"""Train-only demonstration selection."""

import re
from collections import Counter, defaultdict
from random import Random

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline


def normalize(text):
    return (
        " ".join(re.findall(r"[^\W\d_]+", text.casefold())) or text.strip().casefold()
    )


class ExampleIndex:
    def __init__(self, train, truth, seed=42, embed=None):
        train = list({normalize(t.description): t for t in reversed(train)}.values())[
            ::-1
        ]
        self.rows = list(train)
        self.seed = seed
        self.y = np.array([truth[t.uuid] for t in train])
        self.texts = [normalize(t.description) for t in train]
        self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
        self.x = self.vectorizer.fit_transform(self.texts)
        self.tf = [Counter(t.split()) for t in self.texts]
        self.df = Counter(w for row in self.tf for w in row)
        self.length = np.mean([sum(row.values()) for row in self.tf])
        self.embed = embed
        self.vectors = None
        self.oof = None

    def bm25(self, text):
        n = len(self.rows)
        return np.array(
            [
                sum(
                    np.log(1 + (n - self.df[w] + 0.5) / (self.df[w] + 0.5))
                    * row[w]
                    * 2.5
                    / (row[w] + 1.5 * (0.25 + 0.75 * sum(row.values()) / self.length))
                    for w in set(text.split())
                )
                for row in self.tf
            ]
        )

    def errors(self):
        if self.oof is None:
            folds = min(5, min(Counter(self.y).values()))
            if folds < 2:
                raise ValueError("OOF selection needs two distinct examples per class")
            self.oof = cross_val_predict(
                make_pipeline(
                    TfidfVectorizer(analyzer="char_wb"),
                    LogisticRegression(max_iter=500),
                ),
                self.texts,
                self.y,
                cv=StratifiedKFold(folds, shuffle=True, random_state=self.seed),
                method="predict_proba",
            )
        return self.oof

    def select(
        self, query, method, k, *, diversity=0.5, order="similarity", budget=2048
    ):
        if (
            k < 0
            or not 0 <= diversity <= 1
            or order not in ("similarity", "reverse", "random")
        ):
            raise ValueError("Invalid selection parameters")
        if not k:
            return []
        rng = Random(f"{self.seed}:{query.uuid}")
        text = normalize(query.description)
        sim = (self.x @ self.vectorizer.transform([text]).T).toarray().ravel()
        scores = sim.copy()
        if method == "bm25":
            scores = self.bm25(text)
        elif method in ("semantic", "hybrid", "mmr"):
            if not self.embed:
                raise ValueError("An embedding model is required")
            if self.vectors is None:
                self.vectors = self.embed(self.texts)
            scores = self.vectors @ self.embed([text])[0]
            if method == "hybrid":
                scores = (scores + sim) / 2
        elif method in ("hard", "confusion"):
            oof = self.errors()
            classes = np.unique(self.y)
            difficulty = (
                1 - oof[np.arange(len(self.y)), np.searchsorted(classes, self.y)]
            )
            scores = sim + difficulty
        elif method not in ("tfidf", "random", "stratified", "static"):
            raise ValueError(f"Unknown selector {method}")
        ranked = sorted(range(len(scores)), key=lambda i: -scores[i])
        if method == "static":
            ranked = list(range(len(self.rows)))
            Random(self.seed).shuffle(ranked)
        if method in ("random", "stratified"):
            rng.shuffle(ranked)
        if method in ("stratified", "confusion"):
            buckets = defaultdict(list)
            for i in ranked:
                buckets[self.y[i]].append(i)
            keys = sorted(buckets)
            if method == "stratified":
                rng.shuffle(keys)
            else:
                # Infer likely label from neighbors, never from the evaluation truth.
                anchor = self.y[
                    next(i for i in np.argsort(-sim) if self.texts[i] != text)
                ]
                errors = oof[self.y == anchor].mean(axis=0)
                rival = max(
                    (x for x in keys if x != anchor),
                    key=lambda x: errors[keys.index(x)],
                )
                keys = [anchor, rival]
            ranked = [
                buckets[c][j]
                for j in range(max(map(len, buckets.values())))
                for c in keys
                if j < len(buckets[c])
            ]
        seen = {text}
        chosen = []
        while ranked and len(chosen) < k:
            if method == "mmr" and chosen and self.vectors is not None:
                redundancy = (self.vectors[ranked] @ self.vectors[chosen].T).max(axis=1)
                pos = int(
                    np.argmax((1 - diversity) * scores[ranked] - diversity * redundancy)
                )
            else:
                pos = 0
            i = ranked.pop(pos)
            row = self.rows[i]
            cost = len(row.description.encode()) + len(self.y[i].encode()) + 24
            if row.uuid == query.uuid or self.texts[i] in seen or cost > budget:
                continue
            budget -= cost
            seen.add(self.texts[i])
            chosen.append(i)
        if method != "static":
            chosen.sort(
                key=lambda i: (
                    -float(
                        sim[i]
                        if method in ("random", "stratified", "hard", "confusion")
                        else scores[i]
                    )
                )
            )
        if order == "reverse":
            chosen.reverse()
        if order == "random":
            rng.shuffle(chosen)
        return [self.rows[i] for i in chosen]
