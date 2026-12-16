"""Train-only feature search using a bounded vocabulary of numeric operations."""

import re
from time import perf_counter

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

from .evaluation.metrics import summarize
from .schemas import PredictionResult
from .tracking.register import digest, save, write_json


def raw(t):
    return {
        "amount": float(t.montant),
        "weekday": t.date_operation.weekday(),
        "day": t.date_operation.day,
        "delay": (t.date_execution - t.date_operation).days,
        "length": len(t.description),
        "digits": sum(x.isdigit() for x in t.description),
        "words": len(t.description.split()),
        "credit": int(t.montant > 0),
    }


class FeatureSearch:
    def __init__(self, train, truth, seed):
        self.rows = list(train)
        self.y = np.array([truth[t.uuid] for t in train])
        self.fit_idx, self.val_idx = train_test_split(
            np.arange(len(train)), test_size=0.25, random_state=seed, stratify=self.y
        )
        self.base = list(raw(train[0]))
        self.seed = seed

    def transform(self, rows, features):
        data = [raw(t) for t in rows]
        cols = {key: np.array([d[key] for d in data], dtype=float) for key in self.base}
        for name in features:
            if name in cols:
                continue
            parts = name.split(":")
            match parts:
                case ["product", a, b] if a in self.base and b in self.base:
                    cols[name] = cols[a] * cols[b]
                case ["ratio", a, b] if a in self.base and b in self.base:
                    cols[name] = cols[a] / (1 + np.abs(cols[b]))
                case ["log", a] if a in self.base:
                    cols[name] = np.log1p(np.abs(cols[a]))
                case ["contains", token] if re.fullmatch("[a-zA-Z]{3,30}", token):
                    cols[name] = np.array(
                        [
                            float(token.casefold() in t.description.casefold())
                            for t in rows
                        ]
                    )
                case _:
                    raise ValueError(f"Unknown operation {name}")
        return np.column_stack(list(cols.values()))

    def estimator(self):
        return make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=500, random_state=self.seed)
        )

    def search(self, mode, generate, rounds):
        chosen = []
        history = []

        def score(features):
            x = self.transform(self.rows, features)
            model = self.estimator().fit(x[self.fit_idx], self.y[self.fit_idx])
            return float(
                f1_score(
                    self.y[self.val_idx],
                    model.predict(x[self.val_idx]),
                    average="macro",
                )
            )

        best = score([])
        history.append({"name": "base", "macro_f1": best})
        tokens = sorted(
            {
                w
                for i in self.fit_idx
                for w in re.findall("[a-z]{3,30}", self.rows[i].description.lower())
            }
        )[:80]
        for _ in range(rounds):
            if mode == "interactions":
                candidates = (
                    [f"log:{a}" for a in self.base]
                    + [
                        f"product:{a}:{b}"
                        for i, a in enumerate(self.base)
                        for b in self.base[i:]
                    ]
                    + [f"contains:{t}" for t in tokens]
                )
            else:
                context = ""
                if mode == "octree":
                    x = self.transform(self.rows, chosen)
                    tree = DecisionTreeClassifier(
                        max_depth=3, random_state=self.seed
                    ).fit(x[self.fit_idx], self.y[self.fit_idx])
                    context = export_text(tree, feature_names=self.base + chosen)
                prompt = f"Predict {sorted(set(self.y))} from {self.base}. Suggest novel useful transforms. Allowed operations: log:column, ratio:column:column, product:column:column, contains:word. Training words: {tokens}. Accepted: {chosen}. Prior validation results: {history[-12:]}. Tree rules: {context}. Return JSON with features array of 5 operation strings."
                candidates = generate(
                    prompt,
                    schema={
                        "type": "object",
                        "properties": {
                            "features": {
                                "type": "array",
                                "items": {"type": "string"},
                                "maxItems": 5,
                            }
                        },
                        "required": ["features"],
                        "additionalProperties": False,
                    },
                ).get("features", [])
            ranked = []
            for name in candidates[:128]:
                if not isinstance(name, str) or name in chosen or name in self.base:
                    continue
                try:
                    value = score([*chosen, name])
                except ValueError:
                    continue
                ranked.append((value, name))
                history.append(
                    {"name": name, "macro_f1": value, "parent": chosen.copy()}
                )
            if ranked and max(ranked)[0] > best:
                best, name = max(ranked)
                chosen.append(name)
            elif mode == "interactions":
                break
        return chosen, history


def run_features(study, rows):
    data = study.data
    mode = study.args.features
    search = FeatureSearch(data.train, data.labels, study.args.seed)
    chosen, history = search.search(mode, study.generate, study.args.candidates)
    write_json(
        study.folder / "features.json", {"selected": chosen, "validation": history}
    )
    for name, features in (("base", []), (mode, chosen)):
        model = search.estimator().fit(search.transform(data.train, features), search.y)
        preds = []
        for t in rows:
            start = perf_counter()
            prob = model.predict_proba(search.transform([t], features))[0]
            preds.append(
                PredictionResult(
                    uuid=t.uuid,
                    expected=data.labels[t.uuid],
                    label=model.classes_[prob.argmax()],
                    probabilities=dict(zip(model.classes_, prob.tolist(), strict=True)),
                    confidence=float(prob.max()),
                    latency_ms=(perf_counter() - start) * 1000,
                    probability_source="predict_proba",
                )
            )
        report = summarize(preds, study.labels)
        save(
            study.folder / name,
            {
                "baseline": name,
                "model": "logistic",
                "features": features,
                "labels": study.labels,
                "seed": study.args.seed,
                "prompt": None,
                "split": "eval",
                "dataset": study.fingerprint,
                "target": 0.95,
                "cohort": digest([(p.uuid, p.expected) for p in preds]),
            },
            report,
        )
        study.results[name] = {"accuracy": report.accuracy, "macro_f1": report.macro_f1}
