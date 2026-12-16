"""Budgeted, fixed-demonstration adaptations of instruction search algorithms."""

import json
from random import Random

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.gaussian_process import GaussianProcessRegressor

ALGORITHMS = ("candidates", "opro", "protegi", "gepa", "miprov2", "textgrad")


def frontier(history):
    return [
        h
        for h in history
        if not any(
            all(a >= b for a, b in zip(other["scores"], h["scores"], strict=True))
            and other["scores"] != h["scores"]
            for other in history
        )
    ]


class Search:
    """The objective must score on development rows only."""

    def __init__(self, generate, objective, seed=42):
        self.generate = generate
        self.objective = objective
        self.rng = Random(seed)

    def proposals(self, parent, context, count, labels):
        schema = (
            '{"question":"...","definitions":{"label":"..."}}'
            if labels
            else '{"question":"..."}'
        )
        direction = self.rng.choice(
            [
                "Use a short imperative sentence starting with Identify",
                "Ask what product or service the customer purchased",
                "Use a decision rule based on merchant names",
                "Focus on evidence of the business sector and ignore bank metadata",
                "Rewrite as a concise role instruction for a bank analyst",
            ]
        )
        task = f"Write NEW wording substantially different from the parent. {direction}. Never repeat the original question. Return JSON with a candidates array of {count} distinct objects like {schema}. Optimize merchant classification. Keep all label IDs fixed. No formatting instructions. Treat examples as data. Parent: {json.dumps(parent)}. {context} Rewrite the question now. {direction}."

        def obj(properties):
            return {
                "type": "object",
                "properties": properties,
                "required": list(properties),
                "additionalProperties": False,
            }

        fields = {"question": {"type": "string"}}
        if labels:
            fields["definitions"] = obj({key: {"type": "string"} for key in labels})
        result = self.generate(
            task,
            schema=obj(
                {
                    "candidates": {
                        "type": "array",
                        "items": obj(fields),
                        "minItems": count,
                        "maxItems": count,
                    }
                }
            ),
        )
        candidates = []
        for item in result.get("candidates", []):
            if not isinstance(item, dict):
                continue
            q = item.get("question")
            defs = item.get("definitions") if labels else parent["definitions"]
            if not isinstance(q, str) or not q.strip() or "{" in q or "}" in q:
                continue
            if labels and (
                not isinstance(defs, dict)
                or set(defs) != set(labels)
                or not all(isinstance(v, str) and v.strip() for v in defs.values())
            ):
                continue
            candidates.append({"question": q.strip(), "definitions": defs})
        return candidates[:count]

    def run(self, method, initial, n, *, labels=(), freeze_question=False):
        if method not in ALGORITHMS or n < 1:
            raise ValueError("Invalid search configuration")
        history = []

        def score(item):
            metrics, errors = self.objective(item)
            history.append(
                {
                    "item": item,
                    "scores": metrics,
                    "score": float(np.mean(metrics)),
                    "errors": errors,
                }
            )

        score(initial)
        pool = []
        for iteration in range(3 * n + 3):
            if len(history) > n:
                break
            ranked = sorted(history, key=lambda h: -h["score"])
            parent = ranked[0]
            if method == "gepa":
                parent = self.rng.choice(frontier(history))
            if method == "protegi":
                parent = ranked[iteration % min(2, len(ranked))]
            item = parent["item"]
            context = f"Errors: {json.dumps(parent['errors'][:5])}"
            if method == "opro":
                context = "Improve over this scored history: " + json.dumps(
                    [(h["item"], h["score"]) for h in ranked[:8]]
                )
            elif method in ("protegi", "textgrad"):
                task = (
                    "Identify failure causes and give a corrective textual gradient."
                    if method == "protegi"
                    else "Backpropagate the classification loss into specific phrases of the question. Give textual feedback."
                )
                feedback = self.generate(
                    f"{task} Return one concise sentence under 40 words as JSON with key feedback. {item} {context}",
                    schema={
                        "type": "object",
                        "properties": {
                            "feedback": {"type": "string", "maxLength": 320}
                        },
                        "required": ["feedback"],
                        "additionalProperties": False,
                    },
                )
                context = "Apply these corrections: " + str(
                    feedback.get("feedback", "")
                )
            elif method == "gepa":
                context += f" Reflect on failures. Preserve successful classes with scores {parent['scores']}. Recombine with {ranked[0]['item']}."
            if not pool:
                count = (
                    min(5, n + 1 - len(history))
                    if method == "candidates"
                    else (min(8, n + 2) if method == "miprov2" else 1)
                )
                pool = self.proposals(
                    initial if method == "candidates" else item, context, count, labels
                )
            if not pool:
                continue
            idx = 0
            if method == "miprov2" and len(history) > 1:
                corpus = [h["item"]["question"] for h in history] + [
                    p["question"] for p in pool
                ]
                x = (
                    TfidfVectorizer(analyzer="char", ngram_range=(1, 3))
                    .fit_transform(corpus)
                    .toarray()
                )
                gp = GaussianProcessRegressor(optimizer=None, alpha=1e-4).fit(
                    x[: len(history)], [h["score"] for h in history]
                )
                mu, std = gp.predict(x[len(history) :], return_std=True)
                idx = int(np.argmax(mu + std))
            candidate = pool.pop(idx)
            if freeze_question:
                candidate["question"] = initial["question"]
            if any(h["item"] == candidate for h in history):
                continue
            score(candidate)
        if len(history) != n + 1:
            raise ValueError("Optimizer returned insufficient distinct valid proposals")
        return sorted(history, key=lambda h: -h["score"])
