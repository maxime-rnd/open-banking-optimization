"""Shared evaluation and request accounting for optimization studies."""

import json
from collections import Counter
from decimal import Decimal
from time import perf_counter

import numpy as np
from openai import DefaultHttpxClient, OpenAI

from .evaluation.metrics import summarize
from .predictors.decision import DecisionPredictor
from .predictors.llm import ChatPredictor
from .schemas import PredictionResult
from .tracking.register import digest, save, write_json


class Research:
    def __init__(self, args, data, folder):
        self.args, self.data, self.folder = args, data, folder
        self.labels = sorted({data.labels[t.uuid] for t in data.train})
        self.calls = 0
        self.usage = []
        self.vectors = {}
        self.results = {}
        self.clients = {}
        self.start = perf_counter()
        self.fingerprint = digest(
            [
                t.model_dump(mode="json") | {"target": data.labels[t.uuid]}
                for t in (*data.train, *data.eval)
            ]
        )

    def client(self, role):
        import os

        if role not in self.clients:
            prefix = role.upper()
            url = os.getenv(prefix + "_BASE_URL", "http://127.0.0.1:11434/v1")
            local = url in ("http://127.0.0.1:11434/v1", "http://localhost:11434/v1")
            if not local and not self.args.allow_remote:
                raise ValueError("Remote endpoints require --allow-remote")
            self.clients[role] = OpenAI(
                base_url=url,
                api_key="ollama" if local else os.environ[prefix + "_API_KEY"],
                timeout=120,
                max_retries=0,
                http_client=DefaultHttpxClient(trust_env=not local),
            )
        return self.clients[role]

    def reserve(self, role):
        if self.calls >= self.args.max_calls:
            raise RuntimeError("Request budget exhausted")
        self.calls += 1
        self.usage.append(
            {
                "role": role,
                "model": getattr(self.args, role),
                "input": None,
                "output": None,
            }
        )
        return perf_counter()

    def charge(self, start, inp, out):
        item = self.usage[-1]
        item.update(input=inp, output=out, ms=(perf_counter() - start) * 1000)
        rates = self.args.prices.get(item["role"])
        item["cost"] = (
            (inp * rates[0] + out * rates[1]) / 1e6
            if rates and inp is not None and out is not None
            else None
        )

    def generate(self, instruction, *, schema=None):
        fmt = (
            {"type": "json_object"}
            if not schema
            else {
                "type": "json_schema",
                "json_schema": {"name": "proposal", "schema": schema, "strict": True},
            }
        )
        start = self.reserve("optimizer")
        response = self.client("optimizer").chat.completions.create(
            model=self.args.optimizer,
            messages=[{"role": "user", "content": instruction + " /no_think"}],
            temperature=0.7,
            response_format=fmt,
            max_tokens=1600,
            **(
                {"reasoning_effort": "none"}
                if self.args.optimizer.startswith("qwen3")
                else {}
            ),
        )
        u = response.usage
        self.charge(
            start, u.prompt_tokens if u else None, u.completion_tokens if u else None
        )
        result = json.loads(response.choices[0].message.content or "{}")
        if not isinstance(result, dict):
            raise TypeError("Expected optimizer JSON object")
        return result

    def embed(self, texts):
        missing = list(dict.fromkeys(t for t in texts if t not in self.vectors))
        for i in range(0, len(missing), 32):
            batch = missing[i : i + 32]
            start = self.reserve("embedding")
            response = self.client("embedding").embeddings.create(
                model=self.args.embedding, input=batch, encoding_format="float"
            )
            self.charge(
                start, response.usage.prompt_tokens if response.usage else None, 0
            )
            for row in response.data:
                vec = np.asarray(row.embedding)
                self.vectors[batch[row.index]] = vec / max(np.linalg.norm(vec), 1e-12)
        return np.stack([self.vectors[t] for t in texts])

    def predict(self, role, row, prompt, definitions=None, examples=()):
        shots = [(t.description, self.data.labels[t.uuid]) for t in examples]
        model = getattr(self.args, role)
        if role == "decision":
            if shots:
                raise ValueError("Demonstrations require chat")
            predictor = DecisionPredictor(
                self.client(role), model, prompt, definitions=definitions
            )
        else:
            predictor = ChatPredictor(
                self.client(role),
                model,
                prompt=prompt,
                definitions=definitions,
                examples=shots,
                max_tokens=32,
                disable_thinking=model.startswith("qwen3"),
                constrained=model.startswith("qwen3"),
            )
        start = self.reserve(role)
        result = predictor.predict(row, labels=self.labels)
        self.charge(start, result.input_tokens, result.output_tokens)
        cost = self.usage[-1]["cost"]
        return result.model_copy(
            update={"cost": Decimal(str(cost)) if cost is not None else None}
        )

    def evaluate(
        self,
        name,
        role,
        rows,
        prompt,
        *,
        defs=None,
        selector=None,
        ensemble=None,
        dynamic=False,
        settings=None,
    ):
        trace = []
        predictions = []
        before = len(self.usage)
        for t in rows:
            start = perf_counter()
            offset = len(self.usage)
            examples = selector(t) if selector else []
            selection_ms = (perf_counter() - start) * 1000
            current = defs
            if dynamic:
                current = self.generate(
                    f"Adapt these merchant definitions for the input {t.description!r}. Return exactly the same keys mapped to concise strings. {json.dumps(defs)}",
                    schema={
                        "type": "object",
                        "properties": {k: {"type": "string"} for k in self.labels},
                        "required": self.labels,
                        "additionalProperties": False,
                    },
                )
                if set(current) != set(self.labels) or not all(
                    isinstance(v, str) for v in current.values()
                ):
                    raise ValueError("Changed taxonomy")
            votes = [
                self.predict(role, t, prompt, d, examples)
                for d in (ensemble or [current])
            ]
            r = votes[0]
            if ensemble:
                valid = Counter(v.label for v in votes if not v.error and v.label)
                winner = valid.most_common(1)[0][0] if valid else None
                r = PredictionResult(
                    uuid=t.uuid,
                    label=winner,
                    cost=sum(v.cost for v in votes if v.cost is not None)
                    if all(v.cost is not None for v in votes)
                    else None,
                    error=None if winner else "no_vote",
                    input_tokens=sum(v.input_tokens or 0 for v in votes)
                    if all(v.input_tokens is not None for v in votes)
                    else None,
                    output_tokens=sum(v.output_tokens or 0 for v in votes)
                    if all(v.output_tokens is not None for v in votes)
                    else None,
                )
            trace.append(
                {
                    "uuid": str(t.uuid),
                    "effective_k": len(examples),
                    "selection_ms": selection_ms,
                    "usage_start": offset,
                    "usage_end": len(self.usage),
                    "examples": [str(x.uuid) for x in examples],
                    "definitions": current if dynamic else None,
                    "votes": [v.model_dump(mode="json") for v in votes]
                    if ensemble
                    else None,
                }
            )
            predictions.append(
                r.model_copy(
                    update={
                        "expected": self.data.labels[t.uuid],
                        "latency_ms": (perf_counter() - start) * 1000,
                    }
                )
            )
        report = summarize(predictions, self.labels)
        left, right = self.args.pair
        confusion = {
            f"{a}->{b}": sum(p.expected == a and p.label == b for p in predictions)
            for a, b in [(left, right), (right, left)]
        }
        cfg = {
            "baseline": name,
            "model": getattr(self.args, role),
            "seed": self.args.seed,
            "prompt": {**prompt.model_dump(), "sha256": prompt.sha256},
            "dataset": self.fingerprint,
            "cohort": digest([(p.uuid, p.expected) for p in predictions]),
            "target": 0.95,
            "labels": self.labels,
            "split": "eval" if rows[0] in self.data.eval else "train-development",
            "definitions": ensemble or defs,
            "settings": settings,
        }
        save(self.folder / name, cfg, report)
        write_json(self.folder / name / "trace.json", trace)
        self.results[name] = {
            "macro_f1": report.macro_f1,
            "accuracy": report.accuracy,
            "calls": len(self.usage) - before,
            "cost": sum(x["cost"] for x in self.usage[before:])
            if all(x.get("cost") is not None for x in self.usage[before:])
            else None,
            "confusion": confusion,
            "errors": report.metrics["errors"],
        }
        return report

    def finish(self):
        for client in self.clients.values():
            client.close()
        write_json(self.folder / "usage.json", self.usage)
        write_json(
            self.folder / "summary.json",
            {
                "results": self.results,
                "requests": self.calls,
                "elapsed_seconds": perf_counter() - self.start,
                "seed": self.args.seed,
                "prices": self.args.prices,
                "cost": sum(r["cost"] for r in self.usage)
                if all(r.get("cost") is not None for r in self.usage)
                else None,
            },
        )
