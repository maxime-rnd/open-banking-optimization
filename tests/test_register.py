import json
import math
import os
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from uuid import uuid4

from openai import DefaultHttpxClient, OpenAI

from open_banking_optimization import Dataset, PredictionResult
from open_banking_optimization.evaluation.metrics import summarize
from open_banking_optimization.predictors.llm import ChatPredictor, gateway_scores
from open_banking_optimization.tracking.register import compare, replay
from scripts import benchmark


class MetricTests(TestCase):
    def test_gateway_scores(self):
        from types import SimpleNamespace

        message = SimpleNamespace(
            model_extra={"class_logprobs": {"a": math.log(0.7), "b": math.log(0.3)}}
        )
        self.assertAlmostEqual(
            gateway_scores(message, ["a", "b"])["probabilities"]["a"], 0.7
        )
        message.model_extra["class_probabilities"] = {"a": 0.1, "b": 0.9}
        self.assertEqual(
            gateway_scores(message, ["a", "b"])["error"], "inconsistent_class_scores"
        )

    def test_tied_scores(self):
        rows = [
            PredictionResult(
                uuid=uuid4(),
                label="a",
                expected=y,
                probabilities={"a": 0.5, "b": 0.5},
                latency_ms=1,
            )
            for y in ("a", "b")
        ]
        result = summarize(rows, ["a", "b"])
        m = result.metrics
        self.assertAlmostEqual(result.weighted_f1, 1 / 3)
        self.assertEqual(m["brier"], 0.5)
        self.assertAlmostEqual(m["nll"], math.log(2))
        self.assertEqual(m["ece"], 0)
        self.assertEqual(m["aurc"], 0.5)
        self.assertEqual(m["coverage_at_target_accuracy"], 0)
        self.assertEqual(m["roc_auc"], 0.5)
        self.assertEqual(m["pr_auc"], 0.75)
        self.assertEqual(m["recall_at_fpr_0.001"], 0)
        self.assertEqual(m["p99_ms"], 1)

    def test_missing_scores_and_errors(self):
        rows = [
            PredictionResult(uuid=uuid4(), label="a", expected="a"),
            PredictionResult(uuid=uuid4(), expected="b", error="timeout"),
        ]
        result = summarize(rows, ["a", "b"])
        self.assertEqual(result.accuracy, 0.5)
        self.assertEqual(result.metrics["error_rate"], 0.5)
        for key in ("roc_auc", "brier", "aurc", "cost_per_1000", "total_tokens"):
            self.assertIsNone(result.metrics[key])
        with self.assertRaises(ValueError):
            summarize(
                [rows[0].model_copy(update={"probabilities": {"a": 1}})], ["a", "b"]
            )

    def test_paired_variance(self):
        def record(seed, score):
            return {
                "config": {
                    "seed": seed,
                    "cohort": "a",
                    "baseline": "B04",
                    "prompt": "p",
                    "model": "m",
                },
                "accuracy": score,
                "macro_f1": score,
                "weighted_f1": score,
            }

        records = [record(1, 1), record(2, 0)]
        self.assertEqual(
            compare(records)["seed"][0]["sample_variance"]["accuracy"], 0.5
        )
        records[0]["config"]["cohort"] = "b"
        with self.assertRaises(ValueError):
            compare(records)


class SDKTests(TestCase):
    def setUp(self):
        # Exercise SDK request serialization and response parsing without network calls.
        http = import_module(DefaultHttpxClient.__mro__[1].__module__.split(".")[0])
        self.requests = []
        self.codes = "ABCD"

        def handler(request):
            body = json.loads(request.content)
            self.requests.append(body)
            if "input" in body:
                data = [
                    {
                        "object": "embedding",
                        "index": i,
                        "embedding": [float(len(t)), 1.0],
                    }
                    for i, t in enumerate(body["input"])
                ]
                return http.Response(
                    200,
                    json={
                        "object": "list",
                        "data": data[::-1],
                        "model": "mock",
                        "usage": {"prompt_tokens": 2, "total_tokens": 2},
                    },
                )
            log = body.get("logprobs")
            options = [
                {"token": t, "logprob": -2.0 - i, "bytes": None}
                for i, t in enumerate(self.codes)
            ]
            choice = {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "A" if log else "dining"},
            }
            if log:
                choice["logprobs"] = {
                    "content": [{**options[0], "top_logprobs": options}]
                }
            return http.Response(
                200,
                json={
                    "id": "test",
                    "object": "chat.completion",
                    "created": 1,
                    "model": "mock",
                    "choices": [choice],
                    "usage": {
                        "prompt_tokens": 5,
                        "completion_tokens": 1,
                        "total_tokens": 6,
                    },
                },
            )

        self.transport = http.MockTransport(handler)

    def client(self, **kwargs):
        return OpenAI(
            http_client=DefaultHttpxClient(transport=self.transport), **kwargs
        )

    def test_multiword_codes_and_missing_options(self):
        row = Dataset.from_directory("data/dataset_1").eval[0]
        with self.client(api_key="mock") as sdk:
            model = ChatPredictor(sdk, "mock", logprobs=True)
            labels = ["coffee shop", "travel card"]
            pred = model.predict(row, question="test", labels=labels)
            self.assertEqual(pred.label, labels[0])
            self.assertAlmostEqual(sum((pred.probabilities or {}).values()), 1)
            self.codes = "A"
            missing = model.predict(row, question="test", labels=labels)
            self.assertEqual(missing.error, "incomplete_logprobs")
            self.assertIsNone(missing.probabilities)

    def test_sdk_matrix_and_control_reuse(self):
        env = {
            "OPENAI_BASE_URL": "http://127.0.0.1:11434/v1",
            "OPENAI_API_KEY": "mock",
            "LLM_PRICES": "1,2",
            **{f"{p}_MODEL": "mock" for p in ("EMBEDDING", "LLM", "JEV", "LOCAL")},
        }
        with (
            TemporaryDirectory() as output,
            patch.dict(os.environ, env, clear=True),
            patch.object(benchmark, "OpenAI", self.client),
        ):
            args = [
                "benchmark",
                "--output",
                output,
                "--allow-api",
                "--max-calls",
                "46",
                "--limit",
                "2",
                "--baselines",
            ]
            with patch(
                "sys.argv", [*args, "B03", "B04", "B05", "B06", "B07", "B08", "B09"]
            ):
                benchmark.main()
            root = next(Path(output).iterdir())
            self.assertEqual(len(self.requests), 46)
            self.assertEqual(
                len(
                    {
                        json.loads(p.read_text())["config"]["cohort"]
                        for p in root.glob("*/report.json")
                    }
                ),
                1,
            )
            for i in range(3, 10):
                result = replay(root / f"B0{i}")
                self.assertEqual(result.metrics["valid_rate"], 1)
                if i == 4:
                    self.assertAlmostEqual(result.metrics["cost_per_1000"], 0.007)
                    self.assertEqual(result.metrics["total_tokens"], 12)
            self.assertEqual(len(self.requests[36]["messages"]), 10)
            with patch("sys.argv", [*args, "B04", "B07"]):
                benchmark.main()
            self.assertEqual(len(self.requests), 46)
