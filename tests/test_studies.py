import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from open_banking_optimization import Dataset, Prompt
from open_banking_optimization.features import FeatureSearch
from open_banking_optimization.optimization.labels.catalog import definitions
from open_banking_optimization.optimization.search import ALGORITHMS, Search
from open_banking_optimization.research import Research
from open_banking_optimization.retrieval.selector import ExampleIndex, normalize
from scripts.study import METHODS, MODES, parse_args


class StudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = Dataset.from_directory(Path("data/dataset_1"))

    def test_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "example.py"
            path.write_text(
                'RUN = {"limit": 8, "max_calls": 0}\n'
                'MODELS = {"llm": "test-model"}\n'
                'RETRIEVAL = {"k": [1, 3]}\n'
                'FEATURES = {"candidates": 8}\n'
            )
            self.assertEqual(
                parse_args(["features", "--config", str(path)]).candidates, 8
            )
            args = parse_args(["retrieval", "--config", str(path), "--limit", "3"])
            self.assertEqual(
                (args.llm, args.limit, args.k, args.candidates),
                ("test-model", 3, [1, 3], 20),
            )
            with self.assertRaises(RuntimeError):
                Research(args, self.data, Path(tmp)).reserve("llm")
            path.write_text('RUN = {"allow_remote": True}')
            with self.assertRaises(SystemExit):
                parse_args(["features", "--config", str(path)])

    def test_python_config_is_data_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "unsafe.py"
            path.write_text("raise RuntimeError('must never execute')")
            with self.assertRaises(SystemExit):
                parse_args(["prompts", "--config", str(path)])

    def test_prompt(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Prompt.load("merchant-category", "1.2.0")
            folder = p.publish(Path(tmp))
            self.assertEqual((folder / "state.txt").read_text(), p.state)
            self.assertEqual(
                Prompt.load(p.name, p.version, directory=Path(tmp), sha256=p.sha256), p
            )
            with self.assertRaises(FileExistsError):
                p.publish(Path(tmp))
            labels = sorted(set(self.data.labels.values()))
            for mode in MODES[1:6]:
                self.assertEqual(set(definitions(mode, labels)), set(labels))

    def test_algorithms(self):
        initial = {"question": "Original", "definitions": None}
        for method in ALGORITHMS:
            counter = iter(range(500))

            def propose(task, *, schema=None, counter=counter):
                if not schema or "feedback" in schema["properties"]:
                    return {"feedback": "Be precise"}
                return {
                    "candidates": [
                        {"question": f"New {next(counter)}"} for _ in range(8)
                    ]
                }

            n = 20 if method == "candidates" else 3
            ranked = Search(propose, lambda item: ([float(item != initial)], [])).run(
                method, initial, n
            )
            self.assertEqual(len(ranked), n + 1)
            self.assertEqual(ranked[-1]["item"], initial)

    def test_fixed_ids(self):
        initial = {"question": "Q", "definitions": {"x": "small"}}
        gen = Mock(
            return_value={
                "candidates": [
                    {"question": "Bad", "definitions": {"y": "bad"}},
                    {"question": "Changed", "definitions": {"x": "new"}},
                ]
            }
        )
        ranked = Search(gen, lambda item: ([1], [])).run(
            "gepa", initial, 1, labels=["x"], freeze_question=True
        )
        self.assertEqual(
            ranked[1]["item"], {"question": "Q", "definitions": {"x": "new"}}
        )

    def test_retrieval(self):
        def embed(texts):
            return np.array([[1.0, len(t) / 100] for t in texts])

        index = ExampleIndex(self.data.train, self.data.labels, embed=embed)
        query = self.data.train[0]
        for method in METHODS:
            selected = index.select(query, method, 20)
            self.assertTrue(selected, method)
            self.assertNotIn(query.uuid, [t.uuid for t in selected])
            self.assertEqual(
                len({normalize(t.description) for t in [query, *selected]}),
                len(selected) + 1,
            )
            self.assertEqual(
                selected[::-1], index.select(query, method, 20, order="reverse")
            )
            self.assertEqual(index.select(query, method, 5, budget=1), [])
        self.assertEqual(index.select(query, "tfidf", 0), [])

    def test_features(self):
        search = FeatureSearch(self.data.train, self.data.labels, 42)
        with self.assertRaises(ValueError):
            search.transform(self.data.eval, ["log:label"])
        for mode in ("octree", "caafe"):
            generate = Mock(return_value={"features": ["log:amount", "exec:bad"]})
            _, history = search.search(mode, generate, 1)
            self.assertEqual([x["name"] for x in history], ["base", "log:amount"])
            self.assertEqual("|---" in generate.call_args.args[0], mode == "octree")
