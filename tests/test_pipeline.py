from unittest import TestCase

from open_banking_optimization import Dataset, PredictionResult
from open_banking_optimization.evaluation import evaluate
from open_banking_optimization.predictors import Predictor


class ConstantPredictor(Predictor):
    def predict(self, transaction, *, question, labels):
        return PredictionResult(uuid=transaction.uuid, label=labels[0])


class PipelineTests(TestCase):
    def test_layouts(self):
        full = Dataset.from_directory("data/dataset_1")
        external = Dataset.from_directory("data/dataset_2")
        self.assertEqual(
            (len(full.train), len(full.eval), len(full.test)), (1000, 200, 300)
        )
        self.assertEqual((external.train, external.eval, len(external)), ((), (), 300))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            Dataset(name="overlap", train=full.train, eval=full.eval, test=full.eval)

    def test_metrics(self):
        rows = Dataset.from_directory("data/dataset_1").eval[:2]
        truth = {rows[0].uuid: "a", rows[1].uuid: "b"}
        report = evaluate(
            ConstantPredictor(), rows, truth, question="?", labels=["a", "b"]
        )
        self.assertEqual(report.accuracy, 0.5)
        self.assertAlmostEqual(report.macro_f1, 1 / 3)
