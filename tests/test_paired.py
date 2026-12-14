from unittest import TestCase
from uuid import uuid4

from open_banking_optimization.evaluation.paired import paired_comparison
from open_banking_optimization.schemas import PredictionResult


class PairedTests(TestCase):
    def setUp(self):
        self.labels = ["a", "b"]
        self.rows = [
            PredictionResult(uuid=uuid4(), label=x, expected=x) for x in self.labels * 4
        ]

    def test_identical_predictions(self):
        result = paired_comparison(self.rows, self.rows, self.labels, samples=50)
        self.assertEqual(result["accuracy_mcnemar_p"], 1)
        self.assertEqual(result["ties"], 8)
        for metric in result["candidate_minus_reference"].values():
            self.assertEqual(metric["ci95"], [0, 0])

    def test_all_wins(self):
        failed = [p.model_copy(update={"error": "timeout"}) for p in self.rows]
        result = paired_comparison(failed, self.rows, self.labels, samples=50)
        self.assertEqual(result["wins"], 8)
        self.assertAlmostEqual(result["accuracy_mcnemar_p"], 2 / 256)
        self.assertEqual(result["candidate_minus_reference"]["macro_f1"]["delta"], 1)

    def test_pairing_guards(self):
        for other in (self.rows[::-1], self.rows[:-1], [self.rows[0]] * 8):
            with self.assertRaises(ValueError):
                paired_comparison(self.rows, other, self.labels)

    def test_seed_and_direction(self):
        rows = [*self.rows]
        rows[0] = rows[0].model_copy(update={"label": "b"})
        result = paired_comparison(self.rows, rows, self.labels, samples=100)
        self.assertEqual(
            result, paired_comparison(self.rows, rows, self.labels, samples=100)
        )
        self.assertEqual(
            result["candidate_minus_reference"]["accuracy"]["delta"], -0.125
        )
