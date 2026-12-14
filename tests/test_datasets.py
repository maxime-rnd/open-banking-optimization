from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from open_banking_optimization import Dataset, load_transactions
from scripts.generate_data import generate

DATA = Path(__file__).resolve().parents[1] / "data"


class DatasetTests(TestCase):
    def test_splits(self):
        parts = [
            load_transactions(DATA / name)
            for name in (
                "dataset_1/train.csv",
                "dataset_1/eval.csv",
                "dataset_1/test.csv",
                "dataset_2/test.csv",
            )
        ]
        self.assertEqual(list(map(len, parts)), [1000, 200, 300, 300])
        self.assertEqual(len({t.uuid for part in parts for t in part}), 1800)
        for left, right in pairwise(parts[:3]):
            self.assertLess(
                max(t.date_execution for t in left),
                min(t.date_operation for t in right),
            )

    def test_reproducibility(self):
        with TemporaryDirectory() as folder:
            generate(Path(folder))
            for path in DATA.glob("dataset_*/*.csv"):
                copy = Path(folder) / path.relative_to(DATA)
                self.assertEqual(path.read_text(), copy.read_text())

    def test_invalid_csv(self):
        header, row = (DATA / "dataset_1/train.csv").read_text().splitlines()[:2]
        invalid_dates = row.rsplit(",", 2)[0] + ",2000-01-01,groceries"
        with TemporaryDirectory() as folder:
            path = Path(folder) / "bad.csv"
            for content in (
                "uuid",
                f"{header}\n{row}\n{row}",
                f"{header}\n{invalid_dates}",
                f"{header}\n{row.rsplit(',', 1)[0]},",
            ):
                path.write_text(content)
                with self.assertRaises(ValueError):
                    load_transactions(path)

    def test_labels_are_complete_and_hidden_from_predictors(self):
        for folder in ("dataset_1", "dataset_2"):
            data = Dataset.from_directory(DATA / folder)
            self.assertEqual(len(data.labels), len(data))
            for split in (data.train, data.eval, data.test):
                if split:
                    self.assertEqual(
                        {data.labels[t.uuid] for t in split},
                        {"groceries", "transport", "dining", "entertainment"},
                    )
                    self.assertTrue(all("label" not in t.model_dump() for t in split))
