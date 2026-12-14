import csv
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from random import Random
from uuid import UUID

ROOT = Path(__file__).resolve().parents[1] / "data"
MERCHANTS = {
    "dataset_1": {
        "MARCHE LUNE": "groceries",
        "VELO BLEU": "transport",
        "CAFE MISTRAL": "dining",
        "STUDIO NORD": "entertainment",
    },
    "dataset_2": {
        "Green Basket": "groceries",
        "City Wheels": "transport",
        "Bean House": "dining",
        "West Media": "entertainment",
    },
}
SPLITS = [
    ("dataset_1", "train", 1000, 1, 41),
    ("dataset_1", "eval", 200, 4, 42),
    ("dataset_1", "test", 300, 7, 43),
    ("dataset_2", "test", 300, 7, 44),
]


def generate(root: Path = ROOT) -> None:
    for dataset, split, size, month, seed in SPLITS:
        rng = Random(seed)
        folder = root / dataset
        folder.mkdir(parents=True, exist_ok=True)
        rows = []
        for _ in range(size):
            day = date(2026, month, 1) + timedelta(days=rng.randrange(85))
            execution = day + timedelta(days=rng.randrange(4))
            merchant = rng.choice(tuple(MERCHANTS[dataset]))
            credit = rng.random() < 0.2
            if dataset == "dataset_1":
                prefix = "VIR RECU" if credit else "CB"
            else:
                prefix = "Transfer from" if credit else "Card payment"
            amount = Decimal(rng.randint(100, 250000 if credit else 20000)).scaleb(-2)
            uid = UUID(int=rng.getrandbits(128), version=4)
            rows.append(
                (
                    uid,
                    f"{prefix} {merchant} {rng.randrange(10000):04d}",
                    amount if credit else -amount,
                    day,
                    execution,
                    MERCHANTS[dataset][merchant],
                )
            )
        with (folder / f"{split}.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(
                [
                    "uuid",
                    "description",
                    "montant",
                    "date_operation",
                    "date_execution",
                    "label",
                ]
            )
            writer.writerows(sorted(rows, key=lambda row: row[3]))


if __name__ == "__main__":
    generate()
