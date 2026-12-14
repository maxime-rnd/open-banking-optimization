import csv
from pathlib import Path
from typing import Self
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .schemas import Transaction


def load_transactions(path: str | Path) -> list[Transaction]:
    """Return model inputs only, even when the file contains ground truth."""
    return _read_split(Path(path))[0]


def _read_split(path: Path) -> tuple[list[Transaction], dict[UUID, str]]:
    transactions = []
    labels = {}
    seen = set()
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = list(Transaction.model_fields)
        if sorted(reader.fieldnames or []) not in (
            sorted(fields),
            sorted([*fields, "label"]),
        ):
            raise ValueError(f"{path}: invalid CSV header")
        for row in reader:
            try:
                label = (row.pop("label", None) or "").strip()
                if "label" in (reader.fieldnames or []) and not label:
                    raise ValueError("Missing label")
                transaction = Transaction.model_validate(row)
                if transaction.uuid in seen:
                    raise ValueError("Duplicate UUID")
            except ValueError as error:
                raise ValueError(f"{path}, line {reader.line_num}: {error}") from error
            seen.add(transaction.uuid)
            if label:
                labels[transaction.uuid] = label
            transactions.append(transaction)
    return transactions, labels


class Dataset(BaseModel):
    """A full development dataset or an external test set."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    name: str
    train: tuple[Transaction, ...] = ()
    eval: tuple[Transaction, ...] = ()
    test: tuple[Transaction, ...]
    labels: dict[UUID, str] = Field(default_factory=dict)

    @classmethod
    def from_directory(cls, directory: str | Path) -> Self:
        root = Path(directory)
        splits = {}
        labels = {}
        for split in ("train", "eval", "test"):
            path = root / f"{split}.csv"
            if split == "test" or path.exists():
                rows, targets = _read_split(path)
                labels.update(targets)
                if not rows:
                    raise ValueError(f"Empty split: {path}")
                splits[split] = tuple(rows)
        return cls(name=root.name, labels=labels, **splits)

    @model_validator(mode="after")
    def validate_splits(self) -> Self:
        if not self.test or bool(self.train) != bool(self.eval):
            raise ValueError("Expected train/eval/test or test only")
        ids = {t.uuid for s in (self.train, self.eval, self.test) for t in s}
        if len(ids) != len(self):
            raise ValueError("Duplicate transaction UUID within or across splits")
        if self.labels and (
            self.labels.keys() != ids
            or any(not v.strip() for v in self.labels.values())
        ):
            raise ValueError("Expected one label per transaction")
        return self

    def __len__(self) -> int:
        return len(self.train) + len(self.eval) + len(self.test)
