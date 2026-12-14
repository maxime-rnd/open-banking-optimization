from pathlib import Path
from uuid import uuid4

from open_banking_optimization import Dataset
from open_banking_optimization.evaluation import evaluate
from open_banking_optimization.predictors.classical import TfidfLogistic


def main() -> None:
    data = Dataset.from_directory("data/dataset_1")
    train_truth = {t.uuid: data.labels[t.uuid] for t in data.train}
    eval_truth = {t.uuid: data.labels[t.uuid] for t in data.eval}
    model = TfidfLogistic().fit(data.train, train_truth)
    report = evaluate(
        model,
        data.eval,
        eval_truth,
        question="What is the merchant category?",
        labels=sorted(set(train_truth.values())),
    )
    output = Path("reports") / f"b01_category_eval_{uuid4()}.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    print(
        f"{output}: n={len(report.predictions)} accuracy={report.accuracy:.3f} "
        f"macro_f1={report.macro_f1:.3f}"
    )


if __name__ == "__main__":
    main()
