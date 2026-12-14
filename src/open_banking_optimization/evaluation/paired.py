"""Offline comparisons on the same ordered evaluation observations."""

from collections.abc import Sequence

import numpy as np
from scipy.stats import binomtest

from ..schemas import PredictionResult


def _scores(y: np.ndarray, pred: np.ndarray, weights: np.ndarray, k: int) -> np.ndarray:
    support = np.bincount(y, weights=weights, minlength=k)
    counts = np.bincount(pred, weights=weights, minlength=k + 1)[:k]
    tp = np.bincount(y, weights=weights * (pred == y), minlength=k)
    f1 = 2 * tp / np.maximum(support + counts, 1)
    return np.array([tp.sum() / weights.sum(), f1.mean(), f1 @ support / weights.sum()])


def paired_comparison(
    reference: Sequence[PredictionResult],
    candidate: Sequence[PredictionResult],
    labels: Sequence[str],
    *,
    samples: int = 2000,
    seed: int = 42,
) -> dict:
    """Candidate minus reference, using paired row bootstrap with fixed taxonomy."""
    if samples < 1 or seed < 0:
        raise ValueError("Expected positive resample count and nonnegative seed")
    n, k = len(reference), len(labels)
    if n < 2 or k < 2 or len(set(labels)) != k:
        raise ValueError("Need at least two rows and two distinct classes")
    keys = [(p.uuid, p.expected) for p in reference]
    if len({uid for uid, _ in keys}) != n or keys != [
        (p.uuid, p.expected) for p in candidate
    ]:
        raise ValueError("Expected matching, unique ordered UUIDs and reference labels")
    index = {x: i for i, x in enumerate(labels)}
    if any(p.expected not in index for p in reference):
        raise ValueError("Unknown ground truth")
    # Pool identical outcomes. Multinomial counts preserve the row bootstrap law.
    triples = np.array(
        [
            (
                index[str(a.expected)],
                index.get(a.label or "", k) if not a.error else k,
                index.get(b.label or "", k) if not b.error else k,
            )
            for a, b in zip(reference, candidate, strict=True)
        ]
    )
    outcomes, counts = np.unique(triples, axis=0, return_counts=True)
    y, left, right = outcomes.T
    wins = int(counts[(right == y) & (left != y)].sum())
    losses = int(counts[(left == y) & (right != y)].sum())

    def delta(weights: np.ndarray) -> np.ndarray:
        return _scores(y, right, weights, k) - _scores(y, left, weights, k)

    observed = delta(counts)
    rng = np.random.default_rng(seed)
    frequencies = counts / n
    draws = np.array([delta(rng.multinomial(n, frequencies)) for _ in range(samples)])
    low, high = np.quantile(draws, [0.025, 0.975], axis=0)
    return {
        "n": n,
        "samples": samples,
        "seed": seed,
        "primary": "macro_f1",
        "wins": wins,
        "losses": losses,
        "ties": n - wins - losses,
        "accuracy_mcnemar_p": float(binomtest(wins, wins + losses).pvalue)
        if wins + losses
        else 1.0,
        "candidate_minus_reference": {
            name: {"delta": float(observed[i]), "ci95": [float(low[i]), float(high[i])]}
            for i, name in enumerate(("accuracy", "macro_f1", "weighted_f1"))
        },
    }
