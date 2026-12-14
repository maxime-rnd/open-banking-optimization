from abc import ABC, abstractmethod
from collections.abc import Sequence

from ..schemas import PredictionResult, Transaction


class Predictor(ABC):
    """Common contract for LLM and decision model adapters."""

    @abstractmethod
    def predict(
        self,
        transaction: Transaction,
        *,
        question: str,
        labels: Sequence[str],
    ) -> PredictionResult:
        """Return one of the supplied labels for the given transaction."""
        raise NotImplementedError
