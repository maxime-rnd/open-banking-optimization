"""Typed decisions through the OpenAI SDK's custom POST transport."""

import math
from collections.abc import Sequence

from openai import APIError, NotFoundError, OpenAI
from pydantic import BaseModel, Field

from ..prompts import Prompt
from ..schemas import PredictionResult, Transaction
from .base import Predictor


class Answer(BaseModel):
    input_tokens: int | None = None
    output_tokens: int | None = None
    choice: str | None = None
    probabilities: dict[str, float] | None = None
    confidence: float | None = Field(default=None, ge=0, le=1)
    noul: float | None = Field(default=None, ge=0, le=1)


class DecisionPredictor(Predictor):
    def __init__(
        self,
        client: OpenAI,
        model: str,
        prompt: Prompt | None = None,
        *,
        definitions: dict[str, str] | None = None,
    ):
        self.definitions = definitions
        self.client, self.model, self.prompt = client, model, prompt

    def _request(self, state: str, task: dict) -> Answer:
        payload = {"model": self.model, "state": state, "questions": {"decision": task}}
        result = self.client.post("/systemone", body=payload, cast_to=object)
        if not isinstance(result, dict) or not isinstance(result.get("answers"), dict):
            raise TypeError("Missing SystemOne answers")
        usage = result.get("usage") or {}
        return Answer.model_validate(
            {
                **result["answers"]["decision"],
                **{k: usage.get(k) for k in ("input_tokens", "output_tokens")},
            }
        )

    def ask(self, text: str, question: str) -> float:
        """Return P(true) for one binary question."""
        answer = self._request(text, {"type": "noul", "instructions": question})
        if answer.noul is None:
            raise ValueError("Missing binary probability")
        return answer.noul

    def predict(
        self, transaction: Transaction, *, question: str = "", labels: Sequence[str]
    ) -> PredictionResult:
        if not 2 <= len(labels) <= 26:
            raise ValueError("SystemOne choice requires 2-26 labels")
        if self.prompt and question:
            raise ValueError("Cannot override a versioned question")
        instructions = self.prompt.decision_question if self.prompt else question
        if not instructions:
            raise ValueError("Missing decision question")
        state = (
            (self.prompt.state or self.prompt.user).format(
                description=transaction.description
            )
            if self.prompt
            else transaction.description
        )
        if self.definitions is not None and set(self.definitions) != set(labels):
            raise ValueError("Definition IDs must match the taxonomy")
        try:
            answer = self._request(
                state,
                {
                    "type": "choice",
                    "instructions": instructions,
                    "criteria": self.definitions or dict.fromkeys(labels),
                },
            )
            scores = answer.probabilities
            label = answer.choice
            if (
                not scores
                or not label
                or label not in labels
                or set(scores) != set(labels)
                or any(not 0 <= p <= 1 for p in scores.values())
                or not math.isclose(sum(scores.values()), 1, abs_tol=1e-6)
            ):
                return PredictionResult(uuid=transaction.uuid, error="invalid_decision")
            return PredictionResult(
                uuid=transaction.uuid,
                label=label,
                probabilities=scores,
                confidence=scores[label],
                provider_confidence=answer.confidence,
                probability_source="systemone",
                input_tokens=answer.input_tokens,
                output_tokens=answer.output_tokens,
            )
        except NotFoundError as exc:
            raise RuntimeError(
                f"Check the SystemOne endpoint and whether {self.model} is installed"
            ) from exc
        except (APIError, ValueError, TypeError, KeyError) as exc:
            return PredictionResult(uuid=transaction.uuid, error=type(exc).__name__)
