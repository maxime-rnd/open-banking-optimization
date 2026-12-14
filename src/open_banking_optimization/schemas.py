from datetime import date
from decimal import Decimal
from typing import Self

from pydantic import UUID4, BaseModel, ConfigDict, Field, model_validator


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)


class Transaction(Record):
    uuid: UUID4
    description: str = Field(min_length=1)
    montant: Decimal = Field(decimal_places=2, allow_inf_nan=False)
    date_operation: date
    date_execution: date

    @model_validator(mode="after")
    def check_dates(self) -> Self:
        if self.date_execution < self.date_operation:
            raise ValueError("Execution precedes operation")
        return self


class PredictionResult(Record):
    uuid: UUID4
    label: str | None = Field(default=None, min_length=1)
    error: str | None = None
    expected: str | None = None
    logprobs: dict[str, float] | None = None
    token_logprob: float | None = None
    probability_source: str | None = None
    provider_confidence: float | None = Field(default=None, ge=0, le=1)
    response_model: str | None = None
    confidence: float | None = Field(default=None, ge=0, le=1)
    probabilities: dict[str, float] | None = None
    latency_ms: float | None = Field(default=None, ge=0)
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    cost: Decimal | None = Field(default=None, ge=0)
