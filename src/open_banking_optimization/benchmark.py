"""Validated model settings for a single benchmark variant."""

import os
from decimal import Decimal
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .prompts import Prompt

METHODS = {
    ("tfidf-logistic", "supervised"): "B01",
    ("tfidf-lightgbm", "supervised"): "B02",
    ("embedding", "supervised"): "B03",
    ("llm", "zero-shot"): "B04",
    ("llm", "few-shot"): "B05",
    ("llm", "logprobs"): "B06",
    ("jev", "zero-shot"): "B07",
    ("jev", "few-shot"): "B08",
    ("local", "zero-shot"): "B09",
    ("decision", "zero-shot"): "B10",
}
MODEL_TYPES = sorted({kind for kind, _ in METHODS})
STRATEGIES = sorted({strategy for _, strategy in METHODS})


class ModelConfig(BaseModel):
    model_config = ConfigDict(
        extra="forbid", frozen=True, allow_inf_nan=False, str_strip_whitespace=True
    )
    model_type: str
    model_name: str | None = Field(default=None, min_length=1)
    strategy: Literal["zero-shot", "few-shot", "logprobs", "supervised"] | None = None
    prompt_name: str = "merchant-category"
    prompt_version: str = "1.0.0"
    prompt_dir: Path | None = None
    prompt_sha256: str | None = Field(default=None, pattern="^[0-9a-f]{64}$")
    shots_per_class: int = Field(default=1, ge=1)
    seed: int | None = None
    temperature: float = Field(default=0, ge=0, le=2)
    top_p: float | None = Field(default=None, gt=0, le=1)
    max_tokens: int | None = Field(default=None, ge=1)
    top_logprobs: int = Field(default=20, ge=1, le=20)
    batch_size: int = Field(default=32, ge=1)
    timeout: float = Field(default=60, gt=0)
    base_url: str | None = None
    api_key_env: str | None = Field(default=None, pattern="^[A-Za-z_][A-Za-z0-9_]*$")
    prices: tuple[Decimal, Decimal] | None = None

    @property
    def chat(self) -> bool:
        return self.model_type in {"llm", "jev", "local"}

    @property
    def remote(self) -> bool:
        return self.chat or self.model_type in {"embedding", "decision"}

    @property
    def mode(self) -> str:
        return self.strategy or (
            "zero-shot" if self.chat or self.model_type == "decision" else "supervised"
        )

    @property
    def baseline(self) -> str:
        return METHODS[(self.model_type, self.mode)]

    @model_validator(mode="after")
    def check_options(self) -> Self:
        if (self.model_type, self.mode) not in METHODS:
            raise ValueError(f"Unsupported combination {self.model_type}/{self.mode}")
        allowed = {"model_type", "strategy"}
        if self.chat or self.model_type == "tfidf-lightgbm":
            allowed.add("seed")
        if self.remote:
            allowed.update(
                {"model_name", "base_url", "api_key_env", "timeout", "prices"}
            )
        if self.chat:
            allowed.update(
                {
                    "prompt_name",
                    "prompt_version",
                    "prompt_dir",
                    "prompt_sha256",
                    "temperature",
                    "top_p",
                    "max_tokens",
                }
            )
        if self.model_type == "decision":
            allowed.update(
                {"prompt_name", "prompt_version", "prompt_dir", "prompt_sha256"}
            )
        if self.model_type == "embedding":
            allowed.add("batch_size")
        if self.mode == "few-shot":
            allowed.add("shots_per_class")
        if self.mode == "logprobs":
            allowed.add("top_logprobs")
            if self.max_tokens not in (None, 1):
                raise ValueError("Logprob mode requires exactly one output token")
        if extra := self.model_fields_set - allowed:
            raise ValueError(
                f"Unsupported options for {self.model_type}/{self.mode}: {sorted(extra)}"
            )
        if self.prices and any(v < 0 or not v.is_finite() for v in self.prices):
            raise ValueError("Use finite nonnegative input and output prices")
        return self

    def load_prompt(self) -> Prompt | None:
        if not self.chat and self.model_type != "decision":
            return None
        prompt = Prompt.load(
            self.prompt_name,
            self.prompt_version,
            directory=self.prompt_dir,
            sha256=self.prompt_sha256,
        )
        if self.model_type == "decision" and not prompt.decision_question:
            raise ValueError("A decision prompt must include decision_question")
        return prompt

    def generation(self) -> dict:
        if not self.chat:
            return {}
        return {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": 1 if self.mode == "logprobs" else self.max_tokens,
            **({"top_logprobs": self.top_logprobs} if self.mode == "logprobs" else {}),
        }

    def resolve(self, *, preview: bool = False):
        if not self.remote:
            return self.model_type, None, None
        prefix = self.model_type.upper()
        name = self.model_name or os.getenv(f"{prefix}_MODEL")
        if not name:
            raise ValueError(f"Provide --model-name or {prefix}_MODEL")
        url = (
            self.base_url
            or os.getenv(f"{prefix}_BASE_URL")
            or os.getenv("OPENAI_BASE_URL")
        )
        if (
            self.model_type == "decision"
            and name.split(":")[0] == "tev1"
            and not self.base_url
            and not os.getenv("DECISION_BASE_URL")
        ):
            url = "http://127.0.0.1:11434/v1"
        if not url and not preview:
            raise ValueError(f"Set {prefix}_BASE_URL or OPENAI_BASE_URL")
        key_env = self.api_key_env or (
            f"{prefix}_API_KEY"
            if self.base_url or os.getenv(f"{prefix}_BASE_URL")
            else "OPENAI_API_KEY"
        )
        key = os.getenv(key_env)
        if (
            self.model_type == "decision"
            and not self.api_key_env
            and url in ("http://127.0.0.1:11434/v1", "http://localhost:11434/v1")
        ):
            key = "ollama"
        if not key and not preview:
            raise ValueError(
                f"Set {key_env} or supply --api-key-env with the name of a credential variable"
            )
        prices = self.prices
        if prices is None and (raw := os.getenv(f"{prefix}_PRICES")):
            try:
                a, b = map(Decimal, raw.split(","))
            except (ArithmeticError, ValueError) as exc:
                raise ValueError(f"Invalid {prefix}_PRICES") from exc
            if any(not x.is_finite() or x < 0 for x in (a, b)):
                raise ValueError("Expected finite nonnegative prices")
            prices = (a, b)
        return (
            name,
            {
                "base_url": url,
                "api_key": key,
                "timeout": self.timeout,
                "max_retries": 0,
            },
            prices,
        )
