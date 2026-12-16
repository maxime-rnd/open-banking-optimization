"""Versioned message templates shared by benchmarks and inference."""

import hashlib
import json
import re
from collections.abc import Sequence
from pathlib import Path
from string import Formatter
from typing import Self

from openai.types.chat import ChatCompletionMessageParam
from pydantic import BaseModel, ConfigDict, Field, model_validator

NAME = r"^[a-z][a-z0-9_-]*$"
VERSION = r"^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$"
BUILTINS = Path(__file__).parent / "templates"


class Prompt(BaseModel):
    """An immutable release of the complete system and user message templates."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    name: str = Field(pattern=NAME)
    version: str = Field(pattern=VERSION)
    system: str = Field(min_length=1)
    user: str = Field(min_length=1)
    decision_question: str | None = Field(default=None, min_length=1)
    state: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def validate_templates(self) -> Self:
        for template, required in (
            (self.system, "labels"),
            (self.user, "description"),
            (self.state or self.user, "description"),
        ):
            fields = [
                (field, spec, conversion)
                for _, field, spec, conversion in Formatter().parse(template)
                if field is not None
            ]
            if fields != [(required, "", None)]:
                raise ValueError(
                    f"Expected exactly one plain {{{required}}} placeholder"
                )
        return self

    @property
    def sha256(self) -> str:
        data = self.model_dump()
        if self.state is None:
            data.pop("state")
        payload = json.dumps(data, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()

    @classmethod
    def load(
        cls,
        name: str,
        version: str,
        *,
        directory: Path | None = None,
        sha256: str | None = None,
    ) -> Self:
        if not re.fullmatch(NAME, name) or not re.fullmatch(VERSION, version):
            raise ValueError(
                "Provide a safe prompt name and exact major.minor.patch version"
            )
        path = (directory or BUILTINS) / name / f"{version}.json"
        folder = path.with_suffix("")
        if folder.is_dir():
            parts = {
                k: (folder / f"{k}.txt").read_text(encoding="utf-8")
                for k in ("system", "user", "state", "decision_question")
                if (folder / f"{k}.txt").is_file()
            }
            prompt = cls.model_validate({"name": name, "version": version, **parts})
        elif path.is_file():
            prompt = cls.model_validate_json(path.read_bytes())
        else:
            raise ValueError(
                f"Unknown prompt release {name}@{version} in {path.parent}"
            )
        if (prompt.name, prompt.version) != (name, version):
            raise ValueError("Prompt metadata differs from its release path")
        if sha256 is not None and prompt.sha256 != sha256:
            raise ValueError("Prompt checksum mismatch")
        return prompt

    def publish(self, directory: Path) -> Path:
        path = directory / self.name / self.version
        if (path.parent / f"{self.version}.json").exists():
            raise FileExistsError(path)
        path.mkdir(parents=True, exist_ok=False)
        for key in ("system", "user", "state", "decision_question"):
            value = getattr(self, key)
            if value is not None:
                (path / f"{key}.txt").write_text(value, encoding="utf-8", newline="\n")
        return path

    @staticmethod
    def codebook(labels: Sequence[str], logprobs: bool = False) -> dict[str, str]:
        if (
            not labels
            or len(set(labels)) != len(labels)
            or any(not x.strip() for x in labels)
        ):
            raise ValueError("Provide distinct nonempty labels")
        if logprobs and len(labels) > 20:
            raise ValueError("Logprob scoring supports at most 20 labels")
        return {
            chr(65 + i) if logprobs else label: label for i, label in enumerate(labels)
        }

    def render(
        self,
        description: str,
        labels: Sequence[str],
        *,
        examples: Sequence[tuple[str, str]] = (),
        logprobs: bool = False,
        definitions: dict[str, str] | None = None,
    ) -> list[ChatCompletionMessageParam]:
        codes = self.codebook(labels, logprobs)
        reverse = {label: key for key, label in codes.items()}
        if definitions is not None and set(definitions) != set(labels):
            raise ValueError("Definition IDs must match the taxonomy")
        options = (
            {key: f"{label}: {definitions[label]}" for key, label in codes.items()}
            if definitions
            else codes
        )
        messages: list[ChatCompletionMessageParam] = [
            {
                "role": "system",
                "content": self.system.format(
                    labels=json.dumps(options, ensure_ascii=False)
                ),
            }
        ]
        for text, answer in examples:
            if answer not in reverse:
                raise ValueError(f"Unknown example label {answer}")
            messages.extend(
                [
                    {"role": "user", "content": self.user.format(description=text)},
                    {"role": "assistant", "content": reverse[answer]},
                ]
            )
        messages.append(
            {"role": "user", "content": self.user.format(description=description)}
        )
        return messages
