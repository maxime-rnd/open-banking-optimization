"""Study defaults. CLI options take precedence. Use only literal assignments."""

RUN: dict[str, str | int | list[str]] = {
    "data": "data/dataset_1",
    "output": "reports/studies",
    "seed": 42,
    "limit": 10,
    "max_calls": 160,
    "prompt_version": "1.2.0",
    "targets": ["llm", "decision"],
}

MODELS: dict[str, str] = {
    "llm": "qwen3:4b",
    "decision": "tev1:0.8b",
    "optimizer": "qwen3:4b",
    "embedding": "qwen3-embedding:0.6b",
}

# Per million input and output tokens. Missing rates mean unknown.
PRICES: dict[str, list[float]] = {
    # "llm": [0.0, 0.0],
}

PROMPTS: dict[str, str | int] = {
    "method": "manual",
    "component": "question",
    "dev_per_class": 3,
    "candidates": 20,
}

LABELS: dict[str, list[str]] = {
    "pair": ["groceries", "dining"],
    "modes": ["bare", "short", "long", "positive", "negative", "contrast"],
}

RETRIEVAL: dict[str, list[str] | list[int] | list[float] | int] = {
    "methods": ["tfidf"],
    "k": [0, 1, 3, 5, 10, 20],
    "orders": ["similarity"],
    "diversity": [0.0, 0.25, 0.5, 0.75, 1.0],
    "context": 4096,
}

FEATURES: dict[str, str | int] = {
    "features": "interactions",
    "candidates": 2,
}
