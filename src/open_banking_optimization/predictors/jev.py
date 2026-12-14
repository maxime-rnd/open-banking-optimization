"""Use only with a Jev deployment exposing OpenAI-compatible chat completions."""

from .llm import ChatPredictor


class JevPredictor(ChatPredictor):
    """The gateway must accept the same label contract as ChatPredictor."""
