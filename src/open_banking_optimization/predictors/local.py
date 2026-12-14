"""Local OpenAI-compatible chat inference."""

from ipaddress import ip_address

from .llm import ChatPredictor


class LocalPredictor(ChatPredictor):
    def __init__(self, client, model, **kwargs):
        host = client.base_url.host
        if host != "localhost" and not ip_address(host).is_loopback:
            raise ValueError("B09 requires a loopback endpoint")
        super().__init__(client, model, **kwargs)
