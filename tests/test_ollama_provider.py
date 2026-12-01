import sys
from types import SimpleNamespace

import pytest

from llm.llm_provider import OllamaProvider, _ollama_response_text


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("  Hello world  ", "Hello world"),
        (("Hello ", "world"), "Hello world"),
        (["Hello ", "world"], "Hello world"),
        (None, ""),
    ],
)
def test_ollama_response_text_normalizes_content(content, expected):
    assert _ollama_response_text({"message": {"content": content}}) == expected


def test_ollama_sdk_provider_accepts_tuple_content():
    class Client:
        def chat(self, **kwargs):
            return {"message": {"content": ("Cloud ", "computing")}}

    provider = OllamaProvider.__new__(OllamaProvider)
    provider._sdk = Client()
    provider._use_sdk = True
    provider.model = "test-model"

    assert provider.generate("What is cloud computing?") == "Cloud computing"


def test_ollama_sdk_uses_default_module_client(monkeypatch):
    sdk = SimpleNamespace(chat=lambda **kwargs: {"message": {"content": "Ready"}})
    monkeypatch.setitem(sys.modules, "ollama", sdk)

    provider = OllamaProvider(model="test-model")

    assert provider._sdk is sdk
    assert provider.generate("Check") == "Ready"


def test_ollama_http_fallback_keeps_five_minute_timeout():
    captured = {}

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"message": {"content": "Ready"}}

    class Requests:
        def post(self, url, json, timeout):
            captured.update(url=url, payload=json, timeout=timeout)
            return Response()

    provider = OllamaProvider.__new__(OllamaProvider)
    provider.model = "test-model"
    provider.base_url = "http://localhost:11434"
    provider._use_sdk = False
    provider._requests = Requests()

    assert provider.generate("Check") == "Ready"
    assert captured["timeout"] == 300
    assert captured["payload"]["options"] == {"temperature": 0.1}


def test_ollama_response_text_rejects_non_text_segments():
    with pytest.raises(TypeError, match="Ollama response content must be text"):
        _ollama_response_text({"message": {"content": ({"image": "not text"},)}})
