"""GeminiClient retry and fallback logic, without calling Google."""

import pytest
from google.genai import errors

from src.analyzer import GeminiClient


def busy():
    return errors.ServerError(503, {"error": {"code": 503, "message": "busy", "status": "UNAVAILABLE"}})


def make_client(monkeypatch, responses, fallbacks="backup-model"):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_MODEL", "main-model")
    monkeypatch.setenv("GEMINI_FALLBACK_MODELS", fallbacks)
    client = GeminiClient()
    client.delays = [0, 0]
    calls = []

    def fake_call(model, prompt):
        calls.append(model)
        result = responses.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    client._call = fake_call
    return client, calls


def test_retries_then_succeeds_on_main_model(monkeypatch):
    client, calls = make_client(monkeypatch, [busy(), "{}"])
    assert client.generate_json("p") == "{}"
    assert calls == ["main-model", "main-model"]


def test_falls_back_when_main_model_stays_busy(monkeypatch):
    client, calls = make_client(monkeypatch, [busy(), busy(), busy(), "ok"])
    assert client.generate_json("p") == "ok"
    assert calls == ["main-model"] * 3 + ["backup-model"]


def test_raises_when_all_models_busy(monkeypatch):
    client, calls = make_client(monkeypatch, [busy()] * 6)
    with pytest.raises(errors.ServerError):
        client.generate_json("p")
    assert len(calls) == 6


def test_non_retryable_error_is_raised_at_once(monkeypatch):
    bad = errors.ClientError(400, {"error": {"code": 400, "message": "bad", "status": "INVALID_ARGUMENT"}})
    client, calls = make_client(monkeypatch, [bad])
    with pytest.raises(errors.ClientError):
        client.generate_json("p")
    assert calls == ["main-model"]
