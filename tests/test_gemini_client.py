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
    client.delays = [0]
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
    client, calls = make_client(monkeypatch, [busy(), busy(), "ok"])
    assert client.generate_json("p") == "ok"
    assert calls == ["main-model"] * 2 + ["backup-model"]


def test_raises_when_all_models_busy(monkeypatch):
    client, calls = make_client(monkeypatch, [busy()] * 4)
    with pytest.raises(errors.ServerError):
        client.generate_json("p")
    assert len(calls) == 4


def test_auth_error_is_raised_at_once(monkeypatch):
    bad = errors.ClientError(403, {"error": {"code": 403, "message": "denied", "status": "PERMISSION_DENIED"}})
    client, calls = make_client(monkeypatch, [bad])
    with pytest.raises(errors.ClientError):
        client.generate_json("p")
    assert calls == ["main-model"]


def test_unknown_model_moves_to_next(monkeypatch):
    missing = errors.ClientError(404, {"error": {"code": 404, "message": "not found", "status": "NOT_FOUND"}})
    client, calls = make_client(monkeypatch, [missing, "ok"])
    assert client.generate_json("p") == "ok"
    assert calls == ["main-model", "backup-model"]


def test_daily_quota_skips_model_for_rest_of_run(monkeypatch):
    daily = errors.ClientError(429, {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED",
                                               "message": "Quota exceeded: requests per day limit"}})
    client, calls = make_client(monkeypatch, [daily, "first", "second"])
    assert client.generate_json("p") == "first"
    assert client.generate_json("p") == "second"
    assert calls == ["main-model", "backup-model", "backup-model"]


def test_thinking_rejection_retries_without_it(monkeypatch):
    bad = errors.ClientError(400, {"error": {"code": 400, "status": "INVALID_ARGUMENT",
                                             "message": "thinking_level is not supported"}})
    client, calls = make_client(monkeypatch, [bad, "ok"])
    assert client.generate_json("p") == "ok"
    assert calls == ["main-model", "main-model"]
    assert "main-model" in client.no_thinking


def test_timeout_moves_to_next_model_without_retry(monkeypatch):
    timeout = errors.ServerError(504, {"error": {"code": 504, "message": "deadline", "status": "DEADLINE_EXCEEDED"}})
    client, calls = make_client(monkeypatch, [timeout, "ok"])
    assert client.generate_json("p") == "ok"
    assert calls == ["main-model", "backup-model"]
