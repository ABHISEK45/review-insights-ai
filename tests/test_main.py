"""Runs the whole Actor locally with a fake LLM and checks what gets charged."""

import asyncio
import json

from src.main import run

ANSWER = {
    "summary": "Slow service hurts an otherwise liked cafe.",
    "sentiment": "mixed",
    "topComplaints": [{"theme": "Slow service", "description": "Long waits", "severity": "high", "reviewIds": ["id1"]}],
    "topPraises": [],
    "urgentIssues": [],
    "suggestedActions": ["Add staff at peak hours"],
    "replyDrafts": [],
}


class FakeLlm:
    def generate_json(self, prompt):
        return "garbage" if "Other Place" in prompt else json.dumps(ANSWER)


def read_items(folder):
    return [json.loads(p.read_text()) for p in sorted(folder.glob("0*.json"))]


def test_actor_charges_only_successful_reports(tmp_path, monkeypatch):
    kvs = tmp_path / "key_value_stores" / "default"
    kvs.mkdir(parents=True)
    (kvs / "INPUT.json").write_text(json.dumps({"reviews": [
        {"placeId": "p1", "title": "Demo Cafe", "reviewId": "id1", "stars": 1, "text": "Coffee was cold."},
        {"placeId": "p2", "title": "Other Place", "reviewId": "x1", "stars": 4, "text": "Good"},
    ]}))
    monkeypatch.setenv("APIFY_LOCAL_STORAGE_DIR", str(tmp_path))
    monkeypatch.setenv("ACTOR_TEST_PAY_PER_EVENT", "true")
    monkeypatch.setenv("ACTOR_USE_CHARGING_LOG_DATASET", "true")

    try:
        asyncio.run(run(llm=FakeLlm()))
    except SystemExit as exit_:  # the SDK exits the process when the Actor finishes
        assert exit_.code in (0, None)

    items = read_items(tmp_path / "datasets" / "default")
    assert [i["name"] for i in items] == ["Demo Cafe"]
    charges = [c for c in read_items(tmp_path / "datasets" / "charging-log") if c["event_name"] == "report"]
    assert sum(c["charged_count"] for c in charges) == 1
    assert (kvs / "REPORT").read_text().startswith("# Demo Cafe")


def test_own_gemini_key_is_used(tmp_path, monkeypatch):
    kvs = tmp_path / "key_value_stores" / "default"
    kvs.mkdir(parents=True)
    (kvs / "INPUT.json").write_text(json.dumps({
        "geminiApiKey": "  user-key  ",
        "reviews": [{"placeId": "p1", "title": "Demo Cafe", "reviewId": "id1", "stars": 1, "text": "Coffee was cold."}],
    }))
    monkeypatch.setenv("APIFY_LOCAL_STORAGE_DIR", str(tmp_path))
    seen = {}

    class SpyClient(FakeLlm):
        def __init__(self, api_key=None, log=None):
            seen["key"] = api_key

    monkeypatch.setattr("src.main.GeminiClient", SpyClient)
    try:
        asyncio.run(run())
    except SystemExit as exit_:
        assert exit_.code in (0, None)
    assert seen["key"] == "user-key"
