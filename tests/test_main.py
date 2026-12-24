"""Runs the whole Actor locally with a fake LLM and checks what gets charged."""

import asyncio
import json

from src.main import make_llm, run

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
    def generate_json(self, prompt, deadline=None):
        return "garbage" if "Other Place" in prompt else json.dumps(ANSWER)


def read_items(folder):
    return [json.loads(p.read_text()) for p in sorted(folder.glob("0*.json"))]


def test_actor_charges_only_successful_reports_and_keeps_stats_for_failed_ones(tmp_path, monkeypatch):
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
    assert [i["name"] for i in items] == ["Demo Cafe", "Other Place"]
    assert [i["aiAnalysis"] for i in items] == ["complete", "unavailable"]  # failed AI: free stats-only item
    assert items[1]["reviewCount"] == 1 and items[1]["topComplaints"] == []
    log = read_items(tmp_path / "datasets" / "charging-log")
    assert sum(c["charged_count"] for c in log if c["event_name"] == "report") == 1
    # The SDK logs a synthetic apify-default-dataset-item event per item; Apify bills it only if the
    # pricing has that event, and ours doesn't (checked below), so the free item costs nothing.
    assert {c["event_name"] for c in log} - {"apify-default-dataset-item"} == {"report"}
    assert (kvs / "REPORT").read_text().startswith("# Demo Cafe")


def test_pricing_has_no_per_item_event():
    pricing = json.loads(open(".actor/pay_per_event.json").read())
    assert set(pricing) == {"report"}  # a per-item event would bill the free stats-only items



class SpyClient:
    def __init__(self, api_key=None, log=None):
        self.api_key = api_key


def test_own_gemini_key_is_used(monkeypatch):
    monkeypatch.setattr("src.main.GeminiClient", SpyClient)
    assert make_llm({"geminiApiKey": "  user-key  "}).api_key == "user-key"


def test_default_key_when_none_given(monkeypatch):
    monkeypatch.setattr("src.main.GeminiClient", SpyClient)
    assert make_llm({}).api_key is None
    assert make_llm({"geminiApiKey": "   "}).api_key is None


def test_free_plan_limit():
    from src.main import FREE_PLAN_MAX_REPORTS, free_plan_limit

    assert free_plan_limit({}, is_paying=False) == FREE_PLAN_MAX_REPORTS
    assert free_plan_limit({}, is_paying=True) is None
    assert free_plan_limit({"geminiApiKey": "k"}, is_paying=False) is None
