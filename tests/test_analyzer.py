import json
from datetime import datetime, timedelta, timezone

import pytest

from src.analyzer import AnalysisError, _excerpt, analyze_group, build_prompt, to_markdown
from src.normalize import Review

NOW = datetime(2026, 12, 1, tzinfo=timezone.utc)


def make(i, rating, text, days_ago=0, replied=False):
    return Review(f"id{i}", "place1", "Demo Cafe", text, rating, NOW - timedelta(days=days_ago), replied)


REVIEWS = [
    make(1, 1, "Waited 40 minutes and the coffee was cold.", 1),
    make(2, 2, "Slow service, staff ignored us.", 2),
    make(3, 5, "Lovely croissants and friendly staff.", 3),
    make(4, 1, "Found a hair in my food. Disgusting.", 4),
]

GOOD_ANSWER = {
    "summary": "Customers like the food but complain about slow service.",
    "sentiment": "mixed",
    "topComplaints": [
        {"theme": "Slow service", "description": "Long waits", "severity": "high", "reviewIds": ["id1", "id2", "id2"]},
        {"theme": "Invented theme", "description": "x", "severity": "low", "reviewIds": ["fake99"]},
    ],
    "topPraises": [{"theme": "Pastries", "description": "Good croissants", "severity": "low", "reviewIds": ["id3"]}],
    "urgentIssues": [{"issue": "Hygiene: hair in food", "reviewIds": ["id4"]}, {"issue": "made up", "reviewIds": []}],
    "suggestedActions": ["Add a second barista at peak hours", "  "],
    "replyDrafts": [
        {"reviewId": "id1", "reply": "Sorry about the wait."},
        {"reviewId": "id3", "reply": "Not a target, should be dropped."},
    ],
}


class FakeLlm:
    def __init__(self, answers):
        self.answers = list(answers)
        self.prompts = []

    def generate_json(self, prompt, deadline=None):
        self.prompts.append(prompt)
        return self.answers.pop(0)


def test_report_uses_real_quotes_and_drops_invented_ids():
    llm = FakeLlm([json.dumps(GOOD_ANSWER)])
    report = analyze_group("place1", REVIEWS, llm, reply_drafts=2)

    assert report["name"] == "Demo Cafe"
    assert report["reviewCount"] == 4
    assert report["reviewsAnalysed"] == 4
    complaints = report["topComplaints"]
    assert [c["theme"] for c in complaints] == ["Slow service"]  # invented theme dropped
    assert complaints[0]["mentions"] == 2  # duplicate id counted once
    assert complaints[0]["examples"][0]["quote"] == "Waited 40 minutes and the coffee was cold."
    assert complaints[0]["severity"] == "high"
    assert "severity" not in report["topPraises"][0]
    assert report["urgentIssues"][0]["examples"][0]["reviewId"] == "id4"
    assert len(report["urgentIssues"]) == 1
    assert report["suggestedActions"] == ["Add a second barista at peak hours"]
    assert [d["reviewId"] for d in report["replyDrafts"]] == ["id1"]


def test_retries_once_then_succeeds():
    llm = FakeLlm(["not json", json.dumps(GOOD_ANSWER)])
    report = analyze_group("place1", REVIEWS, llm)
    assert report["sentiment"] == "mixed"
    assert len(llm.prompts) == 2


def test_fails_after_two_bad_answers():
    llm = FakeLlm(["{}", "{\"summary\": 1}"])
    with pytest.raises(AnalysisError):
        analyze_group("place1", REVIEWS, llm)


def test_no_text_raises():
    with pytest.raises(AnalysisError):
        analyze_group("g", [Review("x", "g", "Shop", "", 3.0, None, False)], FakeLlm([]))


def test_prompt_contains_targets_language_and_truncated_text():
    long_review = make(9, 1, "word " * 500, 0)
    prompt = build_prompt("Demo Cafe", {"reviewCount": 1}, [long_review], [long_review], "Hindi", "")
    assert "id9" in prompt
    assert "Write all text in Hindi" in prompt
    assert "not given" in prompt
    assert len(prompt) < 4000


def test_markdown_has_sections():
    report = analyze_group("place1", REVIEWS, FakeLlm([json.dumps(GOOD_ANSWER)]), reply_drafts=2)
    text = to_markdown(report)
    assert text.startswith("# Demo Cafe")
    assert "## Top complaints" in text
    assert "of 4 analysed reviews)" in text  # mention counts say what they are out of
    assert "## Urgent issues" in text
    assert "Sorry about the wait." in text


class BrokenLlm:
    def generate_json(self, prompt, deadline=None):
        raise RuntimeError("503 UNAVAILABLE")


def test_api_failure_becomes_analysis_error():
    with pytest.raises(AnalysisError, match="LLM request failed"):
        analyze_group("place1", REVIEWS, BrokenLlm())


def test_examples_prefer_llm_choice_and_matching_rating():
    answer = dict(GOOD_ANSWER)
    answer["topComplaints"] = [{
        "theme": "Slow service", "description": "Long waits", "severity": "high",
        "reviewIds": ["id3", "id1", "id2"], "exampleIds": ["id2"],
    }]
    answer["topPraises"] = [{
        "theme": "Pastries", "description": "Good croissants", "severity": "low",
        "reviewIds": ["id1", "id3"], "exampleIds": [],
    }]
    report = analyze_group("place1", REVIEWS, FakeLlm([json.dumps(answer)]))
    complaint = report["topComplaints"][0]
    assert [e["reviewId"] for e in complaint["examples"]] == ["id2", "id1"]  # chosen first, 5-star id3 skipped
    assert complaint["mentions"] == 3
    assert [e["reviewId"] for e in report["topPraises"][0]["examples"]] == ["id3"]  # 1-star id1 skipped


def test_theme_without_fitting_example_is_dropped():
    answer = dict(GOOD_ANSWER)
    answer["topPraises"] = [{"theme": "Odd", "description": "x", "severity": "low", "reviewIds": ["id1"]}]
    report = analyze_group("place1", REVIEWS, FakeLlm([json.dumps(answer)]))
    assert report["topPraises"] == []


LONG = ("We came for a birthday dinner and the starters were lovely and the staff were kind. "
        "Later in the evening we saw a cockroach on our table near the bread basket which was shocking. "
        "The manager apologised but did not take it off the bill. The desserts were fine though and "
        "the music was nice enough for a weekday.")


def test_excerpt_centres_on_real_phrase():
    quote = _excerpt(LONG, "saw a cockroach on our table")
    assert "cockroach on our table" in quote
    assert quote.startswith("…") and len(quote) <= 222


def test_excerpt_ignores_invented_phrase_and_short_text():
    assert _excerpt(LONG, "the food was poisoned").startswith("We came for a birthday")
    assert _excerpt("Short review.", "anything") == "Short review."


def test_urgent_issue_quote_shows_the_phrase():
    reviews = REVIEWS + [make(7, 1, LONG, 1)]
    answer = dict(GOOD_ANSWER)
    answer["urgentIssues"] = [{"issue": "Pests", "reviewIds": ["id7"],
                               "phrases": [{"reviewId": "id7", "phrase": "saw a cockroach on our table"}]}]
    report = analyze_group("place1", reviews, FakeLlm([json.dumps(answer)]))
    assert "cockroach" in report["urgentIssues"][0]["examples"][0]["quote"]


def test_review_with_real_copied_phrase_beats_model_pick():
    # Seen live: the model picked the wrong review for an urgent issue, but its copied
    # phrase pointed at the right one.
    answer = dict(GOOD_ANSWER)
    answer["urgentIssues"] = [{
        "issue": "Hygiene: hair in food", "reviewIds": ["id1", "id4"], "exampleIds": ["id1"],
        "phrases": [{"reviewId": "id4", "phrase": "Found a hair in my food"}],
    }]
    report = analyze_group("place1", REVIEWS, FakeLlm([json.dumps(answer)]))
    assert report["urgentIssues"][0]["examples"][0]["reviewId"] == "id4"


def test_phrase_not_in_review_gives_no_priority():
    answer = dict(GOOD_ANSWER)
    answer["urgentIssues"] = [{
        "issue": "Hygiene", "reviewIds": ["id4", "id1"], "exampleIds": ["id4"],
        "phrases": [{"reviewId": "id1", "phrase": "cockroach on the table"}],  # not really in id1
    }]
    report = analyze_group("place1", REVIEWS, FakeLlm([json.dumps(answer)]))
    assert report["urgentIssues"][0]["examples"][0]["reviewId"] == "id4"


def test_stats_only_report_has_numbers_and_no_ai_parts():
    from src.analyzer import stats_only_report

    report = stats_only_report("place1", REVIEWS)
    assert report["aiAnalysis"] == "unavailable"
    assert report["reviewCount"] == 4 and report["averageRating"] == 2.25
    assert report["topComplaints"] == [] and report["replyDrafts"] == []
    assert "not charged" in report["summary"]
    assert to_markdown(report).startswith("# Demo Cafe")


def test_full_report_is_marked_complete():
    report = analyze_group("place1", REVIEWS, FakeLlm([json.dumps(GOOD_ANSWER)]))
    assert report["aiAnalysis"] == "complete"
