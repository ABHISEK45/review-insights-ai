"""LLM analysis: build the prompt, validate the answer, and assemble the report."""

from __future__ import annotations

import json
import os
import time
from typing import Literal, Protocol

from pydantic import BaseModel, Field, ValidationError

from src.normalize import Review
from src.stats import compute_stats, pick_reply_targets, sample_reviews

MAX_CHARS_PER_REVIEW = 600
MAX_QUOTE_CHARS = 220
QUOTE_LEAD_CHARS = 60
MAX_EXAMPLES = 3


class ExamplePhrase(BaseModel):
    reviewId: str
    phrase: str


class Theme(BaseModel):
    theme: str
    description: str
    severity: Literal["low", "medium", "high"] = "medium"
    reviewIds: list[str] = Field(default_factory=list)
    exampleIds: list[str] = Field(default_factory=list)
    phrases: list[ExamplePhrase] = Field(default_factory=list)


class UrgentIssue(BaseModel):
    issue: str
    reviewIds: list[str] = Field(default_factory=list)
    exampleIds: list[str] = Field(default_factory=list)
    phrases: list[ExamplePhrase] = Field(default_factory=list)


class ReplyDraft(BaseModel):
    reviewId: str
    reply: str


class LlmAnalysis(BaseModel):
    summary: str
    sentiment: Literal["positive", "mixed", "negative"]
    topComplaints: list[Theme] = Field(default_factory=list, max_length=8)
    topPraises: list[Theme] = Field(default_factory=list, max_length=8)
    urgentIssues: list[UrgentIssue] = Field(default_factory=list)
    suggestedActions: list[str] = Field(default_factory=list, max_length=6)
    replyDrafts: list[ReplyDraft] = Field(default_factory=list)


class LlmClient(Protocol):
    def generate_json(self, prompt: str) -> str: ...


RETRYABLE_CODES = (429, 500, 502, 503, 504)
# Free tier per day: the Flash models allow about 20 requests each, the Flash Lite models about 500.
DEFAULT_FALLBACK_MODELS = "gemini-3.8-flash,gemini-3.5-flash-lite,gemini-3.1-flash-lite"
# Errors where the request is fine but this model can't serve it; the next model may.
MODEL_UNAVAILABLE_CODES = (400, 404)


def _daily_quota_used_up(error: Exception) -> bool:
    text = str(error).lower()
    return "per day" in text or "perday" in text


class GeminiClient:
    """Calls Gemini and asks for JSON that matches LlmAnalysis.

    If the main model is overloaded (429/5xx), it retries briefly and then tries the
    fallback models in GEMINI_FALLBACK_MODELS (comma separated). A model whose daily
    free quota is used up is skipped for the rest of the run."""

    def __init__(self, api_key: str | None = None, model: str | None = None, log=None):
        from google import genai  # imported here so tests don't need the package

        api_key = api_key or os.getenv("GEMINI_API_KEY")
        main_model = model or os.getenv("GEMINI_MODEL")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not set")
        if not main_model:
            raise RuntimeError("GEMINI_MODEL is not set")
        fallbacks = os.getenv("GEMINI_FALLBACK_MODELS", DEFAULT_FALLBACK_MODELS)
        self.models = [main_model] + [m.strip() for m in fallbacks.split(",") if m.strip() and m.strip() != main_model]
        # Each request may take at most 90 seconds.
        self.client = genai.Client(api_key=api_key, http_options={"timeout": 90_000})
        # Low thinking keeps cost down; set GEMINI_THINKING=medium for harder datasets.
        self.thinking = (os.getenv("GEMINI_THINKING") or "low").upper()
        self.log = log or (lambda message: None)
        self.delays = [5]  # one retry per model, then the next model
        self.used_up: set[str] = set()
        self.no_thinking: set[str] = set()  # models that rejected the thinking setting

    def _call(self, model: str, prompt: str) -> str:
        config = {
            "response_mime_type": "application/json",
            "response_schema": LlmAnalysis,
            "temperature": 0.2,
        }
        if model not in self.no_thinking:
            config["thinking_config"] = {"thinking_level": self.thinking}
        response = self.client.models.generate_content(model=model, contents=prompt, config=config)
        return response.text or ""

    def generate_json(self, prompt: str) -> str:
        from google.genai import errors

        last_error: Exception | None = None
        for model in self.models:
            if model in self.used_up:
                continue
            for attempt in range(len(self.delays) + 1):
                try:
                    return self._call(model, prompt)
                except errors.APIError as error:
                    code = getattr(error, "code", None)
                    last_error = error
                    if code == 429 and _daily_quota_used_up(error):
                        self.used_up.add(model)
                        self.log(f"{model} daily quota used up, trying the next model")
                        break
                    if code == 400 and model not in self.no_thinking and "thinking" in str(error).lower():
                        self.no_thinking.add(model)
                        self.log(f"{model} rejected the thinking setting, retrying without it")
                        try:
                            return self._call(model, prompt)
                        except errors.APIError as retry_error:
                            last_error = retry_error
                            code = getattr(retry_error, "code", None)
                            error = retry_error
                    if code in MODEL_UNAVAILABLE_CODES and model != self.models[-1]:
                        self.log(f"{model} can't take this request ({code}), trying the next model")
                        break
                    if code not in RETRYABLE_CODES:
                        raise
                    if code == 504:  # a timeout already cost 90 seconds; don't wait for another
                        self.log(f"{model} timed out, trying the next model")
                        break
                    self.log(f"{model} busy ({code}), attempt {attempt + 1}")
                    if attempt < len(self.delays):
                        time.sleep(self.delays[attempt])
            else:
                self.log(f"{model} still busy, trying the next model")
        raise last_error or RuntimeError("No Gemini model available")


def _review_line(review: Review) -> str:
    stars = f"{review.rating:g}★" if review.rating is not None else "no rating"
    date = review.date.date().isoformat() if review.date else "no date"
    text = " ".join(review.text.split())[:MAX_CHARS_PER_REVIEW]
    return f"[{review.review_id}] {stars} {date}: {text}"


def build_prompt(
    group_name: str,
    stats: dict,
    sample: list[Review],
    reply_targets: list[Review],
    language: str,
    business_context: str,
) -> str:
    lines = "\n".join(_review_line(r) for r in sample)
    targets = ", ".join(r.review_id for r in reply_targets) or "none"
    context = business_context.strip() or "not given"
    return f"""You analyse customer reviews for a business owner. Be specific and practical.

Business: {group_name}
Extra context from the owner: {context}
Stats (computed from all {stats['reviewCount']} reviews; do not recalculate): {json.dumps(stats)}

Rules:
- Base every point only on the reviews below. Do not invent facts.
- For each theme, list in reviewIds the IDs of ALL reviews below that mention it, and in
  exampleIds the 1-3 reviews where this theme is the MAIN point, clearest first.
  An example must be about that exact theme, not a different complaint by the same person.
  In phrases, give for each example ID the exact words (5-15 words, copied character for
  character from that review) that show the theme.
- topComplaints and topPraises: at most 6 each, most frequent first. Merge near-duplicates.
- urgentIssues: only safety, health or hygiene, fraud or billing abuse, legal threats,
  discrimination or staff misconduct, each with reviewIds and exampleIds that describe
  that exact issue. Empty list if none.
- suggestedActions: up to 5 concrete steps the owner can take.
- replyDrafts: write one reply for each of these review IDs: {targets}.
  Replies are polite, short (2-4 sentences), name the specific problem, do not admit
  legal liability, do not promise refunds, and invite the customer to get in touch.
- Write all text in {language}. Keep review IDs exactly as given.

Reviews ({len(sample)} shown, newest first):
{lines}
"""


def _clean_ids(ids: list[str], known: dict[str, Review]) -> list[str]:
    seen: list[str] = []
    for review_id in ids:
        if review_id in known and review_id not in seen:
            seen.append(review_id)
    return seen


def _excerpt(text: str, phrase: str | None) -> str:
    """Return up to MAX_QUOTE_CHARS of the review. If the phrase is really in the review,
    the excerpt is centred on it; otherwise it is the opening of the review."""
    if len(text) <= MAX_QUOTE_CHARS:
        return text
    start = 0
    if phrase:
        found = text.lower().find(" ".join(phrase.split()).lower())
        if found > 0:
            start = max(0, found - QUOTE_LEAD_CHARS)
            space = text.find(" ", start)
            if start > 0 and 0 <= space < found:
                start = space + 1
    end = start + MAX_QUOTE_CHARS
    excerpt = text[start:end].rstrip()
    if end < len(text):
        cut = excerpt.rfind(" ")
        excerpt = (excerpt[:cut] if cut > MAX_QUOTE_CHARS // 2 else excerpt) + "…"
    return ("…" if start > 0 else "") + excerpt


def _quote(review: Review, phrase: str | None = None) -> dict:
    text = " ".join(review.text.split())
    return {"reviewId": review.review_id, "rating": review.rating, "quote": _excerpt(text, phrase)}


def _fits(review: Review, side: str) -> bool:
    """A complaint example should not be a 5-star review, and a praise example not a 1-star one."""
    if review.rating is None:
        return True
    return review.rating <= 3 if side == "negative" else review.rating >= 4


def _phrase_in(review: Review, phrase: str) -> bool:
    words = " ".join(phrase.split()).lower()
    return bool(words) and words in " ".join(review.text.split()).lower()


def _pick_examples(item: "Theme | UrgentIssue", known: dict[str, Review], side: str) -> list[dict]:
    phrases = {p.reviewId: p.phrase for p in item.phrases}
    # A phrase copied word for word from a review is the strongest sign that the review is
    # about this theme, so those reviews come first; the model's own picks come after.
    verified = [i for i, phrase in phrases.items() if i in known and _phrase_in(known[i], phrase)]
    ordered = _clean_ids(verified + item.exampleIds + list(phrases) + item.reviewIds, known)
    good = [i for i in ordered if _fits(known[i], side)]
    return [_quote(known[i], phrases.get(i)) for i in good[:MAX_EXAMPLES]]


def _themes(themes: list[Theme], known: dict[str, Review], side: str = "negative") -> list[dict]:
    with_severity = side == "negative"
    result = []
    for theme in themes:
        ids = _clean_ids(theme.reviewIds + theme.exampleIds, known)
        examples = _pick_examples(theme, known, side)
        if not ids or not examples:  # a theme with no real, fitting review behind it is dropped
            continue
        item = {"theme": theme.theme, "description": theme.description}
        if with_severity:
            item["severity"] = theme.severity
        item["mentions"] = len(ids)
        item["examples"] = examples
        result.append(item)
    return sorted(result, key=lambda t: t["mentions"], reverse=True)


class AnalysisError(Exception):
    pass


def parse_analysis(raw: str) -> LlmAnalysis:
    try:
        return LlmAnalysis.model_validate_json(raw)
    except ValidationError as error:
        raise AnalysisError(f"LLM returned invalid JSON: {error.error_count()} errors") from error


def analyze_group(
    group_key: str,
    reviews: list[Review],
    llm: LlmClient,
    *,
    max_reviews: int = 300,
    language: str = "English",
    reply_drafts: int = 3,
    business_context: str = "",
) -> dict:
    """Build the full report for one business. Raises AnalysisError if the LLM fails twice."""
    stats = compute_stats(reviews)
    sample = sample_reviews(reviews, max_reviews)
    if not sample:
        raise AnalysisError("No reviews with text to analyse")
    reply_targets = pick_reply_targets(sample, reply_drafts)
    group_name = reviews[0].group_name
    prompt = build_prompt(group_name, stats, sample, reply_targets, language, business_context)

    last_error: Exception | None = None
    for _ in range(2):
        try:
            raw = llm.generate_json(prompt)
        except Exception as error:  # API or network failure: skip this business, don't crash the run
            raise AnalysisError(f"LLM request failed: {error}") from error
        try:
            analysis = parse_analysis(raw)
            break
        except AnalysisError as error:
            last_error = error
    else:
        raise AnalysisError(str(last_error))

    known = {r.review_id: r for r in sample}
    target_ids = {r.review_id for r in reply_targets}
    replies = []
    for draft in analysis.replyDrafts:
        if draft.reviewId in target_ids and draft.reviewId not in {d["reviewId"] for d in replies}:
            replies.append({**_quote(known[draft.reviewId]), "draftReply": draft.reply.strip()})

    urgent = []
    for issue in analysis.urgentIssues:
        examples = _pick_examples(issue, known, "negative")
        if examples:
            urgent.append({"issue": issue.issue, "examples": examples})

    return {
        "groupKey": group_key,
        "name": group_name,
        **stats,
        "reviewsAnalysed": len(sample),
        "summary": analysis.summary.strip(),
        "sentiment": analysis.sentiment,
        "topComplaints": _themes(analysis.topComplaints, known, "negative"),
        "topPraises": _themes(analysis.topPraises, known, "positive"),
        "urgentIssues": urgent,
        "suggestedActions": [a.strip() for a in analysis.suggestedActions if a.strip()],
        "replyDrafts": replies,
    }


def to_markdown(report: dict) -> str:
    """A readable version of one report for the key-value store."""
    lines = [f"# {report['name']}", ""]
    avg = report.get("averageRating")
    lines.append(
        f"**{report['reviewCount']} reviews** · average {avg if avg is not None else 'n/a'} · "
        f"trend: {report.get('trend') or 'n/a'} · owner reply rate: "
        f"{round((report.get('ownerReplyRate') or 0) * 100)}%"
    )
    lines += ["", report["summary"], ""]
    for title, key in (("Top complaints", "topComplaints"), ("What customers like", "topPraises")):
        if report[key]:
            lines.append(f"## {title}")
            for theme in report[key]:
                lines.append(f"- **{theme['theme']}** ({theme['mentions']} reviews): {theme['description']}")
            lines.append("")
    if report["urgentIssues"]:
        lines.append("## Urgent issues")
        lines += [f"- {issue['issue']}" for issue in report["urgentIssues"]]
        lines.append("")
    if report["suggestedActions"]:
        lines.append("## Suggested actions")
        lines += [f"{n}. {a}" for n, a in enumerate(report["suggestedActions"], 1)]
        lines.append("")
    if report["replyDrafts"]:
        lines.append("## Draft replies")
        for draft in report["replyDrafts"]:
            lines += [f"> {draft['quote']}", "", draft["draftReply"], ""]
    return "\n".join(lines).rstrip() + "\n"
