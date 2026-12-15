"""Apify Actor entry point."""

from __future__ import annotations

import asyncio

from apify import Actor

from src.analyzer import AnalysisError, GeminiClient, LlmClient, analyze_group, to_markdown
from src.normalize import normalize_all

REPORT_EVENT = "report"
MAX_REVIEWS_CAP = 1000
MAX_INPUT_RECORDS = 200_000


async def load_records(actor_input: dict) -> list[dict]:
    records: list[dict] = list(actor_input.get("reviews") or [])
    dataset_id = (actor_input.get("datasetId") or "").strip()
    if dataset_id:
        dataset = await Actor.open_dataset(id=dataset_id, force_cloud=Actor.is_at_home())
        async for item in dataset.iterate_items(limit=MAX_INPUT_RECORDS, clean=True):
            records.append(dict(item))
    return records


def make_llm(actor_input: dict) -> LlmClient:
    """Use the customer's own Gemini key if they gave one, otherwise ours."""
    own_key = (actor_input.get("geminiApiKey") or "").strip()
    if own_key:
        Actor.log.info("Using the Gemini API key from the input")
    return GeminiClient(api_key=own_key or None, log=Actor.log.warning)


async def run(llm: LlmClient | None = None) -> None:
    async with Actor:
        actor_input = await Actor.get_input() or {}
        records = await load_records(actor_input)
        if not records:
            await Actor.fail(status_message="No reviews found. Give a datasetId or a reviews array.")
            return

        groups = normalize_all(records, actor_input.get("fieldMapping") or {})
        if not groups:
            await Actor.fail(status_message="Could not find review text or ratings in the input records.")
            return

        max_reviews = max(20, min(int(actor_input.get("maxReviewsPerGroup") or 300), MAX_REVIEWS_CAP))
        max_groups = int(actor_input.get("maxGroups") or 50)
        llm = llm or make_llm(actor_input)
        Actor.log.info(f"Loaded {len(records)} records in {len(groups)} group(s)")

        store = await Actor.open_key_value_store()
        markdown_parts: list[str] = []
        done = failed = 0
        ordered = sorted(groups.items(), key=lambda item: len(item[1]), reverse=True)[:max_groups]

        for group_key, reviews in ordered:
            await Actor.set_status_message(f"Analysing {reviews[0].group_name} ({done + failed + 1}/{len(ordered)})")
            try:
                report = await asyncio.to_thread(
                    analyze_group,
                    group_key,
                    reviews,
                    llm,
                    max_reviews=max_reviews,
                    language=actor_input.get("reportLanguage") or "English",
                    reply_drafts=int(actor_input.get("replyDrafts", 3)),
                    business_context=actor_input.get("businessContext") or "",
                )
            except AnalysisError as error:
                failed += 1
                Actor.log.warning(f"Skipped {group_key}: {error} (not charged)")
                continue

            result = await Actor.push_data(report, charged_event_name=REPORT_EVENT)
            markdown_parts.append(to_markdown(report))
            done += 1
            if result is not None and result.event_charge_limit_reached:
                Actor.log.info("Maximum charge for this run reached, stopping.")
                break

        if markdown_parts:
            await store.set_value("REPORT", "\n---\n\n".join(markdown_parts), content_type="text/markdown")
        await Actor.set_status_message(f"Done: {done} report(s), {failed} skipped", is_terminal=True)
