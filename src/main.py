"""Apify Actor entry point."""

from __future__ import annotations

import asyncio
import re
import urllib.error
import urllib.request
from decimal import Decimal

from apify import Actor

from src.analyzer import AnalysisError, GeminiClient, LlmClient, analyze_group, stats_only_report, to_markdown
from src.normalize import normalize_all

REPORT_EVENT = "report"
MAX_REVIEWS_CAP = 1000
MAX_INPUT_RECORDS = 50_000  # more than this does not fit in the Actor's 512 MB of memory
MAPS_SCRAPER = "compass/Google-Maps-Reviews-Scraper"
MAPS_PRICE_PER_REVIEW = Decimal("0.0006")
DEFAULT_REVIEWS_PER_PLACE = 200
FREE_PLAN_MAX_REPORTS = 3


SHORT_LINK_HOSTS = ("https://maps.app.goo.gl/", "https://goo.gl/maps/", "http://maps.app.goo.gl/")


class InputError(Exception):
    """The input cannot be used; the message is shown to the user."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def expand_short_link(url: str, opener=None) -> str:
    """Turn a maps.app.goo.gl share link into the full Google Maps link it points to."""
    if not url.startswith(SHORT_LINK_HOSTS):
        return url
    opener = opener or urllib.request.build_opener(_NoRedirect)
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        opener.open(request, timeout=20)
    except urllib.error.HTTPError as error:
        location = error.headers.get("Location")
        if error.code in (301, 302, 303, 307, 308) and location:
            return location
    except OSError:
        pass
    raise InputError(f"Could not open the short link {url}. Paste the full google.com/maps link instead.")


def maps_scraper_input(places: list[str], reviews_per_place: int) -> dict:
    """Split the user's places into Google Maps URLs and place IDs for the scraper."""
    urls, place_ids = [], []
    for place in places:
        place = (place or "").strip()
        if not place:
            continue
        if place.startswith(("ChIJ", "GhIJ")) and " " not in place:
            place_ids.append(place)
        elif place.startswith(("http://", "https://")):
            urls.append({"url": place})
        else:
            raise InputError(f"Not a Google Maps link or place ID: {place}")
    if not urls and not place_ids:
        return {}
    run_input: dict = {
        "maxReviews": reviews_per_place,
        "reviewsSort": "newest",
        "reviewsOrigin": "google",
        "personalData": False,
    }
    if urls:
        run_input["startUrls"] = urls
    if place_ids:
        run_input["placeIds"] = place_ids
    return run_input


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", (text or "").lower()))


def keep_best_matches(records: list[dict]) -> list[dict]:
    """A search link can return several places; keep only the one the search was for.

    The place whose name shares the most words with the search wins; ties go to the place
    with more Google reviews. Reviews that did not come from a search are kept as they are.
    """
    by_search: dict[str, dict[str, list[dict]]] = {}
    for record in records:
        search = record.get("searchString")
        if search:
            by_search.setdefault(search, {}).setdefault(record.get("placeId") or "", []).append(record)

    dropped: set[tuple[str, str]] = set()
    for search, places in by_search.items():
        if len(places) < 2:
            continue
        query = _words(search.replace("+", " "))

        def score(place_id: str) -> tuple[int, int]:
            first = places[place_id][0]
            return len(query & _words(first.get("title", ""))), int(first.get("reviewsCount") or 0)

        best = max(places, key=score)
        for place_id in places:
            if place_id != best:
                dropped.add((search, place_id))
        Actor.log.info(f"Search link '{search}' matched {len(places)} places; keeping {places[best][0].get('title')}")
    return [r for r in records if (r.get("searchString"), r.get("placeId") or "") not in dropped]


async def read_dataset(dataset_id: str, records: list[dict]) -> None:
    dataset = await Actor.open_dataset(id=dataset_id, force_cloud=Actor.is_at_home())
    count = 0
    async for item in dataset.iterate_items(limit=MAX_INPUT_RECORDS, clean=True):
        records.append(dict(item))
        count += 1
    if count >= MAX_INPUT_RECORDS:
        Actor.log.warning(f"The dataset is large: using its first {MAX_INPUT_RECORDS:,} reviews.")


async def scrape_places(actor_input: dict, records: list[dict]) -> None:
    places = list(actor_input.get("googleMapsPlaces") or [])[: int(actor_input.get("maxGroups") or 50)]
    per_place = max(10, min(int(actor_input.get("reviewsPerPlace") or DEFAULT_REVIEWS_PER_PLACE), 2000))
    run_input = maps_scraper_input(places, per_place)
    if not run_input:
        return
    for item in run_input.get("startUrls", []):
        item["url"] = await asyncio.to_thread(expand_short_link, item["url"])
    count = len(run_input.get("startUrls", [])) + len(run_input.get("placeIds", []))
    await Actor.set_status_message(f"Fetching up to {per_place} reviews for {count} place(s) from Google Maps")
    # Cap the scraper's charge at what the requested reviews can cost, plus the start fee.
    # Search links can return a few extra places, so they get room for three places each.
    searches = sum("/maps/search/" in u["url"] and "query_place_id" not in u["url"]
                   for u in run_input.get("startUrls", []))
    budget = MAPS_PRICE_PER_REVIEW * per_place * (count + 2 * searches) + Decimal("0.01")
    try:
        run = await Actor.call(MAPS_SCRAPER, run_input, max_total_charge_usd=budget)
    except Exception as error:  # noqa: BLE001 - shown to the user
        raise InputError(f"Could not fetch the Google Maps reviews: {error}") from error
    status = getattr(run.status, "value", run.status)
    if status != "SUCCEEDED":
        raise InputError(f"Fetching Google Maps reviews ended with status {status}.")
    scraped: list[dict] = []
    await read_dataset(run.default_dataset_id, scraped)
    scraped = keep_best_matches(scraped)
    records.extend(scraped)
    fetched = len(scraped)
    Actor.log.info(f"Fetched {fetched} review(s) from Google Maps")
    if not fetched:
        raise InputError(
            "Google Maps returned no reviews. Check that each link opens a single business page "
            "(not a search or area) and that the business has reviews."
        )


async def load_records(actor_input: dict) -> list[dict]:
    records: list[dict] = []
    await scrape_places(actor_input, records)
    dataset_id = (actor_input.get("datasetId") or "").strip()
    if dataset_id:
        await read_dataset(dataset_id, records)
    # Pasted reviews (the demo prefill included) are used only when no other source was given.
    if not actor_input.get("googleMapsPlaces") and not dataset_id:
        records.extend(actor_input.get("reviews") or [])
    return records


def make_llm(actor_input: dict) -> LlmClient:
    """Use the customer's own Gemini key if they gave one, otherwise ours."""
    own_key = (actor_input.get("geminiApiKey") or "").strip()
    if own_key:
        Actor.log.info("Using the Gemini API key from the input")
    return GeminiClient(api_key=own_key or None, log=Actor.log.warning)


def free_plan_limit(actor_input: dict, is_paying: bool) -> int | None:
    """Users on Apify's free plan bring no revenue, so without their own key they get a few reports per run."""
    if is_paying or (actor_input.get("geminiApiKey") or "").strip():
        return None
    return FREE_PLAN_MAX_REPORTS


async def run(llm: LlmClient | None = None) -> None:
    async with Actor:
        actor_input = await Actor.get_input() or {}
        limit = free_plan_limit(actor_input, Actor.configuration.user_is_paying) if Actor.is_at_home() else None
        requested = int(actor_input.get("maxGroups") or 50)
        if limit is not None and requested > limit:
            actor_input["maxGroups"] = limit
            Actor.log.warning(
                f"Apify free plan: up to {limit} reports per run. Upgrade your Apify plan "
                "or add your own Gemini API key to analyse more businesses in one run."
            )
        try:
            records = await load_records(actor_input)
        except InputError as error:
            await Actor.fail(status_message=str(error))
            return
        if not records:
            await Actor.fail(
                status_message="No reviews found. Add Google Maps places, pick a dataset or paste reviews."
            )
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
                # Save the numbers anyway, free: the dataset is never empty and nobody pays for it.
                failed += 1
                Actor.log.warning(f"AI analysis failed for {group_key}: {error}. Saved a free stats-only report.")
                report = stats_only_report(group_key, reviews)
                await Actor.push_data(report)  # no charged event
                markdown_parts.append(to_markdown(report))
                continue

            result = await Actor.push_data(report, charged_event_name=REPORT_EVENT)
            markdown_parts.append(to_markdown(report))
            done += 1
            if result is not None and result.event_charge_limit_reached:
                Actor.log.info("Maximum charge for this run reached, stopping.")
                break

        if markdown_parts:
            await store.set_value("REPORT", "\n---\n\n".join(markdown_parts), content_type="text/markdown")
        message = f"Done: {done} report(s)"
        if failed:
            message += f", {failed} stats-only (AI unavailable, not charged)"
        if limit is not None and len(groups) > limit:
            message += f" (free plan limit: {limit} businesses per run)"
        if failed:
            message += ". Run again later for the full reports, or add your own Gemini key"
        await Actor.set_status_message(message, is_terminal=True)
