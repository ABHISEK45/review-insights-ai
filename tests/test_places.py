import asyncio

import pytest

import src.main as main
from src.main import InputError, load_records, maps_scraper_input

DEMO = [{"placeId": "demo-cafe", "text": "Nice", "stars": 5}]


def test_urls_and_place_ids_are_split():
    run_input = maps_scraper_input(
        ["https://maps.app.goo.gl/abc", " ChIJbxPrejgZDTkRYVbL3QZyRSs ", ""], 150
    )
    assert run_input["startUrls"] == [{"url": "https://maps.app.goo.gl/abc"}]
    assert run_input["placeIds"] == ["ChIJbxPrejgZDTkRYVbL3QZyRSs"]
    assert run_input["maxReviews"] == 150
    assert run_input["personalData"] is False


def test_no_places_gives_no_scraper_input():
    assert maps_scraper_input(["", "  "], 100) == {}


def test_bad_place_is_rejected():
    with pytest.raises(InputError):
        maps_scraper_input(["Punjab Grill Gurugram"], 100)


def _fake_sources(monkeypatch):
    async def fake_scrape(actor_input, records):
        if actor_input.get("googleMapsPlaces"):
            records.append({"placeId": "scraped", "text": "From Maps"})

    async def fake_read(dataset_id, records):
        records.append({"placeId": "dataset", "text": "From dataset"})

    monkeypatch.setattr(main, "scrape_places", fake_scrape)
    monkeypatch.setattr(main, "read_dataset", fake_read)


def test_pasted_reviews_ignored_when_places_given(monkeypatch):
    _fake_sources(monkeypatch)
    records = asyncio.run(load_records({"googleMapsPlaces": ["https://x"], "reviews": DEMO}))
    assert [r["placeId"] for r in records] == ["scraped"]


def test_pasted_reviews_ignored_when_dataset_given(monkeypatch):
    _fake_sources(monkeypatch)
    records = asyncio.run(load_records({"datasetId": "abc", "reviews": DEMO}))
    assert [r["placeId"] for r in records] == ["dataset"]


def test_pasted_reviews_used_alone(monkeypatch):
    _fake_sources(monkeypatch)
    records = asyncio.run(load_records({"reviews": DEMO}))
    assert [r["placeId"] for r in records] == ["demo-cafe"]
