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


class _FakeOpener:
    def __init__(self, code, location):
        self.code, self.location = code, location

    def open(self, request, timeout=None):
        import urllib.error
        from email.message import Message

        headers = Message()
        if self.location:
            headers["Location"] = self.location
        raise urllib.error.HTTPError(request.full_url, self.code, "redirect", headers, None)


def test_short_link_is_expanded():
    full = "https://www.google.com/maps/place/Doolally/@18.5,73.9,17z"
    assert main.expand_short_link("https://maps.app.goo.gl/abc", _FakeOpener(302, full)) == full


def test_full_link_is_left_alone():
    url = "https://www.google.com/maps/place/X"
    assert main.expand_short_link(url, _FakeOpener(500, None)) == url


def test_broken_short_link_gives_clear_error():
    with pytest.raises(InputError, match="full google.com/maps link"):
        main.expand_short_link("https://maps.app.goo.gl/bad", _FakeOpener(404, None))


def _review(search, place, title, count):
    return {"searchString": search, "placeId": place, "title": title, "reviewsCount": count, "text": "x"}


def test_search_link_keeps_only_matching_place():
    records = [
        _review("doolally+pune", "b", "1st Brewhouse", 832),
        _review("doolally+pune", "d", "Doolally Taproom - Koregaon Park", 500),
        _review("doolally+pune", "d", "Doolally Taproom - Koregaon Park", 500),
    ]
    kept = main.keep_best_matches(records)
    assert {r["placeId"] for r in kept} == {"d"} and len(kept) == 2


def test_single_place_and_plain_reviews_untouched():
    records = [_review("punjab grill", "p", "Punjab Grill", 10), {"placeId": "x", "text": "y"}]
    assert main.keep_best_matches(records) == records


def test_large_dataset_is_cut_at_the_cap(monkeypatch):
    class FakeDataset:
        async def iterate_items(self, limit, clean):
            for i in range(limit + 50):  # more rows than the cap: the SDK stops at limit
                if i >= limit:
                    return
                yield {"reviewId": str(i), "text": "ok"}

    async def fake_open(id, force_cloud):
        return FakeDataset()

    monkeypatch.setattr(main, "MAX_INPUT_RECORDS", 30)
    monkeypatch.setattr(main.Actor, "open_dataset", fake_open)
    records = []
    asyncio.run(main.read_dataset("big", records))
    assert len(records) == 30
