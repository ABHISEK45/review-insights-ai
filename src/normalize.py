"""Turn review records from different scrapers into one common shape."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Iterable

TEXT_FIELDS = ["textTranslated", "text", "reviewText", "review", "content", "body", "comment"]
TITLE_FIELDS = ["reviewTitle", "headline", "title"]
RATING_FIELDS = ["stars", "rating", "score", "ratingValue", "reviewRating", "starRating"]
DATE_FIELDS = [
    "publishedAtDate", "publishedDate", "publishedAt", "date", "reviewDate",
    "createdAt", "updated", "at", "time",
]
ID_FIELDS = ["reviewId", "id", "review_id", "reviewID"]
REPLY_FIELDS = [
    "responseFromOwnerText", "companyReply", "reply", "replyText", "developerReply",
    "developerResponse", "ownerResponse", "replyContent",
]
GROUP_FIELDS = [
    "placeId", "companyDomain", "businessUnitDomain", "companyUrl", "appId", "packageId",
    "asin", "productAsin", "productId", "hotelUrl", "inputStartUrl",
]
GROUP_NAME_FIELDS = [
    "companyName", "businessName", "appName", "appTitle", "productTitle", "productName",
    "hotelName", "placeName",
]


@dataclass
class Review:
    review_id: str
    group_key: str
    group_name: str
    text: str
    rating: float | None
    date: datetime | None
    replied: bool


_TAG = re.compile(r"<br\s*/?>|</?p>", re.IGNORECASE)


def clean_text(value: Any) -> str:
    """Turn HTML line breaks from scrapers into spaces and tidy whitespace."""
    if not value:
        return ""
    return " ".join(_TAG.sub(" ", str(value)).split())


def _first(record: dict, fields: Iterable[str]) -> Any:
    for field in fields:
        value = record.get(field)
        if value not in (None, "", [], {}):
            return value
    return None


def parse_rating(value: Any) -> float | None:
    """Return a 1-5 rating, or None. Handles numbers, "4", "4/5" and "8/10"."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number, scale = float(value), 5.0
    else:
        match = re.match(r"^\s*(\d+(?:\.\d+)?)\s*(?:/\s*(\d+(?:\.\d+)?))?\s*$", str(value))
        if not match:
            return None
        number = float(match.group(1))
        scale = float(match.group(2)) if match.group(2) else 5.0
    if scale <= 0:
        return None
    if scale != 5.0:
        number = number / scale * 5.0
    if number < 0 or number > 5:
        return None
    return round(number, 2)


def parse_date(value: Any) -> datetime | None:
    """Return a timezone-aware datetime from ISO strings or Unix timestamps."""
    if value is None:
        return None
    try:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            seconds = value / 1000 if value > 10_000_000_000 else value
            return datetime.fromtimestamp(seconds, tz=timezone.utc)
        text = str(value).strip().replace("Z", "+00:00")
        parsed = datetime.fromisoformat(text)
    except (ValueError, OverflowError, OSError):
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def normalize(record: dict, index: int, mapping: dict | None = None) -> Review | None:
    """Convert one raw record. Returns None when there is no usable text or rating."""
    mapping = mapping or {}
    is_google_maps = "placeId" in record and "stars" in record

    def pick(key: str, defaults: list[str]) -> Any:
        if mapping.get(key):
            return record.get(mapping[key])
        return _first(record, defaults)

    text = clean_text(pick("textField", TEXT_FIELDS))
    # Trustpilot-style records keep a separate headline; Google Maps "title" is the place name.
    if not is_google_maps and not mapping.get("textField"):
        headline = clean_text(_first(record, TITLE_FIELDS))
        if headline and headline not in text:
            text = f"{headline}. {text}".strip()

    rating = parse_rating(pick("ratingField", RATING_FIELDS))
    if not text and rating is None:
        return None

    group_value = pick("groupField", GROUP_FIELDS)
    group_key = str(group_value) if group_value else "all"
    if mapping.get("groupNameField"):
        group_name = record.get(mapping["groupNameField"])
    elif is_google_maps:
        group_name = record.get("title")
    else:
        group_name = _first(record, GROUP_NAME_FIELDS)
    group_name = str(group_name) if group_name else (group_key if group_key != "all" else "All reviews")

    review_id = _first(record, ID_FIELDS)
    return Review(
        review_id=str(review_id) if review_id else f"r{index}",
        group_key=group_key,
        group_name=group_name,
        text=text,
        rating=rating,
        date=parse_date(pick("dateField", DATE_FIELDS)),
        replied=bool(_first(record, REPLY_FIELDS)),
    )


def normalize_all(records: Iterable[dict], mapping: dict | None = None) -> dict[str, list[Review]]:
    """Normalise records and group them by business/app/product. Duplicate IDs are dropped."""
    groups: dict[str, list[Review]] = {}
    seen: set[tuple[str, str]] = set()
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            continue
        review = normalize(record, index, mapping)
        if review is None:
            continue
        key = (review.group_key, review.review_id)
        if key in seen:
            continue
        seen.add(key)
        groups.setdefault(review.group_key, []).append(review)
    return groups
