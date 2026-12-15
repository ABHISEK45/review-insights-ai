"""Numbers computed in code (never by the LLM) and review sampling."""

from __future__ import annotations

from datetime import timedelta

from src.normalize import Review

MIN_TREND_REVIEWS = 5
NO_TREND = "not enough history"
RECENT_DAYS = 90


def compute_stats(reviews: list[Review]) -> dict:
    ratings = [r.rating for r in reviews if r.rating is not None]
    distribution = {str(star): 0 for star in range(1, 6)}
    for rating in ratings:
        star = min(5, max(1, round(rating)))
        distribution[str(star)] += 1

    dated = [r for r in reviews if r.date is not None]
    newest = max((r.date for r in dated), default=None)
    oldest = min((r.date for r in dated), default=None)

    recent_avg = earlier_avg = None
    recent: list[float] = []
    earlier: list[float] = []
    if newest is not None:
        cutoff = newest - timedelta(days=RECENT_DAYS)
        recent = [r.rating for r in dated if r.rating is not None and r.date >= cutoff]
        earlier = [r.rating for r in dated if r.rating is not None and r.date < cutoff]
        recent_avg = round(sum(recent) / len(recent), 2) if recent else None
        earlier_avg = round(sum(earlier) / len(earlier), 2) if earlier else None

    # A trend needs enough reviews on both sides of the 90-day line to mean anything.
    trend = NO_TREND
    if len(recent) >= MIN_TREND_REVIEWS and len(earlier) >= MIN_TREND_REVIEWS:
        diff = recent_avg - earlier_avg
        trend = "improving" if diff >= 0.25 else "declining" if diff <= -0.25 else "stable"

    negative = [r for r in reviews if r.rating is not None and r.rating <= 2]
    return {
        "reviewCount": len(reviews),
        "averageRating": round(sum(ratings) / len(ratings), 2) if ratings else None,
        "ratingDistribution": distribution,
        "negativeShare": round(len(negative) / len(ratings), 3) if ratings else None,
        "ownerReplyRate": round(sum(r.replied for r in reviews) / len(reviews), 3) if reviews else None,
        "recent90DaysAverage": recent_avg,
        "earlierAverage": earlier_avg,
        "trend": trend,
        "oldestReviewDate": oldest.date().isoformat() if oldest else None,
        "newestReviewDate": newest.date().isoformat() if newest else None,
    }


def _recency_key(review: Review) -> float:
    return review.date.timestamp() if review.date else float("-inf")


def sample_reviews(reviews: list[Review], limit: int) -> list[Review]:
    """Keep every review if under the limit. Otherwise keep 1-2 star reviews first
    (up to half the budget), then fill with the most recent reviews."""
    with_text = [r for r in reviews if r.text]
    if len(with_text) <= limit:
        return sorted(with_text, key=_recency_key, reverse=True)

    negative = sorted(
        (r for r in with_text if r.rating is not None and r.rating <= 2),
        key=_recency_key, reverse=True,
    )[: limit // 2]
    chosen_ids = {id(r) for r in negative}
    rest = sorted((r for r in with_text if id(r) not in chosen_ids), key=_recency_key, reverse=True)
    picked = negative + rest[: limit - len(negative)]
    return sorted(picked, key=_recency_key, reverse=True)


def pick_reply_targets(reviews: list[Review], count: int) -> list[Review]:
    """Most recent 1-2 star reviews with text and no owner reply."""
    if count <= 0:
        return []
    candidates = [r for r in reviews if r.text and not r.replied and r.rating is not None and r.rating <= 2]
    return sorted(candidates, key=_recency_key, reverse=True)[:count]
