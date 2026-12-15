from datetime import datetime, timedelta, timezone

from src.normalize import Review
from src.stats import compute_stats, pick_reply_targets, sample_reviews

NOW = datetime(2026, 12, 1, tzinfo=timezone.utc)


def make(i, rating, days_ago, replied=False, text="text"):
    return Review(f"id{i}", "g", "Shop", text, rating, NOW - timedelta(days=days_ago), replied)


def test_stats_counts_and_trend():
    reviews = [make(1, 5, 200), make(2, 5, 150), make(3, 2, 10), make(4, 1, 5, replied=True)]
    stats = compute_stats(reviews)
    assert stats["reviewCount"] == 4
    assert stats["averageRating"] == 3.25
    assert stats["ratingDistribution"] == {"1": 1, "2": 1, "3": 0, "4": 0, "5": 2}
    assert stats["negativeShare"] == 0.5
    assert stats["ownerReplyRate"] == 0.25
    assert stats["recent90DaysAverage"] == 1.5
    assert stats["earlierAverage"] == 5.0
    assert stats["trend"] == "not enough history"  # only 2 reviews on each side
    assert stats["newestReviewDate"] == "2026-11-26"


def test_stats_without_dates_or_ratings():
    stats = compute_stats([Review("x", "g", "Shop", "hi", None, None, False)])
    assert stats["averageRating"] is None
    assert stats["trend"] == "not enough history"
    assert stats["negativeShare"] is None


def test_sample_keeps_everything_under_limit():
    reviews = [make(i, 4, i) for i in range(5)]
    assert len(sample_reviews(reviews, 10)) == 5


def test_sample_prioritises_negative_then_recent():
    positives = [make(i, 5, i) for i in range(100)]
    negatives = [make(1000 + i, 1, 300 + i) for i in range(30)]
    sample = sample_reviews(positives + negatives, 40)
    assert len(sample) == 40
    assert sum(1 for r in sample if r.rating == 1) == 20  # half the budget
    assert {f"id{i}" for i in range(20)} <= {r.review_id for r in sample}  # 20 newest positives


def test_reply_targets_are_recent_unanswered_negatives():
    reviews = [make(1, 1, 30), make(2, 2, 3), make(3, 1, 1, replied=True), make(4, 5, 0), make(5, 1, 2, text="")]
    targets = pick_reply_targets(reviews, 5)
    assert [r.review_id for r in targets] == ["id2", "id1"]
    assert pick_reply_targets(reviews, 0) == []


def test_trend_with_enough_reviews():
    reviews = [make(i, 5, 200 + i) for i in range(5)] + [make(10 + i, 2, i) for i in range(5)]
    assert compute_stats(reviews)["trend"] == "declining"
    reviews = [make(i, 3, 200 + i) for i in range(5)] + [make(10 + i, 3, i) for i in range(5)]
    assert compute_stats(reviews)["trend"] == "stable"
