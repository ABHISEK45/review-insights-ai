from src.normalize import normalize, normalize_all, parse_date, parse_rating


def test_parse_rating_formats():
    assert parse_rating(4) == 4.0
    assert parse_rating("3") == 3.0
    assert parse_rating("4/5") == 4.0
    assert parse_rating("8/10") == 4.0
    assert parse_rating(None) is None
    assert parse_rating("great") is None
    assert parse_rating(7) is None
    assert parse_rating(True) is None


def test_parse_date_formats():
    assert parse_date("2026-11-20T10:00:00.000Z").year == 2026
    assert parse_date(1_767_225_600).year == 2026
    assert parse_date(1_767_225_600_000).year == 2026
    assert parse_date("11 months ago") is None
    assert parse_date("2026-01-05").tzinfo is not None


def test_google_maps_record_uses_place_title_and_owner_reply():
    record = {
        "placeId": "p1", "title": "Crystal Laundry", "reviewId": "g1", "stars": 2,
        "text": "Machines broken", "textTranslated": None,
        "publishedAtDate": "2026-10-01T00:00:00Z", "responseFromOwnerText": "Sorry!",
        "name": "Reviewer Person",
    }
    review = normalize(record, 0)
    assert review.group_key == "p1"
    assert review.group_name == "Crystal Laundry"
    assert review.text == "Machines broken"  # place title is not added to the text
    assert review.rating == 2.0
    assert review.replied is True


def test_trustpilot_record_adds_headline_to_text():
    record = {"reviewId": "t1", "rating": 1, "title": "Never again", "text": "Parcel lost.",
              "publishedDate": "2026-09-01T00:00:00Z", "companyDomain": "shop.com"}
    review = normalize(record, 0)
    assert review.text == "Never again. Parcel lost."
    assert review.group_key == "shop.com"
    assert review.replied is False


def test_field_mapping_overrides_defaults():
    record = {"msg": "Great app", "score10": "9/10", "when": "2026-01-01", "app": "com.x", "appLabel": "X App"}
    mapping = {"textField": "msg", "ratingField": "score10", "dateField": "when",
               "groupField": "app", "groupNameField": "appLabel"}
    review = normalize(record, 3, mapping)
    assert review.text == "Great app"
    assert review.rating == 4.5
    assert review.group_name == "X App"
    assert review.review_id == "r3"


def test_records_without_text_or_rating_are_skipped():
    assert normalize({"foo": "bar"}, 0) is None


def test_normalize_all_groups_and_drops_duplicates():
    records = [
        {"placeId": "a", "title": "A", "reviewId": "1", "stars": 5, "text": "ok"},
        {"placeId": "a", "title": "A", "reviewId": "1", "stars": 5, "text": "ok"},
        {"placeId": "b", "title": "B", "reviewId": "1", "stars": 1, "text": "bad"},
        "not a dict",
        {"nothing": True},
    ]
    groups = normalize_all(records)
    assert set(groups) == {"a", "b"}
    assert len(groups["a"]) == 1


def test_records_without_group_fall_into_all():
    groups = normalize_all([{"text": "fine", "rating": 4}])
    assert list(groups) == ["all"]
    assert groups["all"][0].group_name == "All reviews"


def test_html_line_breaks_are_removed():
    review = normalize({"text": "Great food.<br><br>Slow  service<br/>though", "rating": 4}, 0)
    assert review.text == "Great food. Slow service though"
