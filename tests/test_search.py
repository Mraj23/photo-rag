import numpy as np

import db
import search


def test_fts_query_drops_stopwords_and_quotes_tokens():
    assert search.fts_query("kids at the beach") == '"kids" OR kids* OR "beach" OR beach*'
    assert search.fts_query("the") is None
    assert search.fts_query("a") is None
    assert search.fts_query('say "hello"') == '"hello" AND ("say" OR say*)'
    assert search.fts_query("café in Paris") == '"café" OR café* OR "paris" OR paris*'
    assert search.fts_query("") is None
    assert search.fts_query('"keep out"') == '"keep out"'


def test_keyword_search_orders_by_bm25_and_ignores_stopwords(patched_paths):
    conn = db.connect()
    try:
        db.upsert_fts(conn, "beach", "kids playing at the beach with a dog")
        db.upsert_fts(conn, "snow", "a snowy mountain and pine trees")
        db.upsert_fts(conn, "sign", 'a red sign that says "keep out"')
        conn.commit()
    finally:
        conn.close()

    assert search.keyword_uuids("beach") == ["beach"]
    assert search.keyword_uuids("the") == []
    assert search.keyword_uuids("keep out") == ["sign"]

    conn = db.connect()
    try:
        db.delete_fts(conn, "beach")
        conn.commit()
        left = {row[0] for row in conn.execute("SELECT uuid FROM photos_fts")}
    finally:
        conn.close()
    assert left == {"snow", "sign"}
    assert search.keyword_uuids("beach") == []


def test_fuse_boosts_a_keyword_hit_without_burying_rank_one():
    meta = [{"uuid": "a"}, {"uuid": "b"}, {"uuid": "c"}]
    scores = np.array([1.0, 0.2, 0.0], dtype=np.float32)
    hits = search.fuse(scores, meta, ["b"], limit=3)
    assert [hit["uuid"] for hit in hits] == ["b", "a", "c"]
    assert hits[0]["similarity"] == 0.2
    assert hits[1]["similarity"] == 1.0
    assert hits[1]["score"] == round(search.VECTOR_WEIGHT / (search.RRF_K + 1), 4)
    assert hits[0]["score"] > hits[1]["score"]

    plain = search.fuse(scores, meta, [], limit=3)
    assert [hit["uuid"] for hit in plain] == ["a", "b", "c"]


def test_hard_filter_drops_missing_values_and_a_boost_does_not():
    photos = [
        {"uuid": "high", "features": {"aesthetic": {"score": 10}, "scene": {"category": "nature"}}},
        {"uuid": "low", "features": {"aesthetic": {"score": 2}, "scene": {"category": "city"}}},
        {"uuid": "bare", "features": {}},
    ]
    filters = search.Filters(min_scores={"aesthetic": 8}, capture_default=False)
    kept, excluded = search.apply_filters(photos, filters)
    assert [item["uuid"] for item in kept] == ["high"]
    assert excluded == 2

    scenes = search.Filters(scenes=frozenset({"nature", "food"}), capture_default=False)
    kept, excluded = search.apply_filters(photos, scenes)
    assert [item["uuid"] for item in kept] == ["high"]
    assert excluded == 2

    # A boost skips a photo that has no score. It does not remove it.
    assert search.blend_score(0.02, photos[2], {"aesthetic": 1}) == 0.02
    boosted = search.blend_score(0.02, photos[0], {"aesthetic": 1})
    assert boosted == 0.04
    assert search.blend_score(0.02, photos[0], {"aesthetic": 0}) == 0.02

    hits = [
        {"uuid": "low", "score": 0.03, "similarity": 0.9, "features": {"aesthetic": {"score": 1}}},
        {"uuid": "high", "score": 0.02, "similarity": 0.4, "features": {"aesthetic": {"score": 10}}},
        {"uuid": "bare", "score": 0.025, "similarity": 0.5, "features": {}},
    ]
    ranked = search.apply_boosts(hits, {"aesthetic": 1})
    # high (fusion 0.02, aesthetic 10) passes low (0.03, aesthetic 1).
    # bare has no aesthetic score and stays in the list.
    assert [hit["uuid"] for hit in ranked] == ["high", "low", "bare"]
    untouched = search.apply_boosts(hits, {"aesthetic": 0})
    assert [hit["uuid"] for hit in untouched] == ["low", "high", "bare"]


def test_views_hide_screenshots_except_in_captures():
    photo = {
        "uuid": "ridge",
        "persons": [],
        "features": {
            "keeper": {"score": 8},
            "aesthetic": {"score": 9},
            "technical": {"score": 8},
            "wallpaper": {"flag": True},
            "people": {"detail": {"count": "none"}},
            "scene": {"category": "nature"},
            "capture": {"category": "none"},
        },
    }
    shot = {
        "uuid": "screen",
        "persons": [],
        "features": {
            "keeper": {"score": 2},
            "aesthetic": {"score": 3},
            "scene": {"category": "other"},
            "capture": {"category": "screenshot"},
        },
    }
    named = {"uuid": "sam", "persons": ["Sam"], "features": {"capture": {"category": "none"}, "scene": {"category": "city"}}}
    city = {"uuid": "street", "persons": [], "features": {"scene": {"category": "city"}, "capture": {"category": "none"}}}
    food = {"uuid": "lunch", "persons": [], "features": {"scene": {"category": "food"}, "capture": {"category": "none"}}}
    fallback = {
        "uuid": "print",
        "persons": [],
        "features": {"aesthetic": {"score": 8}, "technical": {"score": 7}, "capture": {"category": "none"}},
    }
    rows = [photo, shot, named, city, food, fallback]
    assert [item["uuid"] for item in rows if search.in_view(item, "all")] == ["ridge", "sam", "street", "lunch", "print"]
    assert [item["uuid"] for item in rows if search.in_view(item, "best")] == ["ridge", "print"]
    assert "wallpapers" not in search.VIEWS
    assert [item["uuid"] for item in rows if search.in_view(item, "people")] == ["sam"]
    assert [item["uuid"] for item in rows if search.in_view(item, "scenery")] == ["ridge", "sam", "street"]
    assert [item["uuid"] for item in rows if search.in_view(item, "captures")] == ["screen"]
    assert search.browse_key(photo) < search.browse_key(food)


def test_fuse_can_surface_a_keyword_outside_the_vector_pool(monkeypatch):
    monkeypatch.setattr(search, "VECTOR_POOL", 1)
    meta = [{"uuid": "near"}, {"uuid": "named"}]
    scores = np.array([0.9, 0.01], dtype=np.float32)
    hits = search.fuse(scores, meta, ["named"], limit=2)
    assert [hit["uuid"] for hit in hits] == ["near", "named"]
    assert hits[1]["similarity"] == round(float(scores[1]), 4)
    assert hits[1]["score"] == round(search.FALLBACK_KEYWORD_WEIGHT / (search.RRF_K + 1), 4)


def test_exact_term_beats_a_closer_meaning(patched_paths):
    conn = db.connect()
    try:
        db.upsert_fts(conn, "beach", description="kids playing at the beach")
        db.upsert_fts(conn, "vibe", description="golden sand and waves at dusk")
        conn.commit()
    finally:
        conn.close()
    meta = [
        {"uuid": "vibe", "date": "2024-06-01T00:00:00+00:00", "place": None, "persons": []},
        {"uuid": "beach", "date": "2024-06-01T00:00:00+00:00", "place": None, "persons": []},
    ]
    scores = np.array([0.95, 0.15], dtype=np.float32)
    hits = search.rank(scores, meta, search.parse_query("beach"), limit=2)
    assert [hit["uuid"] for hit in hits] == ["beach", "vibe"]
    assert hits[0]["score"] >= search.EXACT_TIER


def test_quoted_phrase_requires_the_words_in_order(patched_paths):
    conn = db.connect()
    try:
        db.upsert_fts(conn, "sign", description="a red sign that says keep out")
        db.upsert_fts(conn, "apart", description="keep the dog out of the garden")
        conn.commit()
    finally:
        conn.close()
    meta = [{"uuid": "apart"}, {"uuid": "sign"}]
    scores = np.array([0.99, 0.05], dtype=np.float32)
    hits = search.rank(scores, meta, search.parse_query('"keep out"'), limit=2)
    assert [hit["uuid"] for hit in hits] == ["sign"]


def test_year_keeps_the_matching_photos(patched_paths):
    conn = db.connect()
    try:
        db.upsert_fts(conn, "old", description="kids at the beach", dates="2023 july summer")
        db.upsert_fts(conn, "new", description="kids at the beach", dates="2024 july summer")
        conn.commit()
    finally:
        conn.close()
    meta = [
        {"uuid": "new", "date": "2024-07-04T00:00:00+00:00", "place": None, "persons": []},
        {"uuid": "old", "date": "2023-07-04T00:00:00+00:00", "place": None, "persons": []},
    ]
    scores = np.array([0.9, 0.2], dtype=np.float32)
    hits = search.rank(scores, meta, search.parse_query("beach 2023"), limit=2)
    assert [hit["uuid"] for hit in hits] == ["old"]
    assert search.parse_query("beach 2023").embed_text == "beach"


def test_unknown_year_falls_back_to_text(patched_paths):
    conn = db.connect()
    try:
        db.upsert_fts(conn, "beach", description="kids at the beach")
        conn.commit()
    finally:
        conn.close()
    meta = [{"uuid": "beach", "date": "2024-07-04T00:00:00+00:00", "place": None, "persons": []}]
    hits = search.rank(np.array([0.4], dtype=np.float32), meta, search.parse_query("beach 1999"), limit=1)
    assert [hit["uuid"] for hit in hits] == ["beach"]


def test_person_name_outranks_a_caption_mention(patched_paths):
    conn = db.connect()
    try:
        db.upsert_fts(conn, "named", description="a portrait outdoors", persons="Zelda")
        db.upsert_fts(
            conn, "book",
            description="a long caption about zelda the character in a book on a table by the window",
        )
        conn.commit()
    finally:
        conn.close()
    assert search.keyword_uuids("zelda")[0] == "named"


def test_place_and_person_constraints(patched_paths):
    blob = np.zeros(4, dtype=np.float32).tobytes()
    conn = db.connect()
    try:
        for uuid, place, persons, description, taken in (
            ("mom", "Paris, France", '["Mom"]', "a street cafe", "2019-05-01T00:00:00+00:00"),
            ("shore", "Big Sur", "[]", "sunset over the pacific", "2019-06-01T00:00:00+00:00"),
        ):
            conn.execute(
                """INSERT INTO photos (
                    uuid, path, is_derivative, date_taken, date_modified, labels, model,
                    embedding, indexed_at, description, place, persons
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                (uuid, "/tmp/x", 0, taken, taken, "[]", "test", blob, taken, description, place, persons),
            )
        conn.commit()
        search.backfill_fts(conn)
        conn.commit()
    finally:
        conn.close()
    meta = [
        {"uuid": "shore", "place": "Big Sur", "persons": [], "date": "2019-06-01T00:00:00+00:00"},
        {"uuid": "mom", "place": "Paris, France", "persons": ["Mom"], "date": "2019-05-01T00:00:00+00:00"},
    ]
    scores = np.array([0.95, 0.1], dtype=np.float32)
    hits = search.rank(scores, meta, search.prepare("Mom in Paris"), limit=2)
    assert [hit["uuid"] for hit in hits] == ["mom"]


def test_old_keyword_table_is_rebuilt_from_stored_fields(patched_paths):
    blob = np.zeros(4, dtype=np.float32).tobytes()
    conn = db.connect()
    conn.execute(
        """INSERT INTO photos (
            uuid, path, is_derivative, date_taken, date_modified, labels, model,
            embedding, indexed_at, description, place
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
        ("kyoto", "/tmp/x", 0, "2020-04-01T00:00:00+00:00", "2020-04-01T00:00:00+00:00",
         "[]", "test", blob, "2020-04-01T00:00:00+00:00", "a temple", "Kyoto, Japan"),
    )
    conn.execute("DROP TABLE photos_fts")
    conn.execute(
        "CREATE VIRTUAL TABLE photos_fts USING fts5(uuid UNINDEXED, document, tokenize = 'porter unicode61')"
    )
    conn.execute("INSERT INTO photos_fts (uuid, document) VALUES ('kyoto', 'unused')")
    conn.commit()
    conn.close()

    conn = db.connect()
    try:
        cols = [row[1] for row in conn.execute("PRAGMA table_info(photos_fts)")]
        found = conn.execute(
            "SELECT description, place, dates FROM photos_fts WHERE uuid = 'kyoto'"
        ).fetchone()
    finally:
        conn.close()
    assert cols == db.FTS_COLUMNS
    assert found[0] == "a temple"
    assert found[1] == "Kyoto, Japan"
    assert "2020" in found[2] and "spring" in found[2]
