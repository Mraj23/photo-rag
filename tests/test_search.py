import numpy as np

import db
import search


def test_fts_query_drops_stopwords_and_quotes_tokens():
    assert search.fts_query("kids at the beach") == '"kids" OR "beach"'
    assert search.fts_query("the") is None
    assert search.fts_query("a") is None
    assert search.fts_query('say "hello"') == '"say" OR "hello"'
    assert search.fts_query("café in Paris") == '"café" OR "Paris"'
    assert search.fts_query("") is None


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


def test_fuse_can_surface_a_keyword_outside_the_vector_pool(monkeypatch):
    monkeypatch.setattr(search, "VECTOR_POOL", 1)
    meta = [{"uuid": "near"}, {"uuid": "named"}]
    scores = np.array([0.9, 0.01], dtype=np.float32)
    hits = search.fuse(scores, meta, ["named"], limit=2)
    assert [hit["uuid"] for hit in hits] == ["near", "named"]
    assert hits[1]["similarity"] == round(float(scores[1]), 4)
    assert hits[1]["score"] == round(search.KEYWORD_WEIGHT / (search.RRF_K + 1), 4)
