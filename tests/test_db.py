import sqlite3

import numpy as np

import db
from embedder import DIM


def test_connect_creates_schema_and_wal(patched_paths):
    conn = db.connect()
    try:
        mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        cols = [row[1] for row in conn.execute("PRAGMA table_info(photos)")]
        fts = conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'photos_fts'"
        ).fetchone()
        features = conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'photo_features'"
        ).fetchone()
    finally:
        conn.close()
    assert mode.lower() == "wal"
    assert fts is not None
    assert features is not None
    assert cols == [
        "uuid",
        "path",
        "is_derivative",
        "date_taken",
        "date_modified",
        "lat",
        "lon",
        "labels",
        "model",
        "embedding",
        "indexed_at",
        "description",
        "caption_model",
        "place",
        "albums",
        "persons",
        "document",
    ]
    assert db.THUMB_DIR.is_dir()
    assert db.DB_PATH.exists()
    assert patched_paths == db.DATA_DIR


def test_migrate_adds_caption_columns_without_dropping_rows(patched_paths):
    db.DATA_DIR.mkdir(parents=True)
    blob = np.zeros(DIM, dtype=np.float32).tobytes()
    legacy = sqlite3.connect(db.DB_PATH)
    legacy.execute(
        """CREATE TABLE photos (
            uuid TEXT PRIMARY KEY,
            path TEXT NOT NULL,
            is_derivative INTEGER NOT NULL,
            date_taken TEXT,
            date_modified TEXT NOT NULL,
            lat REAL,
            lon REAL,
            labels TEXT,
            model TEXT NOT NULL,
            embedding BLOB NOT NULL,
            indexed_at TEXT NOT NULL
        )"""
    )
    legacy.execute(
        "INSERT INTO photos VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        ("old", "/tmp/old.jpg", 0, None, "2020-01-01T00:00:00+00:00",
         None, None, "[]", "ollama:embeddinggemma-2:440m:768", blob,
         "2020-01-01T00:00:00+00:00"),
    )
    legacy.commit()
    legacy.close()

    conn = db.connect()
    try:
        cols = [row[1] for row in conn.execute("PRAGMA table_info(photos)")]
        row = conn.execute(
            "SELECT uuid, model, embedding, description, document FROM photos"
        ).fetchone()
    finally:
        conn.close()
    assert cols[-6:] == [
        "description", "caption_model", "place", "albums", "persons", "document",
    ]
    assert row[0] == "old"
    assert row[1] == "ollama:embeddinggemma-2:440m:768"
    assert row[2] == blob
    assert row[3] is None
    assert row[4] is None


def test_migrate_adds_lat_lon_when_an_old_table_lacks_them(patched_paths):
    db.DATA_DIR.mkdir(parents=True)
    blob = np.zeros(DIM, dtype=np.float32).tobytes()
    legacy = sqlite3.connect(db.DB_PATH)
    legacy.execute(
        """CREATE TABLE photos (
            uuid TEXT PRIMARY KEY,
            path TEXT NOT NULL,
            is_derivative INTEGER NOT NULL,
            date_taken TEXT,
            date_modified TEXT NOT NULL,
            labels TEXT,
            model TEXT NOT NULL,
            embedding BLOB NOT NULL,
            indexed_at TEXT NOT NULL
        )"""
    )
    legacy.execute(
        "INSERT INTO photos VALUES (?,?,?,?,?,?,?,?,?)",
        ("old", "/tmp/old.jpg", 0, None, "2020-01-01T00:00:00+00:00",
         "[]", "ollama:embeddinggemma-2:440m:768", blob, "2020-01-01T00:00:00+00:00"),
    )
    legacy.commit()
    legacy.close()

    conn = db.connect()
    try:
        cols = [row[1] for row in conn.execute("PRAGMA table_info(photos)")]
        row = conn.execute("SELECT uuid, lat, lon, embedding FROM photos").fetchone()
    finally:
        conn.close()
    assert "lat" in cols and "lon" in cols
    assert row[0] == "old"
    assert row[1] is None and row[2] is None
    assert row[3] == blob
