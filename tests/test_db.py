import db


def test_connect_creates_schema_and_wal(patched_paths):
    conn = db.connect()
    try:
        mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        cols = [row[1] for row in conn.execute("PRAGMA table_info(photos)")]
    finally:
        conn.close()
    assert mode.lower() == "wal"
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
    ]
    assert db.THUMB_DIR.is_dir()
    assert db.DB_PATH.exists()
    assert patched_paths == db.DATA_DIR
