import sqlite3
from pathlib import Path

DATA_DIR = Path.home() / "Library" / "Application Support" / "PhotoSearch"
DB_PATH = DATA_DIR / "photosearch.db"
THUMB_DIR = DATA_DIR / "thumbs"
VERSION_FILE = DATA_DIR / "index.version"
LOCK_FILE = DATA_DIR / "index.lock"

SCHEMA = """
CREATE TABLE IF NOT EXISTS photos (
    uuid          TEXT PRIMARY KEY,
    path          TEXT NOT NULL,
    is_derivative INTEGER NOT NULL,  -- 1 if embedded from a preview, not the original
    date_taken    TEXT,
    date_modified TEXT NOT NULL,
    lat           REAL,
    lon           REAL,
    labels        TEXT,              -- JSON list of Apple's on-device labels
    model         TEXT NOT NULL,
    embedding     BLOB NOT NULL,     -- float32, L2-normalized
    indexed_at    TEXT NOT NULL
);
"""


def connect() -> sqlite3.Connection:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    THUMB_DIR.mkdir(exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA journal_mode=WAL")  # server can read while indexer writes
    conn.executescript(SCHEMA)
    return conn
