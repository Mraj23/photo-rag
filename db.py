import json
import sqlite3
from datetime import datetime, timezone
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
    model         TEXT NOT NULL,     -- embedding model that produced `embedding`
    embedding     BLOB NOT NULL,     -- float32 caption-document vector, L2-normalized
    indexed_at    TEXT NOT NULL,
    description   TEXT,              -- vision-model caption; NULL until this photo is captioned
    caption_model TEXT,              -- ollama tag and prompt version, e.g. gemma3:4b@1
    place         TEXT,              -- place name Photos already stored, if any
    albums        TEXT,              -- JSON list of album names
    persons       TEXT,              -- JSON list of face names from Photos
    document      TEXT               -- caption plus metadata; this is what was embedded
);
"""

# Standalone FTS table (not an external-content table). INSERT OR REPLACE on
# photos can change rowids, and a content-sync table would have to track that.
# Each column is a field the query can weight on its own. porter stems words,
# unicode61 folds case, and prefix indexes 2- and 3-character prefixes.
FTS_SCHEMA = """
CREATE VIRTUAL TABLE IF NOT EXISTS photos_fts USING fts5(
    uuid UNINDEXED,
    description,
    place,
    albums,
    persons,
    scene,
    people,
    capture,
    text,
    dates,
    tokenize = 'porter unicode61',
    prefix = '2 3'
);
"""
FTS_COLUMNS = [
    "uuid", "description", "place", "albums", "persons",
    "scene", "people", "capture", "text", "dates",
]

# One row per photo per feature. Adding a feature is a new name in the
# registry, not a new column.
FEATURES_SCHEMA = """
CREATE TABLE IF NOT EXISTS photo_features (
    uuid       TEXT NOT NULL,
    name       TEXT NOT NULL,
    score      REAL,
    reason     TEXT,
    model      TEXT NOT NULL,   -- vision model and that feature's prompt version
    updated_at TEXT NOT NULL,
    detail     TEXT,            -- JSON payload for records and extra fields
    category   TEXT,            -- primary category, when the feature has one
    flag       INTEGER,         -- 1 or 0 for boolean features
    PRIMARY KEY (uuid, name)
);
CREATE INDEX IF NOT EXISTS photo_features_by_name
    ON photo_features (name, score DESC);
CREATE INDEX IF NOT EXISTS photo_features_by_category
    ON photo_features (name, category);
"""

# Columns added after the first release. CREATE TABLE IF NOT EXISTS will not
# add them to a database that already has `photos`, so connect() alters those.
_ADDED_COLUMNS = (
    ("lat", "REAL"),
    ("lon", "REAL"),
    ("description", "TEXT"),
    ("caption_model", "TEXT"),
    ("place", "TEXT"),
    ("albums", "TEXT"),
    ("persons", "TEXT"),
    ("document", "TEXT"),
)

# photo_features gained these when categorical and boolean features arrived.
_FEATURE_COLUMNS = (
    ("detail", "TEXT"),
    ("category", "TEXT"),
    ("flag", "INTEGER"),
)


def connect() -> sqlite3.Connection:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    THUMB_DIR.mkdir(exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA journal_mode=WAL")  # server can read while indexer writes
    conn.execute("PRAGMA busy_timeout=5000")
    conn.executescript(SCHEMA)
    _migrate(conn)
    conn.executescript(FEATURES_SCHEMA)
    conn.executescript(APP_SCHEMA)
    if ensure_fts(conn):
        conn.commit()
    return conn


def _migrate(conn: sqlite3.Connection):
    have = {row[1] for row in conn.execute("PRAGMA table_info(photos)")}
    for name, decl in _ADDED_COLUMNS:
        if name not in have:
            conn.execute(f"ALTER TABLE photos ADD COLUMN {name} {decl}")
    tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    if "photo_features" in tables:
        have = {row[1] for row in conn.execute("PRAGMA table_info(photo_features)")}
        for name, decl in _FEATURE_COLUMNS:
            if name not in have:
                conn.execute(f"ALTER TABLE photo_features ADD COLUMN {name} {decl}")


def ensure_fts(conn: sqlite3.Connection) -> bool:
    """Create or rebuild the keyword index when the column list is old.

    The rebuild reads photos and photo_features only. It does not caption
    and it does not call Ollama. Returns True when it rewrote the table.
    """
    tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    if "photos_fts" in tables:
        cols = [row[1] for row in conn.execute("PRAGMA table_info(photos_fts)")]
        if cols == FTS_COLUMNS:
            return False
    conn.execute("DROP TABLE IF EXISTS photos_fts")
    conn.executescript(FTS_SCHEMA)
    from search import backfill_fts
    backfill_fts(conn)
    return True


APP_SCHEMA = """
CREATE TABLE IF NOT EXISTS app_state (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""

# Used when no caption has been timed yet. gemma3:4b is a few seconds a photo.
DEFAULT_CAPTION_SECONDS = 6.0


def app_get(conn: sqlite3.Connection, key: str):
    row = conn.execute("SELECT value FROM app_state WHERE key = ?", (key,)).fetchone()
    return None if row is None else row[0]


def app_set(conn: sqlite3.Connection, key: str, value: str):
    conn.execute(
        "INSERT INTO app_state (key, value) VALUES (?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (key, value),
    )


def note_caption_seconds(seconds: float):
    """Keep the last 20 caption times. The preview uses their mean."""
    conn = connect()
    try:
        raw = app_get(conn, "caption_seconds")
        try:
            values = json.loads(raw) if raw else []
        except json.JSONDecodeError:
            values = []
        if not isinstance(values, list):
            values = []
        values.append(round(float(seconds), 3))
        app_set(conn, "caption_seconds", json.dumps(values[-20:]))
        conn.commit()
    finally:
        conn.close()


def caption_average() -> tuple[float, bool]:
    """(seconds per photo, measured). The default is used until a caption is timed."""
    conn = connect()
    try:
        raw = app_get(conn, "caption_seconds")
    finally:
        conn.close()
    try:
        values = json.loads(raw) if raw else []
    except json.JSONDecodeError:
        values = []
    if not isinstance(values, list) or not values:
        return DEFAULT_CAPTION_SECONDS, False
    nums = [float(v) for v in values if isinstance(v, (int, float))]
    if not nums:
        return DEFAULT_CAPTION_SECONDS, False
    return sum(nums) / len(nums), True


def upsert_fts(conn: sqlite3.Connection, uuid: str, document: str | None = None, **fields) -> bool:
    """Write one keyword row. A bare string is stored as the description."""
    if not fields:
        fields = {"description": document or ""}
    values = [(fields.get(name) or "") for name in FTS_COLUMNS if name != "uuid"]
    conn.execute("DELETE FROM photos_fts WHERE uuid = ?", (uuid,))
    if not any(value.strip() for value in values):
        return False
    columns = [name for name in FTS_COLUMNS if name != "uuid"]
    conn.execute(
        "INSERT INTO photos_fts (uuid, " + ", ".join(columns) + ") "
        "VALUES (" + ", ".join("?" for _ in range(len(columns) + 1)) + ")",
        (uuid, *values),
    )
    return True


def delete_fts(conn: sqlite3.Connection, uuid: str):
    conn.execute("DELETE FROM photos_fts WHERE uuid = ?", (uuid,))


def upsert_feature(
    conn,
    uuid: str,
    name: str,
    model: str,
    *,
    score=None,
    reason=None,
    category=None,
    flag=None,
    detail=None,
):
    now = datetime.now(timezone.utc).isoformat()
    conn.execute(
        """INSERT INTO photo_features (
               uuid, name, score, reason, model, updated_at, detail, category, flag
           ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
           ON CONFLICT(uuid, name) DO UPDATE SET
             score = excluded.score,
             reason = excluded.reason,
             model = excluded.model,
             updated_at = excluded.updated_at,
             detail = excluded.detail,
             category = excluded.category,
             flag = excluded.flag""",
        (uuid, name, score, reason, model, now, detail, category, flag),
    )


def delete_features(conn: sqlite3.Connection, uuid: str):
    conn.execute("DELETE FROM photo_features WHERE uuid = ?", (uuid,))
