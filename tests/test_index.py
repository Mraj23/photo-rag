import base64
import io
import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
import requests
from PIL import Image

import db
import embedder
import index
from embedder import MODEL_ID
from tests.conftest import FakePhoto, write_jpeg


def _rows():
    conn = db.connect()
    try:
        return conn.execute(
            "SELECT uuid, path, is_derivative, date_taken, date_modified, lat, lon, "
            "labels, model, embedding, indexed_at, description, caption_model, "
            "place, albums, persons, document FROM photos ORDER BY uuid"
        ).fetchall()
    finally:
        conn.close()


def _unit(blob):
    vec = np.frombuffer(blob, dtype=np.float32)
    assert vec.shape == (embedder.DIM,)
    assert np.all(np.isfinite(vec))
    assert abs(float(np.linalg.norm(vec)) - 1.0) < 1e-5
    return vec


def _chat_content(call):
    messages = (call.get("json") or {}).get("messages") or []
    if not messages:
        return ""
    return messages[0].get("content") or ""


def _caption_calls(ollama):
    return [
        c for c in ollama
        if str(c["url"]).endswith("/api/chat")
        and "Describe this photo so it can be found later" in _chat_content(c)
    ]


def _feature_calls(ollama):
    return [
        c for c in ollama
        if str(c["url"]).endswith("/api/chat")
        and "How aesthetically pleasing" in _chat_content(c)
    ]


def _document_embed_calls(ollama):
    return [
        c for c in ollama
        if str(c["url"]).endswith("/api/embed") and c["json"]["input"] != ["warmup"]
    ]


def test_pick_file_and_needs_work(tmp_path):
    original = write_jpeg(tmp_path / "orig.jpg", size=(20, 10), color=(1, 0, 0))
    edited = write_jpeg(tmp_path / "edit.jpg", size=(20, 10), color=(0, 1, 0))
    small = write_jpeg(tmp_path / "small.jpg", size=(8, 8), color=(9, 9, 9))
    large = write_jpeg(tmp_path / "large.jpg", size=(80, 80), color=(9, 9, 9))
    assert large.stat().st_size > small.stat().st_size

    plain = FakePhoto("a", original)
    assert index.pick_file(plain) == (str(original), 0)

    adjusted = FakePhoto("b", original, hasadjustments=True, path_edited=edited)
    assert index.pick_file(adjusted) == (str(edited), 0)

    preview = FakePhoto(
        "c",
        tmp_path / "missing.jpg",
        path_derivatives=[small, large],
    )
    assert index.pick_file(preview) == (str(large), 1)

    empty = FakePhoto("d", tmp_path / "nope.jpg", path_derivatives=[tmp_path / "also-missing.jpg"])
    assert index.pick_file(empty) == (None, None)

    # Edited file missing, original still on disk: use the original, not a preview.
    missing_edit = tmp_path / "edit-missing.jpg"
    original_only = FakePhoto("edit-gone", original, hasadjustments=True, path_edited=missing_edit)
    assert index.pick_file(original_only) == (str(original), 0)

    # path_derivatives wins when it names a file, even if another preview attr is larger.
    thumb_attr = write_jpeg(tmp_path / "thumb-attr.jpg", size=(120, 120), color=(1, 1, 1))
    assert thumb_attr.stat().st_size > small.stat().st_size
    prefer_deriv = FakePhoto("prefer", tmp_path / "missing.jpg", path_derivatives=[small])
    prefer_deriv.path_thumbnail = str(thumb_attr)
    assert index.pick_file(prefer_deriv) == (str(small), 1)

    # No derivative list: fall back to whatever thumbnail path the photo exposes.
    listed = [
        write_jpeg(tmp_path / "prev-small.jpg", size=(6, 6), color=(2, 2, 2)),
        write_jpeg(tmp_path / "prev-large.jpg", size=(70, 70), color=(2, 2, 2)),
    ]
    alt = FakePhoto("alt", tmp_path / "missing.jpg", path_derivatives=[])
    alt.path_preview = [str(p) for p in listed]
    assert index.pick_file(alt) == (str(listed[1]), 1)

    from captioner import DEFAULT_CAPTION_MODEL, caption_id

    mod = "2024-06-01T15:30:00+00:00"
    cid = caption_id(DEFAULT_CAPTION_MODEL)
    doc = "a dog on a beach"
    stored = (mod, 0, MODEL_ID, doc, cid, doc)
    assert index.work_kind(None, mod, 0, cid, None) == "caption"
    assert index.work_kind(stored, mod, 0, cid, doc) is None
    assert index.work_kind(( "other", 0, MODEL_ID, doc, cid, doc), mod, 0, cid, doc) == "caption"
    assert index.work_kind((mod, 1, MODEL_ID, doc, cid, doc), mod, 0, cid, doc) == "caption"
    assert index.work_kind((mod, 1, MODEL_ID, doc, cid, doc), mod, 1, cid, doc) is None
    assert index.work_kind((mod, 0, "ollama:old", doc, cid, doc), mod, 0, cid, doc) == "embed"
    assert index.work_kind((mod, 0, MODEL_ID, None, None, None), mod, 0, cid, None) == "caption"
    assert index.work_kind((mod, 0, MODEL_ID, doc, "gemma3:12b@1", doc), mod, 0, cid, doc) == "caption"
    assert index.work_kind(stored, mod, 0, cid, doc + "\n\nAlbums: Trips.") == "embed"


def test_new_photo_is_embedded_with_thumbnail(ollama, library, tmp_path, capsys):
    path = write_jpeg(tmp_path / "beach.jpg", size=(900, 600), color=(20, 140, 220))
    taken = datetime(2023, 8, 4, 18, 0, tzinfo=timezone.utc)
    library.photos_list.append(
        FakePhoto(
            "beach",
            path,
            date=taken,
            labels=["Beach", "Dog"],
            location=(36.5, -121.9),
            albums=["Favorites"],
        )
    )

    index.main([])
    out = capsys.readouterr().out
    assert "1 photos in scope, 1 to caption, 0 to re-embed, 1 to score, 0 removed, 0 with no local file" in out
    assert "Caption model: gemma3:4b" in out
    assert "caption 1/1 beach" in out
    assert "Done. 1 captioned, 0 re-embedded, 1 scored, 0 failed." in out

    rows = _rows()
    assert len(rows) == 1
    uuid, stored_path, is_deriv, date_taken, date_modified, lat, lon, labels, model, blob, _ = rows[0][:11]
    assert uuid == "beach"
    assert stored_path == str(path)
    assert is_deriv == 0
    assert date_taken == taken.isoformat()
    assert date_modified == taken.isoformat()
    assert lat == pytest.approx(36.5)
    assert lon == pytest.approx(-121.9)
    assert json.loads(labels) == ["Beach", "Dog"]
    assert model == MODEL_ID
    _unit(blob)

    thumb_path = db.THUMB_DIR / "beach.jpg"
    assert thumb_path.exists()
    thumb = Image.open(thumb_path)
    assert thumb.format == "JPEG"
    assert thumb.size == (480, 320)
    assert db.VERSION_FILE.exists()

    assert rows[0][11].startswith("Test caption ")
    assert rows[0][12] == "gemma3:4b@1"
    assert "Favorites" in rows[0][16]
    assert "Beach" in rows[0][16]
    assert "Dog" in rows[0][16]
    assert "4 August 2023" in rows[0][16]
    conn = db.connect()
    try:
        indexed = conn.execute(
            "SELECT description, albums, dates FROM photos_fts WHERE uuid = ?", ("beach",)
        ).fetchone()
    finally:
        conn.close()
    assert indexed[0].startswith("Test caption ")
    assert "Favorites" in indexed[1]
    assert "2023" in indexed[2] and "august" in indexed[2]
    conn = db.connect()
    try:
        feature = conn.execute(
            "SELECT name, score, reason, model FROM photo_features WHERE uuid = ? AND name = ?",
            ("beach", "aesthetic"),
        ).fetchone()
    finally:
        conn.close()
    assert feature[0] == "aesthetic"
    assert 1 <= feature[1] <= 10
    assert feature[2].startswith("Test reason ")
    assert feature[3] == "gemma3:4b#aesthetic@2"
    assert len(_feature_calls(ollama)) == 1

    sent = _caption_calls(ollama)
    assert len(sent) == 1
    assert sent[0]["url"].startswith("http://127.0.0.1:11434/api/chat")
    assert sent[0]["json"]["model"] == "gemma3:4b"
    message = sent[0]["json"]["messages"][0]
    assert message["role"] == "user"
    assert "images" in message and "content" in message
    decoded = Image.open(io.BytesIO(base64.b64decode(message["images"][0])))
    assert decoded.format == "JPEG"
    assert max(decoded.size) == 896
    embedded = _document_embed_calls(ollama)
    assert len(embedded) == 1
    assert embedded[0]["json"]["input"][0].startswith(embedder.DOCUMENT_PREFIX)
    assert rows[0][11] in embedded[0]["json"]["input"][0]

    # A second run with nothing changed does no embedding work.
    before = len(ollama)
    index.main([])
    assert len(ollama) == before
    assert "0 to caption, 0 to re-embed" in capsys.readouterr().out


def test_edited_photo_is_reembedded(ollama, library, tmp_path):
    path = write_jpeg(tmp_path / "crop.jpg", size=(100, 80), color=(200, 10, 10))
    photo = FakePhoto("crop", path, labels=["Tree"])
    library.photos_list.append(photo)
    index.main([])
    first_thumb = (db.THUMB_DIR / "crop.jpg").read_bytes()
    first_blob = _rows()[0][9]
    first_indexed = _rows()[0][10]
    calls_after_first = len(ollama)

    photo.date_modified = photo.date + timedelta(days=3)
    write_jpeg(path, size=(100, 80), color=(10, 10, 200))
    index.main([])

    assert len(ollama) > calls_after_first
    row = _rows()[0]
    assert row[4] == photo.date_modified.isoformat()
    assert row[9] != first_blob
    assert row[10] != first_indexed
    assert (db.THUMB_DIR / "crop.jpg").read_bytes() != first_thumb
    _unit(row[9])


def test_deleted_photo_removed_except_on_album_runs(ollama, library, tmp_path):
    fav = write_jpeg(tmp_path / "fav.jpg", color=(1, 2, 3))
    other = write_jpeg(tmp_path / "other.jpg", color=(4, 5, 6))
    library.photos_list.extend([
        FakePhoto("fav", fav, albums=["Favorites"]),
        FakePhoto("other", other, albums=["Other"]),
    ])
    index.main([])
    assert {row[0] for row in _rows()} == {"fav", "other"}

    # Still in the library, just not in this album: an album run must not delete it.
    index.main(["--album", "Favorites"])
    assert {row[0] for row in _rows()} == {"fav", "other"}
    assert (db.THUMB_DIR / "other.jpg").exists()

    # Removed from the library entirely. An album run still keeps the row.
    library.photos_list = [p for p in library.photos_list if p.uuid != "other"]
    index.main(["--album", "Favorites"])
    assert {row[0] for row in _rows()} == {"fav", "other"}

    index.main([])
    assert {row[0] for row in _rows()} == {"fav"}
    assert not (db.THUMB_DIR / "other.jpg").exists()
    assert (db.THUMB_DIR / "fav.jpg").exists()
    conn = db.connect()
    try:
        left = {row[0] for row in conn.execute("SELECT uuid FROM photos_fts")}
    finally:
        conn.close()
    assert left == {"fav"}
    conn = db.connect()
    try:
        features_left = {
            row[0] for row in conn.execute("SELECT uuid FROM photo_features")
        }
    finally:
        conn.close()
    assert features_left == {"fav"}


def test_preview_upgrades_to_original(ollama, library, tmp_path):
    original = tmp_path / "original.jpg"  # not on disk yet
    small = write_jpeg(tmp_path / "small.jpg", size=(8, 8), color=(30, 30, 30))
    large = write_jpeg(tmp_path / "large.jpg", size=(120, 90), color=(30, 30, 30))
    assert large.stat().st_size > small.stat().st_size
    photo = FakePhoto("prev", original, path_derivatives=[small, large])
    library.photos_list.append(photo)

    index.main([])
    row = _rows()[0]
    assert row[0] == "prev"
    assert row[1] == str(large)
    assert row[2] == 1
    assert len(_caption_calls(ollama)) == 1

    write_jpeg(original, size=(140, 100), color=(200, 180, 20))
    index.main([])
    row = _rows()[0]
    assert row[1] == str(original)
    assert row[2] == 0
    assert len(_caption_calls(ollama)) == 2
    _unit(row[9])


def test_model_id_change_reembeds_without_a_new_caption(ollama, library, tmp_path, monkeypatch):
    library.photos_list.append(FakePhoto("m", write_jpeg(tmp_path / "m.jpg")))
    index.main([])
    assert _rows()[0][8] == MODEL_ID
    caption = _rows()[0][11]
    blob = _rows()[0][9]
    chats = len(_caption_calls(ollama))

    monkeypatch.setattr(embedder, "MODEL_ID", "ollama:replacement:256")
    index.main([])
    assert len(_caption_calls(ollama)) == chats
    assert len(_document_embed_calls(ollama)) == 2
    row = _rows()[0]
    assert row[8] == "ollama:replacement:256"
    assert row[11] == caption
    # The caption text did not change, so a deterministic embedder returns the
    # same vector. The new model id and the second embed call are the signal.
    assert row[9] == blob
    _unit(row[9])


def test_lock_stops_overlapping_run(tmp_path, capsys):
    import subprocess
    import sys
    import time

    db.DATA_DIR.mkdir(parents=True, exist_ok=True)
    ready = tmp_path / "ready"
    script = (
        "import fcntl, sys, time\n"
        "f = open(sys.argv[1], 'a+')\n"
        "fcntl.flock(f, fcntl.LOCK_EX)\n"
        "open(sys.argv[2], 'w').close()\n"
        "time.sleep(30)\n"
    )
    proc = subprocess.Popen([sys.executable, "-c", script, str(db.LOCK_FILE), str(ready)])
    try:
        for _ in range(50):
            if ready.exists():
                break
            time.sleep(0.05)
        else:
            raise AssertionError("lock holder did not start")
        result = index.main([])
    finally:
        proc.kill()
        proc.wait(timeout=5)

    assert result == {"busy": True}
    assert "Another index run is in progress; exiting." in capsys.readouterr().out
    assert not db.DB_PATH.exists()


def test_progress_survives_mid_run_crash(ollama, library, tmp_path, monkeypatch):
    from captioner import Captioner

    for i in range(4):
        library.photos_list.append(
            FakePhoto(f"p{i}", write_jpeg(tmp_path / f"p{i}.jpg", color=(i * 40, 10, 80)))
        )

    state = {"raise": True, "n": 0}
    real_extract = Captioner.extract

    def wrapped(self, image, *, include_caption, features):
        state["n"] += 1
        if state["raise"] and state["n"] >= 3:
            raise RuntimeError("simulated crash")
        return real_extract(self, image, include_caption=include_caption, features=features)

    monkeypatch.setattr(Captioner, "extract", wrapped)
    with pytest.raises(RuntimeError, match="simulated crash"):
        index.main([])

    assert {row[0] for row in _rows()} == {"p0", "p1"}
    assert (db.THUMB_DIR / "p0.jpg").exists()
    assert (db.THUMB_DIR / "p1.jpg").exists()
    # Fewer than PUBLISH_EVERY photos were committed, so search is not poked yet.
    assert not db.VERSION_FILE.exists()
    kept = _rows()[0][10]

    state["raise"] = False
    state["n"] = 0
    index.main([])
    assert {row[0] for row in _rows()} == {"p0", "p1", "p2", "p3"}
    assert _rows()[0][10] == kept  # p0 was not captioned again
    assert state["n"] == 2  # only the photos that had not landed
    assert db.VERSION_FILE.exists()


def test_ollama_unreachable_writes_nothing(ollama, library, tmp_path, monkeypatch):
    kept = write_jpeg(tmp_path / "kept.jpg", color=(8, 8, 8))
    library.photos_list.append(FakePhoto("kept", kept, albums=["Favorites"]))
    index.main([])
    version = db.VERSION_FILE.read_text()
    thumb = (db.THUMB_DIR / "kept.jpg").read_bytes()
    calls = len(ollama)

    fresh = write_jpeg(tmp_path / "fresh.jpg", color=(90, 90, 90))
    library.photos_list = [FakePhoto("fresh", fresh)]

    def down(self, url, json=None, timeout=None, **kwargs):
        raise requests.ConnectionError("refused")

    monkeypatch.setattr(requests.Session, "post", down)
    with pytest.raises(RuntimeError, match="Can't reach Ollama"):
        index.main([])

    assert [row[0] for row in _rows()] == ["kept"]
    assert (db.THUMB_DIR / "kept.jpg").read_bytes() == thumb
    assert not (db.THUMB_DIR / "fresh.jpg").exists()
    assert db.VERSION_FILE.read_text() == version
    assert len(ollama) == calls


def test_deletions_do_not_need_ollama(ollama, library, tmp_path, monkeypatch):
    library.photos_list.append(FakePhoto("gone", write_jpeg(tmp_path / "gone.jpg")))
    index.main([])
    library.photos_list.clear()

    def down(self, url, json=None, timeout=None, **kwargs):
        raise AssertionError("deleting a photo should not contact Ollama")

    monkeypatch.setattr(requests.Session, "post", down)
    index.main([])
    assert _rows() == []
    assert not (db.THUMB_DIR / "gone.jpg").exists()
    assert db.VERSION_FILE.exists()


def test_missing_and_corrupt_files(ollama, library, tmp_path, capsys):
    library.photos_list.append(FakePhoto("offline", tmp_path / "not-downloaded.jpg"))
    index.main([])
    captured = capsys.readouterr()
    assert "0 to caption, 0 to re-embed" in captured.out
    assert "1 with no local file" in captured.out
    assert _rows() == []
    assert not db.VERSION_FILE.exists()

    bad = tmp_path / "bad.jpg"
    bad.write_bytes(b"not a photo")
    library.photos_list = [FakePhoto("bad", bad)]
    index.main([])
    err = capsys.readouterr()
    assert "skip bad:" in err.err
    assert "0 captioned, 0 re-embedded, 0 scored, 1 failed." in err.out
    assert _rows() == []


def test_null_location_labels_and_missing_modified_date(ollama, library, tmp_path):
    taken = datetime(2022, 1, 9, 8, 0, tzinfo=timezone.utc)
    library.photos_list.extend([
        FakePhoto("bare", write_jpeg(tmp_path / "bare.jpg"), labels=None, location=None),
        FakePhoto(
            "coords",
            write_jpeg(tmp_path / "coords.jpg", color=(2, 2, 2)),
            location=(None, None),
            date=taken,
            date_modified=None,
        ),
    ])
    index.main([])
    rows = {row[0]: row for row in _rows()}
    assert rows["bare"][5] is None and rows["bare"][6] is None
    assert json.loads(rows["bare"][7]) == []
    # osxphotos returns (None, None) when a photo has no GPS, and date_modified can be null.
    assert rows["coords"][5] is None and rows["coords"][6] is None
    assert rows["coords"][4] == taken.isoformat()
    assert rows["coords"][3] == taken.isoformat()


def test_thumbnail_only_photo_is_indexed_then_upgraded(ollama, library, tmp_path):
    original = tmp_path / "original.jpg"  # not downloaded yet
    thumb = write_jpeg(tmp_path / "local-thumb.jpg", size=(64, 48), color=(12, 80, 200))
    photo = FakePhoto("icloud", original, path_derivatives=[])
    photo.path_thumbnail = str(thumb)
    library.photos_list.append(photo)

    index.main([])
    row = _rows()[0]
    assert row[0] == "icloud"
    assert row[1] == str(thumb)
    assert row[2] == 1
    assert (db.THUMB_DIR / "icloud.jpg").exists()
    assert len(_caption_calls(ollama)) == 1

    # The thumbnail is already captioned. A later run leaves it alone.
    index.main([])
    assert len(_caption_calls(ollama)) == 1
    assert _rows()[0][1] == str(thumb)
    assert _rows()[0][2] == 1

    write_jpeg(original, size=(400, 300), color=(200, 180, 20))
    index.main([])
    row = _rows()[0]
    assert row[1] == str(original)
    assert row[2] == 0
    assert len(_caption_calls(ollama)) == 2
    _unit(row[9])


def test_pick_file_stays_clean_on_mocks(tmp_path):
    from unittest.mock import Mock

    photo = Mock(spec=["uuid", "path", "path_edited", "hasadjustments", "path_derivatives"])
    photo.path = str(tmp_path / "missing.jpg")
    photo.path_edited = None
    photo.hasadjustments = False
    photo.path_derivatives = []
    assert index.pick_file(photo) == (None, None)


def test_metadata_is_stored_with_the_caption_and_not_sent_to_the_model(ollama, library, tmp_path):
    class Place:
        def __init__(self):
            self.name = ""
            self.names = type("Names", (), {
                "city": "Carmel-by-the-Sea",
                "state_province": "California",
                "country": "United States",
            })()

    path = write_jpeg(tmp_path / "named.jpg", color=(20, 40, 60))
    photo = FakePhoto("named", path, labels=["Beach"], albums=["Summer"])
    photo.place = Place()
    photo.persons = ["Sam", "Mina"]
    photo.title = "Low tide"
    photo.description = "Sam's favorite cove"
    photo.keywords = ["vacation"]
    library.photos_list.append(photo)
    index.main([])

    row = _rows()[0]
    assert row[13] == "Carmel-by-the-Sea, California, United States"
    assert json.loads(row[14]) == ["Summer"]
    assert json.loads(row[15]) == ["Sam", "Mina"]
    document = row[16]
    assert "Place: Carmel-by-the-Sea, California, United States" in document
    assert "People: Sam, Mina" in document
    assert "Title: Low tide" in document
    assert "Notes: Sam's favorite cove" in document
    assert "Keywords: vacation" in document
    assert "Albums: Summer" in document
    prompt = _caption_calls(ollama)[0]["json"]["messages"][0]["content"]
    assert "Sam" not in prompt
    assert "Carmel" not in prompt

    # An album rename re-embeds the same caption. The vision model stays idle.
    chats = len(_caption_calls(ollama))
    blob = row[9]
    photo.albums = ["Summer", "Trips"]
    index.main([])
    assert len(_caption_calls(ollama)) == chats
    updated = _rows()[0]
    assert updated[11] == row[11]
    assert "Trips" in updated[16]
    assert updated[9] != blob


def test_caption_model_is_configurable(ollama, library, tmp_path, monkeypatch):
    library.photos_list.append(FakePhoto("m", write_jpeg(tmp_path / "m.jpg")))
    monkeypatch.setenv("PHOTOSEARCH_CAPTION_MODEL", "gemma3:12b")
    index.main([])
    assert _rows()[0][12] == "gemma3:12b@1"
    assert _caption_calls(ollama)[-1]["json"]["model"] == "gemma3:12b"

    chats = len(_caption_calls(ollama))
    index.main(["--caption-model", "gemma3:27b"])
    assert len(_caption_calls(ollama)) == chats + 1
    assert _rows()[0][12] == "gemma3:27b@1"
    assert _caption_calls(ollama)[-1]["json"]["model"] == "gemma3:27b"


def test_already_indexed_photo_without_a_caption_is_captioned(ollama, library, tmp_path):
    import sqlite3

    path = write_jpeg(tmp_path / "legacy.jpg", color=(8, 8, 8))
    taken = datetime(2021, 5, 2, 12, 0, tzinfo=timezone.utc)
    photo = FakePhoto("legacy", path, date=taken, labels=["Tree"])
    library.photos_list.append(photo)

    db.DATA_DIR.mkdir(parents=True, exist_ok=True)
    blob = np.ones(embedder.DIM, dtype=np.float32).tobytes()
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
        ("legacy", str(path), 0, taken.isoformat(), taken.isoformat(),
         37.7, -122.4, '["Tree"]', MODEL_ID, blob, taken.isoformat()),
    )
    legacy.commit()
    legacy.close()

    index.main([])
    row = _rows()[0]
    assert row[11].startswith("Test caption ")
    assert row[12] == "gemma3:4b@1"
    assert row[9] != blob
    assert row[8] == MODEL_ID
    _unit(row[9])
    assert "Tree" in row[16]


def test_missing_caption_model_writes_nothing(ollama, library, tmp_path, monkeypatch):
    from tests.conftest import FakeResponse, raw_vector

    kept = write_jpeg(tmp_path / "kept.jpg", color=(8, 8, 8))
    library.photos_list.append(FakePhoto("kept", kept))
    index.main([])
    version = db.VERSION_FILE.read_text()
    thumb = (db.THUMB_DIR / "kept.jpg").read_bytes()

    library.photos_list.append(FakePhoto("fresh", write_jpeg(tmp_path / "fresh.jpg")))

    def post(self, url, json=None, timeout=None, **kwargs):
        if str(url).endswith("/api/show"):
            return FakeResponse("missing", status_code=404)
        embeddings = [raw_vector(item).tolist() for item in json["input"]]
        return FakeResponse({"embeddings": embeddings})

    monkeypatch.setattr(requests.Session, "post", post)
    with pytest.raises(RuntimeError, match=r"ollama pull gemma3:4b") as exc:
        index.main([])
    assert "not installed" in str(exc.value)
    assert [row[0] for row in _rows()] == ["kept"]
    assert (db.THUMB_DIR / "kept.jpg").read_bytes() == thumb
    assert not (db.THUMB_DIR / "fresh.jpg").exists()
    assert db.VERSION_FILE.read_text() == version


def test_empty_caption_is_a_per_photo_failure(ollama, library, tmp_path, monkeypatch, capsys):
    from tests.conftest import FakeResponse

    library.photos_list.append(FakePhoto("blank", write_jpeg(tmp_path / "blank.jpg")))

    def post(self, url, json=None, timeout=None, **kwargs):
        ollama.append({"url": url, "json": json, "timeout": timeout})
        if str(url).endswith("/api/show"):
            return FakeResponse({"capabilities": ["vision"]})
        if str(url).endswith("/api/chat"):
            return FakeResponse({"message": {"content": "  \n"}})
        from tests.conftest import raw_vector
        embeddings = [raw_vector(item).tolist() for item in json["input"]]
        return FakeResponse({"embeddings": embeddings})

    monkeypatch.setattr(requests.Session, "post", post)
    index.main([])
    captured = capsys.readouterr()
    assert "skip blank: empty caption" in captured.err
    assert "0 captioned, 0 re-embedded, 0 scored, 1 failed." in captured.out
    assert _rows() == []
    assert not db.VERSION_FILE.exists()


def test_missing_feature_is_scored_without_a_new_caption(ollama, library, tmp_path):
    library.photos_list.append(FakePhoto("solo", write_jpeg(tmp_path / "solo.jpg")))
    index.main([])
    captions = len(_caption_calls(ollama))
    judged = len(_feature_calls(ollama))
    conn = db.connect()
    conn.execute("DELETE FROM photo_features")
    conn.commit()
    conn.close()

    index.main([])
    assert len(_caption_calls(ollama)) == captions
    assert len(_feature_calls(ollama)) == judged + 1
    conn = db.connect()
    try:
        row = conn.execute(
            "SELECT score, reason FROM photo_features WHERE uuid = ?", ("solo",)
        ).fetchone()
    finally:
        conn.close()
    assert row[1].startswith("Test reason ")


def test_feature_prompt_change_rescores_without_a_new_caption(ollama, library, tmp_path, monkeypatch):
    import features

    library.photos_list.append(FakePhoto("solo", write_jpeg(tmp_path / "solo.jpg")))
    index.main([])
    captions = len(_caption_calls(ollama))
    judged = len(_feature_calls(ollama))
    revised = features.Feature(
        name="aesthetic",
        title="Most aesthetic",
        label="Aesthetic",
        prompt=features.AESTHETIC_PROMPT,
        prompt_version="3",
        score_type="number",
        score_min=1,
        score_max=10,
    )
    monkeypatch.setattr(features, "FEATURES", (revised,))
    index.main([])
    assert len(_caption_calls(ollama)) == captions
    assert len(_feature_calls(ollama)) == judged + 1
    conn = db.connect()
    try:
        model = conn.execute("SELECT model FROM photo_features").fetchone()[0]
    finally:
        conn.close()
    assert model == "gemma3:4b#aesthetic@3"


def test_bad_feature_json_keeps_the_caption(ollama, library, tmp_path, monkeypatch, capsys):
    from captioner import CaptionError, Captioner

    library.photos_list.append(FakePhoto("solo", write_jpeg(tmp_path / "solo.jpg")))

    def boom(self, image, *, include_caption, features):
        from features import VisionParse
        return VisionParse(
            caption="Test caption kept." if include_caption else None,
            values={},
            errors={feature.name: "no JSON object in the feature response" for feature in features},
        )

    monkeypatch.setattr(Captioner, "extract", boom)
    index.main([])
    captured = capsys.readouterr()
    assert "skip solo aesthetic: no JSON object" in captured.err
    assert _rows()[0][11].startswith("Test caption ")
    conn = db.connect()
    try:
        count = conn.execute("SELECT COUNT(*) FROM photo_features").fetchone()[0]
    finally:
        conn.close()
    assert count == 0


def test_gps_sentinels_are_stored_as_missing(ollama, library, tmp_path):
    library.photos_list.extend([
        FakePhoto("zero", write_jpeg(tmp_path / "zero.jpg"), location=(0, 0)),
        FakePhoto("gone", write_jpeg(tmp_path / "gone.jpg", color=(1, 1, 1)), location=(-180, -180)),
        FakePhoto("equator", write_jpeg(tmp_path / "eq.jpg", color=(2, 2, 2)), location=(0, 12.5)),
    ])
    index.main([])
    rows = {row[0]: row for row in _rows()}
    assert rows["zero"][5] is None and rows["zero"][6] is None
    assert rows["gone"][5] is None and rows["gone"][6] is None
    assert rows["equator"][5] == 0
    assert rows["equator"][6] == pytest.approx(12.5)


def test_locations_flag_updates_gps_without_calling_ollama(ollama, library, tmp_path, capsys):
    path = write_jpeg(tmp_path / "tokyo.jpg")
    photo = FakePhoto("tokyo", path, location=None)
    library.photos_list.append(photo)
    index.main([])
    calls = len(ollama)
    assert _rows()[0][5] is None

    photo.location = (35.68, 139.69)
    result = index.main(["--locations"])
    captured = capsys.readouterr().out
    assert "No model calls" in captured
    assert result["locations"] == 1
    assert len(ollama) == calls
    row = _rows()[0]
    assert row[5] == pytest.approx(35.68)
    assert row[6] == pytest.approx(139.69)
    # A second pass with the same point does not rewrite the row.
    again = index.main(["--locations"])
    assert again["locations"] == 0
    assert len(ollama) == calls


def test_later_index_refreshes_gps_without_recaptioning(ollama, library, tmp_path):
    path = write_jpeg(tmp_path / "london.jpg")
    photo = FakePhoto("london", path, location=None)
    library.photos_list.append(photo)
    index.main([])
    calls = len(ollama)
    photo.location = (51.5, -0.12)
    index.main([])
    assert len(_caption_calls(ollama)) == 1
    assert len(ollama) == calls
    row = _rows()[0]
    assert row[5] == pytest.approx(51.5)
    assert row[6] == pytest.approx(-0.12)


def test_search_text_flag_does_not_call_ollama(ollama, tmp_path, capsys):
    blob = np.zeros(embedder.DIM, dtype=np.float32).tobytes()
    conn = db.connect()
    try:
        conn.execute(
            """INSERT INTO photos (
                uuid, path, is_derivative, date_taken, date_modified, labels, model,
                embedding, indexed_at, description, place
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
            ("temple", "/tmp/t.jpg", 0, "2021-08-01T00:00:00+00:00", "2021-08-01T00:00:00+00:00",
             "[]", "test", blob, "2021-08-01T00:00:00+00:00", "a quiet temple", "Kyoto"),
        )
        conn.commit()
    finally:
        conn.close()
    result = index.main(["--search-text"])
    assert "No model calls" in capsys.readouterr().out
    assert ollama == []
    assert result["captioned"] == 0
    conn = db.connect()
    try:
        row = conn.execute("SELECT place, dates FROM photos_fts WHERE uuid = 'temple'").fetchone()
    finally:
        conn.close()
    assert row[0] == "Kyoto"
    assert "summer" in row[1]


def test_selection_favorites_dates_limit_and_screenshots(library, tmp_path):
    from datetime import datetime, timezone
    library.photos_list.extend([
        FakePhoto("old", write_jpeg(tmp_path / "old.jpg"), date=datetime(2019, 1, 1, tzinfo=timezone.utc), favorite=True),
        FakePhoto("new", write_jpeg(tmp_path / "new.jpg"), date=datetime(2024, 5, 1, tzinfo=timezone.utc), favorite=True),
        FakePhoto("shot", write_jpeg(tmp_path / "shot.jpg"), date=datetime(2024, 8, 1, tzinfo=timezone.utc), screenshot=True, favorite=True),
        FakePhoto("plain", write_jpeg(tmp_path / "plain.jpg"), date=datetime(2024, 6, 1, tzinfo=timezone.utc)),
    ])
    newest = index.collect_photos(index.parser().parse_args(["--favorites", "--limit", "1", "--order", "newest"]))
    assert [photo.uuid for photo in newest] == ["new"]
    dated = index.collect_photos(index.parser().parse_args(["--since", "2024-01-01", "--until", "2024-06-30"]))
    assert {photo.uuid for photo in dated} == {"new", "plain"}
    with_shots = index.collect_photos(index.parser().parse_args(["--favorites", "--include-screenshots", "--order", "oldest"]))
    assert [photo.uuid for photo in with_shots] == ["old", "new", "shot"]


def test_folder_index_reads_files_and_skips_existing(ollama, tmp_path):
    from datetime import datetime, timezone
    folder = tmp_path / "pics"
    folder.mkdir()
    older = write_jpeg(folder / "older.jpg", color=(1, 2, 3))
    newer = write_jpeg(folder / "newer.png", color=(4, 5, 6))
    write_jpeg(folder / "notes.txt".replace("notes.txt", "skip.txt"), color=(0, 0, 0))
    (folder / "skip.txt").write_text("nope")
    os_utime = __import__("os").utime
    os_utime(older, (1_600_000_000, 1_600_000_000))
    os_utime(newer, (1_700_000_000, 1_700_000_000))
    index.main(["--folder", str(folder), "--limit", "1", "--order", "newest"])
    rows = _rows()
    assert len(rows) == 1
    assert rows[0][11].startswith("Test caption ")
    calls = len(ollama)
    indexed_at = _rows()[0][10]
    index.main(["--folder", str(folder), "--limit", "1", "--order", "newest", "--skip-existing"])
    assert len(ollama) == calls
    assert len(_rows()) == 1
    assert _rows()[0][10] == indexed_at
    taken = index.read_exif(older)[0]
    assert taken is None or isinstance(taken, datetime)


def test_locations_flag_does_not_index_a_new_photo(ollama, library, tmp_path):
    library.photos_list.append(
        FakePhoto("fresh", write_jpeg(tmp_path / "fresh.jpg"), location=(48.8, 2.3))
    )
    result = index.main(["--locations"])
    assert result["locations"] == 0
    assert _rows() == []
    assert ollama == []
