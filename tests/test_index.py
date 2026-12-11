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
from embedder import MODEL_ID, Embedder
from tests.conftest import FakePhoto, write_jpeg


def _rows():
    conn = db.connect()
    try:
        return conn.execute(
            "SELECT uuid, path, is_derivative, date_taken, date_modified, lat, lon, "
            "labels, model, embedding, indexed_at FROM photos ORDER BY uuid"
        ).fetchall()
    finally:
        conn.close()


def _unit(blob):
    vec = np.frombuffer(blob, dtype=np.float32)
    assert vec.shape == (embedder.DIM,)
    assert np.all(np.isfinite(vec))
    assert abs(float(np.linalg.norm(vec)) - 1.0) < 1e-5
    return vec


def _image_calls(ollama):
    return [c for c in ollama if isinstance(c["json"]["input"][0], dict)]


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

    mod = "2024-06-01T15:30:00+00:00"
    assert index.needs_work(None, mod, 0) is True
    assert index.needs_work((mod, 0, MODEL_ID), mod, 0) is False
    assert index.needs_work(("other", 0, MODEL_ID), mod, 0) is True
    assert index.needs_work((mod, 1, MODEL_ID), mod, 0) is True
    assert index.needs_work((mod, 1, MODEL_ID), mod, 1) is False
    assert index.needs_work((mod, 0, "ollama:old"), mod, 0) is True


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
    assert "1 photos in scope, 1 to embed, 0 removed, 0 with no local file" in out
    assert "Done. 1 embedded, 0 failed." in out

    rows = _rows()
    assert len(rows) == 1
    uuid, stored_path, is_deriv, date_taken, date_modified, lat, lon, labels, model, blob, _ = rows[0]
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

    sent = _image_calls(ollama)
    assert len(sent) == 1
    assert set(sent[0]["json"]["input"][0]) == {"image"}
    assert embedder.QUERY_PREFIX not in sent[0]["json"]["input"][0]["image"]
    decoded = Image.open(io.BytesIO(base64.b64decode(sent[0]["json"]["input"][0]["image"])))
    assert max(decoded.size) <= 768

    # A second run with nothing changed does no embedding work.
    before = len(ollama)
    index.main([])
    assert len(ollama) == before
    assert "0 to embed" in capsys.readouterr().out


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


def test_preview_upgrades_to_original(ollama, library, tmp_path):
    original = tmp_path / "original.jpg"  # not on disk yet
    small = write_jpeg(tmp_path / "small.jpg", size=(8, 8), color=(30, 30, 30))
    large = write_jpeg(tmp_path / "large.jpg", size=(120, 90), color=(30, 30, 30))
    assert large.stat().st_size > small.stat().st_size
    photo = FakePhoto("prev", original, path_derivatives=[small, large])
    library.photos_list.append(photo)

    index.main([])
    uuid, path, is_deriv, *_ = _rows()[0]
    assert uuid == "prev"
    assert path == str(large)
    assert is_deriv == 1
    assert len(_image_calls(ollama)) == 1

    write_jpeg(original, size=(140, 100), color=(200, 180, 20))
    index.main([])
    _, path, is_deriv, *_, blob, _ = _rows()[0]
    assert path == str(original)
    assert is_deriv == 0
    assert len(_image_calls(ollama)) == 2
    _unit(blob)


def test_model_id_change_reembeds(ollama, library, tmp_path, monkeypatch):
    library.photos_list.append(FakePhoto("m", write_jpeg(tmp_path / "m.jpg")))
    index.main([])
    assert _rows()[0][8] == MODEL_ID
    calls = len(ollama)

    monkeypatch.setattr(embedder, "MODEL_ID", "ollama:replacement:256")
    index.main([])
    assert len(ollama) > calls
    assert _rows()[0][8] == "ollama:replacement:256"
    _unit(_rows()[0][9])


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
    for i in range(4):
        library.photos_list.append(
            FakePhoto(f"p{i}", write_jpeg(tmp_path / f"p{i}.jpg", color=(i * 40, 10, 80)))
        )
    monkeypatch.setattr(index, "BATCH_SIZE", 2)

    state = {"raise": True, "n": 0}
    real_images = Embedder.images

    def wrapped(self, images):
        state["n"] += 1
        if state["raise"] and state["n"] >= 2:
            raise RuntimeError("simulated crash")
        return real_images(self, images)

    monkeypatch.setattr(Embedder, "images", wrapped)
    with pytest.raises(RuntimeError, match="simulated crash"):
        index.main([])

    assert {row[0] for row in _rows()} == {"p0", "p1"}
    assert (db.THUMB_DIR / "p0.jpg").exists()
    assert (db.THUMB_DIR / "p1.jpg").exists()
    assert not db.VERSION_FILE.exists()
    kept = _rows()[0][10]

    state["raise"] = False
    state["n"] = 0
    index.main([])
    assert {row[0] for row in _rows()} == {"p0", "p1", "p2", "p3"}
    assert _rows()[0][10] == kept  # p0 was not embedded again
    assert state["n"] == 1  # only the remaining batch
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
    assert "0 to embed" in captured.out
    assert "1 with no local file" in captured.out
    assert _rows() == []
    assert not db.VERSION_FILE.exists()

    bad = tmp_path / "bad.jpg"
    bad.write_bytes(b"not a photo")
    library.photos_list = [FakePhoto("bad", bad)]
    index.main([])
    err = capsys.readouterr()
    assert "skip bad:" in err.err
    assert "0 embedded, 1 failed." in err.out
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
    uuid, path, is_deriv, *_ = _rows()[0]
    assert uuid == "icloud"
    assert path == str(thumb)
    assert is_deriv == 1
    assert (db.THUMB_DIR / "icloud.jpg").exists()
    assert len(_image_calls(ollama)) == 1

    # The thumbnail is already embedded. A later run leaves it alone.
    index.main([])
    assert len(_image_calls(ollama)) == 1
    assert _rows()[0][1] == str(thumb)
    assert _rows()[0][2] == 1

    write_jpeg(original, size=(400, 300), color=(200, 180, 20))
    index.main([])
    _, path, is_deriv, *_, blob, _ = _rows()[0]
    assert path == str(original)
    assert is_deriv == 0
    assert len(_image_calls(ollama)) == 2
    _unit(blob)


def test_pick_file_stays_clean_on_mocks(tmp_path):
    from unittest.mock import Mock

    photo = Mock(spec=["uuid", "path", "path_edited", "hasadjustments", "path_derivatives"])
    photo.path = str(tmp_path / "missing.jpg")
    photo.path_edited = None
    photo.hasadjustments = False
    photo.path_derivatives = []
    assert index.pick_file(photo) == (None, None)
