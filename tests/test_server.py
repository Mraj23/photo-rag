import io

import numpy as np
from PIL import Image

import db
from embedder import DIM, QUERY_PREFIX
from search import RRF_K
from tests.conftest import write_jpeg


def _unit(axis, value=1.0):
    vec = np.zeros(DIM, dtype=np.float32)
    vec[axis] = value
    return vec


def _insert(
    uuid,
    vec,
    *,
    path="/tmp/does-not-matter",
    date="2024-06-01T15:30:00+00:00",
    labels="[]",
    description=None,
    document=None,
    place=None,
    persons="[]",
    lat=None,
    lon=None,
):
    conn = db.connect()
    try:
        conn.execute(
            """INSERT OR REPLACE INTO photos (
                uuid, path, is_derivative, date_taken, date_modified, lat, lon, labels,
                model, embedding, indexed_at, description, place, persons, document
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (uuid, path, 0, date, date, lat, lon, labels, "test-model",
             np.asarray(vec, dtype=np.float32).tobytes(), date,
             description, place, persons, document),
        )
        if document:
            db.upsert_fts(conn, uuid, document)
        else:
            db.delete_fts(conn, uuid)
        conn.commit()
    finally:
        conn.close()


def test_empty_index_returns_no_results(client):
    import server

    stats = client.get("/api/stats").json()
    assert stats["total"] == 0
    assert stats["index"]["state"] == "idle"
    status = client.get("/api/index/status").json()
    assert status["state"] == "idle"
    assert status["started_at"] is None
    assert status["finished_at"] is None
    assert status["summary"] is None
    assert status["error"] is None
    assert status["progress"] is None
    response = client.get("/api/search", params={"q": "kids at the beach"})
    assert response.status_code == 200
    assert response.json() == {"total": 0, "excluded": 0, "results": []}
    assert server._embedder is None


def test_search_validation(client):
    assert client.get("/api/search").status_code == 422
    assert client.get("/api/search", params={"q": ""}).status_code == 422
    assert client.get("/api/search", params={"q": "a", "k": 501}).status_code == 422
    assert client.get("/api/search", params={"view": "nope"}).status_code == 422
    assert client.get("/api/search", params={"view": "wallpapers"}).status_code == 422
    assert client.get("/api/map", params={"view": "wallpapers"}).status_code == 422


def test_view_browse_is_best_first_and_hides_screenshots(client):
    import server

    _insert("plain", _unit(0), description="a street", date="2020-01-01T00:00:00+00:00")
    _insert("fine", _unit(1), description="a ridge at dusk", date="2024-06-01T00:00:00+00:00")
    _insert("shot", _unit(2), description="a settings screen")
    conn = db.connect()
    try:
        db.upsert_feature(conn, "plain", "aesthetic", "test", score=3, reason="")
        db.upsert_feature(conn, "plain", "capture", "test", category="none", flag=0)
        db.upsert_feature(conn, "fine", "aesthetic", "test", score=9, reason="Clear light.")
        db.upsert_feature(conn, "fine", "keeper", "test", score=8, reason="")
        db.upsert_feature(conn, "fine", "capture", "test", category="none", flag=0)
        db.upsert_feature(conn, "fine", "scene", "test", category="nature")
        db.upsert_feature(conn, "shot", "capture", "test", category="document", flag=1)
        db.upsert_feature(conn, "shot", "aesthetic", "test", score=10, reason="")
        conn.commit()
    finally:
        conn.close()
    db.VERSION_FILE.write_text("v-views")

    body = client.get("/api/search", params={"view": "all"}).json()
    assert [hit["uuid"] for hit in body["results"]] == ["fine", "plain"]
    assert body["total"] == 2
    assert body["results"][0]["description"] == "a ridge at dusk"
    assert server._embedder is None

    scenery = client.get("/api/search", params={"view": "scenery"}).json()
    assert [hit["uuid"] for hit in scenery["results"]] == ["fine"]

    docs = client.get("/api/search", params={"view": "captures"}).json()
    assert [hit["uuid"] for hit in docs["results"]] == ["shot"]


def test_map_plots_real_coordinates_and_hides_sentinels(client):
    import server

    _insert("sf", _unit(0), description="bridge", lat=37.78, lon=-122.42, place="San Francisco")
    _insert("paris", _unit(1), description="seine", lat=48.86, lon=2.35, place="Paris")
    _insert("none", _unit(2), description="indoors")
    _insert("nullisland", _unit(3), description="sentinel", lat=0, lon=0)
    _insert("corner", _unit(4), description="other sentinel", lat=-180, lon=-180)
    _insert("equator", _unit(5), description="gulf coast", lat=0, lon=9.5)
    _insert("receipt", _unit(6), description="receipt", lat=51.5, lon=-0.12)
    conn = db.connect()
    try:
        db.upsert_feature(conn, "receipt", "capture", "test", category="receipt", flag=1)
        db.upsert_feature(conn, "sf", "capture", "test", category="none", flag=0)
        conn.commit()
    finally:
        conn.close()
    db.VERSION_FILE.write_text("v-map")

    body = client.get("/api/map", params={"view": "all"}).json()
    plotted = {hit["uuid"]: (hit["lat"], hit["lon"]) for hit in body["results"]}
    assert set(plotted) == {"sf", "paris", "equator"}
    assert abs(plotted["sf"][0] - 37.78) < 1e-6
    assert abs(plotted["sf"][1] - -122.42) < 1e-6
    assert body["located"] == 3
    assert body["total"] == 6
    assert server._embedder is None

    docs = client.get("/api/map", params={"view": "captures"}).json()
    assert [hit["uuid"] for hit in docs["results"]] == ["receipt"]
    assert docs["total"] == 1


def test_search_ranks_by_cosine_and_stats(client, monkeypatch):
    import server

    _insert("a", _unit(0), labels='["Beach"]', date="2024-01-02T00:00:00+00:00")
    _insert("b", _unit(1), labels='["Snow"]')
    mixed = _unit(0, 0.6)
    mixed[1] = np.float32(0.8)  # 0.6^2 + 0.8^2 = 1
    _insert("c", mixed, labels='["Coast"]')
    db.VERSION_FILE.write_text("v1")

    class Stub:
        def text(self, query):
            assert query == "beach"
            return _unit(0)

    monkeypatch.setattr(server, "get_embedder", lambda: Stub())
    stats = client.get("/api/stats")
    assert stats.json()["total"] == 3

    response = client.get("/api/search", params={"q": "beach", "k": 60})
    assert response.status_code == 200
    body = response.json()
    assert body["total"] == 3
    assert [hit["uuid"] for hit in body["results"]] == ["a", "c", "b"]
    assert [hit["similarity"] for hit in body["results"]] == [1.0, 0.6, 0.0]
    assert [hit["score"] for hit in body["results"]] == [
        round(1 / (RRF_K + 1), 4),
        round(1 / (RRF_K + 2), 4),
        round(1 / (RRF_K + 3), 4),
    ]
    assert body["results"][0]["labels"] == ["Beach"]
    assert body["results"][0]["date"] == "2024-01-02T00:00:00+00:00"
    assert body["results"][0]["description"] is None
    assert body["results"][0]["persons"] == []
    assert "path" not in body["results"][0]

    top = client.get("/api/search", params={"q": "beach", "k": 1})
    assert [hit["uuid"] for hit in top.json()["results"]] == ["a"]
    assert top.json()["total"] == 3


def test_keyword_match_promotes_a_weaker_caption(client, monkeypatch):
    import server
    from search import EXACT_TIER, EXACT_VECTOR_WEIGHT, KEYWORD_WEIGHT

    _insert("a", _unit(0), description="a snowy mountain and pine trees",
            document="a snowy mountain and pine trees")
    beach = np.zeros(DIM, dtype=np.float32)
    beach[0] = np.float32(0.2)
    beach[1] = np.float32(np.sqrt(1 - 0.04))
    _insert(
        "b", beach,
        description="kids playing at the beach",
        document="kids playing at the beach",
        place="Carmel",
        persons='["Sam"]',
    )
    _insert("c", _unit(2), description="an office desk", document="an office desk")
    db.VERSION_FILE.write_text("v1")

    class Stub:
        def text(self, query):
            assert query == "beach"
            return _unit(0)

    monkeypatch.setattr(server, "get_embedder", lambda: Stub())
    body = client.get("/api/search", params={"q": "beach"}).json()
    assert [hit["uuid"] for hit in body["results"]] == ["b", "a", "c"]
    assert body["results"][0]["description"] == "kids playing at the beach"
    assert body["results"][0]["place"] == "Carmel"
    assert body["results"][0]["persons"] == ["Sam"]
    assert body["results"][0]["similarity"] == 0.2
    expected = EXACT_TIER + EXACT_VECTOR_WEIGHT / (RRF_K + 2) + KEYWORD_WEIGHT / (RRF_K + 1)
    assert body["results"][0]["score"] == round(expected, 4)
    # The best semantic match is still ahead of a photo the keywords miss.
    assert body["results"][1]["uuid"] == "a"
    assert body["results"][1]["similarity"] == 1.0


def test_search_reports_ollama_outage(client, monkeypatch):
    import requests

    _insert("only", _unit(0))
    db.VERSION_FILE.write_text("v1")

    def down(self, url, json=None, timeout=None, **kwargs):
        raise requests.ConnectionError("refused")

    monkeypatch.setattr(requests.Session, "post", down)
    response = client.get("/api/search", params={"q": "beach"})
    assert response.status_code == 503
    assert "Can't reach Ollama" in response.json()["detail"]


def test_search_applies_text_prefix(client, ollama):
    _insert("only", _unit(0))
    db.VERSION_FILE.write_text("v1")
    response = client.get("/api/search", params={"q": "snowy mountains at sunset"})
    assert response.status_code == 200
    text_inputs = [c["json"]["input"] for c in ollama if isinstance(c["json"]["input"][0], str)]
    assert text_inputs[0] == ["warmup"]
    assert text_inputs[-1] == [QUERY_PREFIX + "snowy mountains at sunset"]
    assert response.json()["total"] == 1
    assert response.json()["results"][0]["uuid"] == "only"


def test_reloads_when_version_changes(client, monkeypatch):
    import server

    _insert("a", _unit(0))
    db.VERSION_FILE.write_text("v1")

    class Stub:
        def text(self, query):
            return _unit(0)

    monkeypatch.setattr(server, "get_embedder", lambda: Stub())
    assert client.get("/api/stats").json()["total"] == 1

    # A committed row is invisible until index.version changes. Checking the
    # database mtime would be wrong under WAL, which is why the version file exists.
    _insert("b", _unit(1))
    assert client.get("/api/stats").json()["total"] == 1
    assert [hit["uuid"] for hit in client.get("/api/search", params={"q": "x"}).json()["results"]] == ["a"]

    db.VERSION_FILE.write_text("v2")
    assert client.get("/api/stats").json()["total"] == 2
    found = [hit["uuid"] for hit in client.get("/api/search", params={"q": "x"}).json()["results"]]
    assert found == ["a", "b"]


def test_stats_and_search_work_during_a_write(client, monkeypatch):
    import server

    _insert("a", _unit(0))
    db.VERSION_FILE.write_text("v1")

    class Stub:
        def text(self, query):
            return _unit(0)

    monkeypatch.setattr(server, "get_embedder", lambda: Stub())
    assert client.get("/api/stats").json()["total"] == 1

    writer = db.connect()
    try:
        writer.execute(
            """INSERT INTO photos (
                uuid, path, is_derivative, date_taken, date_modified, lat, lon, labels,
                model, embedding, indexed_at
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
            ("b", "/tmp/b.jpg", 0, None, "2024-01-01T00:00:00+00:00", None, None,
             "[]", "test-model", _unit(1).tobytes(), "2024-01-01T00:00:00+00:00"),
        )
        stats = client.get("/api/stats")
        search = client.get("/api/search", params={"q": "beach"})
        assert stats.status_code == 200
        assert stats.json()["total"] == 1
        assert search.status_code == 200
        assert [hit["uuid"] for hit in search.json()["results"]] == ["a"]
    finally:
        writer.rollback()
        writer.close()


def test_image_converts_heic_resizes_jpeg_and_404s(client, tmp_path):
    heic = tmp_path / "shot.heic"
    Image.new("RGB", (32, 24), (10, 120, 200)).save(heic, format="HEIF")
    _insert("heic-1", _unit(0), path=str(heic))

    wide = write_jpeg(tmp_path / "wide.jpg", size=(2000, 1000), color=(240, 10, 10))
    _insert("wide", _unit(1), path=str(wide))
    _insert("gone", _unit(2), path=str(tmp_path / "deleted.jpg"))
    db.VERSION_FILE.write_text("v1")

    converted = client.get("/api/image/heic-1")
    assert converted.status_code == 200
    assert converted.headers["content-type"] == "image/jpeg"
    assert converted.content[:2] == b"\xff\xd8"
    assert converted.content[4:12] != b"ftypheic"
    assert Image.open(io.BytesIO(converted.content)).size == (32, 24)

    resized = client.get("/api/image/wide")
    assert resized.status_code == 200
    assert resized.headers["content-type"] == "image/jpeg"
    assert Image.open(io.BytesIO(resized.content)).size == (1600, 800)

    missing = client.get("/api/image/does-not-exist")
    assert missing.status_code == 404
    assert missing.json()["detail"] == "Photo file not found on disk"

    deleted = client.get("/api/image/gone")
    assert deleted.status_code == 404


def test_image_reloads_when_version_changes(client, tmp_path):
    path = write_jpeg(tmp_path / "later.jpg", size=(16, 16), color=(1, 200, 1))
    db.VERSION_FILE.write_text("v1")
    import server
    assert client.get("/api/stats").json()["total"] == 0

    _insert("later", _unit(0), path=str(path))
    assert client.get("/api/image/later").status_code == 404
    db.VERSION_FILE.write_text("v2")
    response = client.get("/api/image/later")
    assert response.status_code == 200
    assert response.content[:2] == b"\xff\xd8"
    assert server._embedder is None


def test_static_and_thumbs_mounts(client):
    page = client.get("/")
    assert page.status_code == 200
    assert "text/html" in page.headers["content-type"]
    assert "Search your photos" in page.text
    assert "Photo search" in page.text

    thumb = db.THUMB_DIR / "abc.jpg"
    Image.new("RGB", (12, 8), (3, 4, 5)).save(thumb, "JPEG", quality=80)
    response = client.get("/thumbs/abc.jpg")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("image/")
    assert response.content == thumb.read_bytes()

    missing = client.get("/thumbs/missing.jpg")
    assert missing.status_code == 404
    assert 'id="indexBtn"' in page.text
    assert ">Index<" in page.text
    assert "/api/index" in page.text
    assert 'id="viewerCaption"' in page.text
    assert "photo.description" in page.text
    assert "Best shots" in page.text
    assert "Wallpapers" not in page.text
    assert "Screenshots" in page.text
    assert 'data-view="scenery"' in page.text
    assert 'data-pane="map"' in page.text
    assert "Skip photos already captioned" in page.text
    assert "Max photos" in page.text
    assert 'id="indexCancel"' in page.text
    assert "ne_110m_countries.geojson" in page.text
    assert 'createElement("mark")' in page.text
    assert "boost_aesthetic" not in page.text
    assert "columns:" in page.text
    assert ".tile img { display: block; width: 100%; height: auto; }" in page.text
    assert "aspect-ratio: 1" not in page.text
    assert "openstreetmap" not in page.text
    assert "cdn." not in page.text
    assert 'id="indexBtn"' in page.text
    world = client.get("/ne_110m_countries.geojson")
    assert world.status_code == 200
    assert "FeatureCollection" in world.text


def _wait_index(client, timeout=10):
    import time
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        last = client.get("/api/index/status").json()
        if last["state"] not in ("idle", "running"):
            return last
        time.sleep(0.02)
    raise AssertionError(f"index job did not finish: {last}")


def test_post_index_embeds_and_records_summary(client, ollama, library, tmp_path):
    from tests.conftest import FakePhoto

    fav = write_jpeg(tmp_path / "fav.jpg", color=(1, 2, 3))
    other = write_jpeg(tmp_path / "other.jpg", color=(4, 5, 6))
    library.photos_list.extend([
        FakePhoto("fav", fav, albums=["Favorites"]),
        FakePhoto("other", other),
    ])

    started = client.post("/api/index", json={"album": "Favorites"})
    assert started.status_code == 202
    assert started.json()["state"] in ("running", "succeeded")
    done = _wait_index(client)
    assert done["state"] == "succeeded"
    assert done["album"] == "Favorites"
    assert done["started_at"] and done["finished_at"]
    assert done["error"] is None
    assert "1 captioned" in done["summary"]
    assert "0 re-embedded" in done["summary"]
    assert "0 failed" in done["summary"]
    assert client.get("/api/stats").json()["total"] == 1
    assert client.get("/api/stats").json()["index"]["state"] == "succeeded"

    # The same album as a query parameter, with nothing new to embed.
    again = client.post("/api/index", params={"album": "Favorites"})
    assert again.status_code == 202
    done = _wait_index(client)
    assert done["album"] == "Favorites"
    assert "0 captioned" in done["summary"]
    assert client.get("/api/stats").json()["total"] == 1

    full = client.post("/api/index")
    assert full.status_code == 202
    done = _wait_index(client)
    assert done["state"] == "succeeded"
    assert done["album"] is None
    assert "1 captioned" in done["summary"]
    assert client.get("/api/stats").json()["total"] == 2


def test_post_index_reports_errors(client, library, tmp_path, monkeypatch):
    import requests
    from tests.conftest import FakePhoto

    library.photos_list.append(FakePhoto("x", write_jpeg(tmp_path / "x.jpg")))

    def down(self, url, json=None, timeout=None, **kwargs):
        raise requests.ConnectionError("refused")

    monkeypatch.setattr(requests.Session, "post", down)
    response = client.post("/api/index")
    assert response.status_code == 202
    done = _wait_index(client)
    assert done["state"] == "failed"
    assert "Can't reach Ollama" in done["error"]
    assert done["finished_at"]
    assert done["summary"] is None
    assert client.get("/api/stats").json()["total"] == 0


def test_post_index_rejects_overlapping_runs(client, monkeypatch):
    import threading
    import index

    started = threading.Event()
    release = threading.Event()

    def block(argv=None, on_progress=None):
        on_progress(1, 4, "abc", 2.5)
        started.set()
        assert release.wait(5)
        return {
            "busy": False,
            "seen": 2,
            "captioned": 2,
            "reembedded": 0,
            "scored": 0,
            "failed": 0,
            "removed": 0,
            "unavailable": 0,
        }

    monkeypatch.setattr(index, "main", block)
    try:
        first = client.post("/api/index", json={"album": "Favorites"})
        assert first.status_code == 202
        body = first.json()
        assert body["state"] == "running"
        assert body["album"] == "Favorites"
        assert body["started_at"]
        assert body["finished_at"] is None
        assert started.wait(5)
        running = client.get("/api/index/status").json()
        assert running["progress"] == {
            "done": 1, "total": 4, "uuid": "abc", "seconds": 2.5,
        }

        second = client.post("/api/index")
        assert second.status_code == 409
        assert second.json()["detail"] == "An index job is already running"
        status = client.get("/api/index/status").json()
        assert status["state"] == "running"
        assert status["finished_at"] is None
        assert client.get("/api/stats").json()["index"]["state"] == "running"
    finally:
        release.set()

    done = _wait_index(client)
    assert done["state"] == "succeeded"
    assert done["finished_at"]
    assert done["error"] is None
    assert "2 captioned" in done["summary"]
    assert done["progress"] is None


def test_index_settings_preview_and_cancel(client, library, tmp_path, monkeypatch):
    import threading
    import time
    import index
    from tests.conftest import FakePhoto

    library.photos_list.extend([
        FakePhoto("fav", write_jpeg(tmp_path / "fav.jpg"), favorite=True, albums=["Trip"]),
        FakePhoto("other", write_jpeg(tmp_path / "other.jpg"), albums=["Other"]),
    ])
    catalog = client.get("/api/library").json()
    assert catalog["available"] is True
    assert catalog["favorites"] == 1
    names = {item["name"]: item["count"] for item in catalog["albums"]}
    assert names["Trip"] == 1 and names["Other"] == 1

    preview = client.post("/api/index/preview", json={
        "source": "favorites", "limit": 200, "order": "newest", "skip_existing": True,
    })
    assert preview.status_code == 200
    body = preview.json()
    assert body["count"] == 1
    assert body["will_caption"] == 1
    assert body["measured"] is False
    assert body["model"] == "gemma3:4b"
    assert body["minutes"] == round(body["will_caption"] * body["seconds_each"] / 60, 1)

    monkeypatch.setattr(index, "main", lambda argv=None, on_progress=None: {
        "busy": False, "seen": 1, "captioned": 1, "reembedded": 0, "scored": 0,
        "failed": 0, "removed": 0, "unavailable": 0,
    })
    saved = client.post("/api/index", json={
        "source": "albums", "albums": ["Trip"], "limit": 50, "order": "oldest",
        "skip_existing": True, "include_screenshots": False, "since": "", "until": "", "folder": "",
    })
    assert saved.status_code == 202
    _wait_index(client)
    settings = client.get("/api/index/settings").json()
    assert settings["source"] == "albums"
    assert settings["albums"] == ["Trip"]
    assert settings["limit"] == 50
    assert settings["skip_existing"] is True

    started = threading.Event()

    def block(argv=None, on_progress=None):
        started.set()
        while not index._cancel.is_set():
            time.sleep(0.01)
        return {
            "busy": False, "seen": 1, "captioned": 0, "reembedded": 0, "scored": 0,
            "failed": 0, "removed": 0, "unavailable": 0, "cancelled": True,
        }

    monkeypatch.setattr(index, "main", block)
    assert client.post("/api/index", json={"source": "library", "limit": 10}).status_code == 202
    assert started.wait(5)
    assert client.post("/api/index/cancel").status_code == 200
    stopped = _wait_index(client)
    assert stopped["state"] == "cancelled"
    assert client.post("/api/index/cancel").status_code == 409


def test_post_index_rejects_lock_held_by_cli(client, tmp_path):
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
        response = client.post("/api/index")
        assert response.status_code == 409
        assert response.json()["detail"] == "An index job is already running"
        status = client.get("/api/index/status").json()
        assert status["state"] == "idle"
        assert status["error"] is None
    finally:
        proc.kill()
        proc.wait(timeout=5)


def test_post_index_rejects_a_bad_body(client):
    assert client.post(
        "/api/index",
        content=b"null",
        headers={"content-type": "application/json"},
    ).status_code == 422
    assert client.post("/api/index", json={"album": 3}).status_code == 422
    assert client.post("/api/index", content=b"not-json").status_code == 422
    assert client.get("/api/index/status").json()["state"] == "idle"


def test_image_falls_back_to_cached_thumbnail(client, ollama, library, tmp_path):
    import index
    from tests.conftest import FakePhoto

    source = tmp_path / "evicted.jpg"  # full photo is not on disk
    preview = write_jpeg(tmp_path / "preview.jpg", size=(80, 40), color=(20, 30, 40))
    photo = FakePhoto("cloud", source, path_derivatives=[])
    photo.path_thumbnail = str(preview)
    library.photos_list.append(photo)
    index.main([])

    preview.unlink()
    response = client.get("/api/image/cloud")
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/jpeg"
    assert response.content == (db.THUMB_DIR / "cloud.jpg").read_bytes()

    # A thumb file for a UUID that was never indexed is not a photo.
    stray = db.THUMB_DIR / "stray.jpg"
    Image.new("RGB", (4, 4), (1, 1, 1)).save(stray, "JPEG")
    unknown = client.get("/api/image/stray")
    assert unknown.status_code == 404
    assert unknown.json()["detail"] == "Photo file not found on disk"

    (db.THUMB_DIR / "cloud.jpg").unlink()
    gone = client.get("/api/image/cloud")
    assert gone.status_code == 404


def test_feature_browse_sorts_by_score(client):
    listed = client.get("/api/features")
    assert listed.status_code == 200
    aesthetic = listed.json()["features"][0]
    assert aesthetic["name"] == "aesthetic"
    assert aesthetic["title"] == "Most aesthetic"
    assert aesthetic["score_type"] == "number"

    _insert("low", _unit(0), description="flat daylight", document="a desk")
    _insert("high", _unit(1), description="warm window light", document="a portrait")
    _insert("unscored", _unit(2), description="not judged", document="a cat")
    conn = db.connect()
    try:
        db.upsert_feature(conn, "low", "aesthetic", "test", score=3, reason="Flat light and a crowded frame.")
        db.upsert_feature(conn, "high", "aesthetic", "test", score=9, reason="Strong light and a simple subject.")
        conn.commit()
    finally:
        conn.close()
    db.VERSION_FILE.write_text("v-features")

    body = client.get("/api/features/aesthetic").json()
    assert body["title"] == "Most aesthetic"
    assert body["scored"] == 2
    assert body["total"] == 3
    assert [hit["uuid"] for hit in body["results"]] == ["high", "low"]
    assert body["results"][0]["feature_score"] == 9
    assert body["results"][0]["feature_reason"] == "Strong light and a simple subject."
    assert body["results"][0]["description"] == "warm window light"
    assert client.get("/api/features/nope").status_code == 404


def test_min_aesthetic_filters_before_ranking(client, monkeypatch):
    import server

    _insert("plain", _unit(0), description="a snapshot", document="a snapshot of a street")
    _insert("print", _unit(1), description="a careful portrait", document="a careful portrait")
    conn = db.connect()
    try:
        db.upsert_feature(conn, "plain", "aesthetic", "test", score=2, reason="Harsh flash.")
        db.upsert_feature(conn, "print", "aesthetic", "test", score=9, reason="Soft light.")
        conn.commit()
    finally:
        conn.close()
    db.VERSION_FILE.write_text("v-filter")

    class Stub:
        def text(self, query):
            return _unit(0)

    monkeypatch.setattr(server, "get_embedder", lambda: Stub())
    # Without the filter the street snapshot wins on cosine.
    open_search = client.get("/api/search", params={"q": "street"}).json()
    assert [hit["uuid"] for hit in open_search["results"]] == ["plain", "print"]
    assert open_search["results"][0]["features"]["aesthetic"]["score"] == 2

    filtered = client.get("/api/search", params={"q": "street", "min_aesthetic": 8}).json()
    assert filtered["total"] == 1
    assert filtered["excluded"] == 1
    assert [hit["uuid"] for hit in filtered["results"]] == ["print"]

    none = client.get("/api/search", params={"q": "street", "min_aesthetic": 10})
    assert none.status_code == 200
    assert none.json()["results"] == []
    assert client.get("/api/search", params={"q": "street", "min_aesthetic": 0}).status_code == 422
    assert client.get("/api/search", params={"q": "street", "min_aesthetic": 11}).status_code == 422


def test_search_hides_screenshots_unless_asked(client, monkeypatch):
    import server

    _insert("photo", _unit(0), description="a beach", document="a beach")
    _insert("shot", _unit(1), description="a settings screen", document="wifi password on screen")
    conn = db.connect()
    try:
        db.upsert_feature(
            conn, "photo", "capture", "test", category="none", flag=0,
            detail='{"category": "none"}',
        )
        db.upsert_feature(
            conn, "shot", "capture", "test", category="screenshot", flag=1,
            detail='{"category": "screenshot"}',
        )
        conn.commit()
    finally:
        conn.close()
    db.VERSION_FILE.write_text("v-capture")

    class Stub:
        def text(self, query):
            return _unit(0)

    monkeypatch.setattr(server, "get_embedder", lambda: Stub())
    hidden = client.get("/api/search", params={"q": "screen"}).json()
    assert [hit["uuid"] for hit in hidden["results"]] == ["photo"]
    shown = client.get("/api/search", params={"q": "screen", "capture": "any"}).json()
    assert {hit["uuid"] for hit in shown["results"]} == {"photo", "shot"}
    only = client.get("/api/search", params={"q": "screen", "capture": "none"}).json()
    assert [hit["uuid"] for hit in only["results"]] == ["photo"]
    assert only["excluded"] == 1


def test_technical_tab_is_lowest_first_and_scene_chips_filter(client):
    _insert("soft", _unit(0), description="blurry", document="blurry trees")
    _insert("sharp", _unit(1), description="crisp", document="crisp trees")
    _insert("meal", _unit(2), description="dinner", document="dinner")
    conn = db.connect()
    try:
        db.upsert_feature(conn, "soft", "technical", "test", score=2, reason="Blurry.", detail="{}")
        db.upsert_feature(conn, "sharp", "technical", "test", score=9, reason="Sharp.", detail="{}")
        db.upsert_feature(
            conn, "meal", "scene", "test", category="food", detail='{"category": "food"}',
        )
        db.upsert_feature(
            conn, "soft", "scene", "test", category="nature", detail='{"category": "nature"}',
        )
        conn.commit()
    finally:
        conn.close()
    db.VERSION_FILE.write_text("v-tabs")

    technical = client.get("/api/features/technical").json()
    assert technical["sort"] == "asc"
    assert [hit["uuid"] for hit in technical["results"]] == ["soft", "sharp"]
    nature = client.get("/api/features/scene", params={"category": "nature"}).json()
    assert [hit["uuid"] for hit in nature["results"]] == ["soft"]
    food = client.get("/api/features/scene", params={"category": "food"}).json()
    assert [hit["uuid"] for hit in food["results"]] == ["meal"]
