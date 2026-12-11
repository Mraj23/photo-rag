import io

import numpy as np
from PIL import Image

import db
from embedder import DIM, QUERY_PREFIX
from tests.conftest import write_jpeg


def _unit(axis, value=1.0):
    vec = np.zeros(DIM, dtype=np.float32)
    vec[axis] = value
    return vec


def _insert(uuid, vec, *, path="/tmp/does-not-matter", date="2024-06-01T15:30:00+00:00", labels="[]"):
    conn = db.connect()
    try:
        conn.execute(
            "INSERT OR REPLACE INTO photos VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (uuid, path, 0, date, date, None, None, labels, "test-model",
             np.asarray(vec, dtype=np.float32).tobytes(), date),
        )
        conn.commit()
    finally:
        conn.close()


def test_empty_index_returns_no_results(client):
    import server

    assert client.get("/api/stats").json() == {"total": 0}
    response = client.get("/api/search", params={"q": "kids at the beach"})
    assert response.status_code == 200
    assert response.json() == {"total": 0, "results": []}
    assert server._embedder is None


def test_search_validation(client):
    assert client.get("/api/search").status_code == 422
    assert client.get("/api/search", params={"q": ""}).status_code == 422
    assert client.get("/api/search", params={"q": "a", "k": 501}).status_code == 422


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
    assert stats.json() == {"total": 3}

    response = client.get("/api/search", params={"q": "beach", "k": 60})
    assert response.status_code == 200
    body = response.json()
    assert body["total"] == 3
    assert [hit["uuid"] for hit in body["results"]] == ["a", "c", "b"]
    assert [hit["score"] for hit in body["results"]] == [1.0, 0.6, 0.0]
    assert body["results"][0]["labels"] == ["Beach"]
    assert body["results"][0]["date"] == "2024-01-02T00:00:00+00:00"
    assert "path" not in body["results"][0]

    top = client.get("/api/search", params={"q": "beach", "k": 1})
    assert [hit["uuid"] for hit in top.json()["results"]] == ["a"]
    assert top.json()["total"] == 3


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
            "INSERT INTO photos VALUES (?,?,?,?,?,?,?,?,?,?,?)",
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
    assert "Describe a photo" in page.text
    assert "Photo search" in page.text

    thumb = db.THUMB_DIR / "abc.jpg"
    Image.new("RGB", (12, 8), (3, 4, 5)).save(thumb, "JPEG", quality=80)
    response = client.get("/thumbs/abc.jpg")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("image/")
    assert response.content == thumb.read_bytes()

    missing = client.get("/thumbs/missing.jpg")
    assert missing.status_code == 404
