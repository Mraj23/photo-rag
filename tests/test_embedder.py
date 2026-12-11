import base64
import io

import numpy as np
import pytest
import requests
from PIL import Image

from embedder import DIM, QUERY_PREFIX, SEND_PX, Embedder, load_image
from tests.conftest import FakeResponse, raw_vector


def test_text_prefix_and_request_shape(ollama):
    embedder = Embedder()
    vec = embedder.text("kids at the beach")

    assert ollama[0]["json"]["input"] == ["warmup"]
    body = ollama[1]["json"]
    assert body["input"] == [QUERY_PREFIX + "kids at the beach"]
    assert body["model"] == "embeddinggemma-2:440m"
    assert body["dimensions"] == DIM
    assert body["keep_alive"] == "10m"
    assert ollama[1]["timeout"] == 300
    assert ollama[1]["url"].endswith("/api/embed")
    assert vec.shape == (DIM,)
    assert abs(float(np.linalg.norm(vec)) - 1.0) < 1e-5


def test_images_have_no_prefix_and_are_shrunk(ollama):
    embedder = Embedder()
    image = Image.new("RGB", (2000, 1000), (12, 80, 200))
    vecs = embedder.images([image])

    sent = ollama[-1]["json"]["input"]
    assert len(sent) == 1
    assert set(sent[0]) == {"image"}
    assert QUERY_PREFIX not in sent[0]["image"]
    decoded = Image.open(io.BytesIO(base64.b64decode(sent[0]["image"])))
    assert decoded.format == "JPEG"
    assert max(decoded.size) == SEND_PX
    assert decoded.size == (768, 384)
    assert vecs.shape == (1, DIM)
    assert abs(float(np.linalg.norm(vecs[0])) - 1.0) < 1e-5


def test_vectors_are_renormalized(monkeypatch):
    def post(self, url, json=None, timeout=None, **kwargs):
        n = len(json["input"])
        embeddings = []
        for i in range(n):
            row = [0.0] * DIM
            row[i] = float(i + 3)  # non-unit, non-zero
            embeddings.append(row)
        return FakeResponse({"embeddings": embeddings})

    monkeypatch.setattr(requests.Session, "post", post)
    embedder = Embedder()
    out = embedder.images([Image.new("RGB", (8, 8), "red"), Image.new("RGB", (8, 8), "blue")])
    assert out.shape == (2, DIM)
    np.testing.assert_allclose(out[0, 0], 1.0, atol=1e-5)
    np.testing.assert_allclose(np.linalg.norm(out, axis=1), [1.0, 1.0], atol=1e-5)
    assert np.all(np.isfinite(out))


def test_zero_vector_stays_finite(monkeypatch):
    def post(self, url, json=None, timeout=None, **kwargs):
        embeddings = [[0.0] * DIM for _ in json["input"]]
        return FakeResponse({"embeddings": embeddings})

    monkeypatch.setattr(requests.Session, "post", post)
    embedder = Embedder()
    vec = embedder.text("anything")
    assert vec.shape == (DIM,)
    assert np.all(vec == 0)
    assert np.all(np.isfinite(vec))


def test_connection_error_names_ollama(monkeypatch):
    def post(self, url, json=None, timeout=None, **kwargs):
        raise requests.ConnectionError("refused")

    monkeypatch.setattr(requests.Session, "post", post)
    with pytest.raises(RuntimeError, match="Can't reach Ollama") as exc:
        Embedder()
    assert "http://127.0.0.1:11434/api/embed" in str(exc.value)
    assert exc.value.__cause__ is None


def test_non_200_is_reported(monkeypatch):
    def post(self, url, json=None, timeout=None, **kwargs):
        return FakeResponse("model missing", status_code=500)

    monkeypatch.setattr(requests.Session, "post", post)
    with pytest.raises(RuntimeError, match="Ollama returned 500"):
        Embedder()


def test_exif_orientation_is_applied(tmp_path):
    path = tmp_path / "turned.jpg"
    image = Image.new("RGB", (100, 40), (255, 0, 0))
    exif = Image.Exif()
    exif[274] = 6  # orientation: rotate 90 CW, width and height swap
    image.save(path, exif=exif)
    opened = load_image(str(path))
    assert opened.mode == "RGB"
    assert opened.size == (40, 100)


def test_load_image_reads_heic(tmp_path):
    path = tmp_path / "shot.heic"
    Image.new("RGB", (32, 24), (10, 120, 200)).save(path, format="HEIF")
    opened = load_image(str(path))
    assert opened.mode == "RGB"
    assert opened.size == (32, 24)
    # File is closed; the decoded image still has pixels.
    assert opened.getpixel((0, 0))[1] > 50


def test_raw_vector_helper_is_not_unit_length():
    vec = raw_vector("warmup")
    assert abs(float(np.linalg.norm(vec)) - 1.0) > 0.1
