import hashlib
import json as jsonlib
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import db
from embedder import DIM


class FakeResponse:
    def __init__(self, payload, status_code=200):
        self.status_code = status_code
        self._payload = payload
        self.text = payload if isinstance(payload, str) else jsonlib.dumps(payload)

    def json(self):
        if not isinstance(self._payload, (dict, list)):
            raise ValueError("response is not JSON")
        return self._payload


def raw_vector(item, dim=DIM):
    """Deterministic non-unit vector for one Ollama input."""
    if isinstance(item, dict):
        material = item.get("image", "").encode()
    else:
        material = str(item).encode()
    seed = int.from_bytes(hashlib.sha256(material).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    return rng.standard_normal(dim).astype(np.float32) * np.float32(4)


_UNSET = object()


class FakePhoto:
    def __init__(
        self,
        uuid,
        path,
        *,
        date=None,
        date_modified=_UNSET,
        labels=None,
        location=(37.7, -122.4),
        hasadjustments=False,
        path_edited=None,
        path_derivatives=None,
        albums=None,
        favorite=False,
        screenshot=False,
    ):
        self.uuid = uuid
        self.path = str(path) if path is not None else None
        self.date = datetime(2024, 6, 1, 15, 30, tzinfo=timezone.utc) if date is None else date
        self.date_modified = self.date if date_modified is _UNSET else date_modified
        self.labels = labels
        self.location = location
        self.hasadjustments = hasadjustments
        self.path_edited = str(path_edited) if path_edited else None
        self.path_derivatives = [str(p) for p in (path_derivatives or [])]
        self.albums = list(albums or [])
        self.favorite = favorite
        self.screenshot = screenshot


class FakeLibrary:
    def __init__(self):
        self.photos_list = []

    def photos(self, movies=False, albums=None, **kwargs):
        found = list(self.photos_list)
        if albums:
            names = set(albums)
            found = [p for p in found if names.intersection(p.albums)]
        return found


def write_jpeg(path, size=(80, 60), color=(200, 40, 40)):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path, "JPEG", quality=90)
    return path


@pytest.fixture(scope="session", autouse=True)
def _real_data_dir_untouched():
    real = Path.home() / "Library" / "Application Support" / "PhotoSearch"
    existed = real.exists()
    yield
    if not existed:
        assert not real.exists(), "a test wrote to the real PhotoSearch data directory"


@pytest.fixture(autouse=True)
def patched_paths(tmp_path, monkeypatch):
    data = tmp_path / "PhotoSearch"
    monkeypatch.setattr(db, "DATA_DIR", data)
    monkeypatch.setattr(db, "DB_PATH", data / "photosearch.db")
    monkeypatch.setattr(db, "THUMB_DIR", data / "thumbs")
    monkeypatch.setattr(db, "VERSION_FILE", data / "index.version")
    monkeypatch.setattr(db, "LOCK_FILE", data / "index.lock")
    return data


@pytest.fixture
def ollama(monkeypatch):
    calls = []

    def post(self, url, json=None, timeout=None, **kwargs):
        calls.append({"url": url, "json": json, "timeout": timeout})
        if url.rstrip("/").endswith("/api/show"):
            return FakeResponse({
                "model": (json or {}).get("model"),
                "capabilities": ["completion", "vision"],
            })
        if url.rstrip("/").endswith("/api/chat"):
            messages = (json or {}).get("messages") or []
            images = []
            content = ""
            for message in messages:
                images.extend(message.get("images") or [])
                if isinstance(message.get("content"), str):
                    content += message["content"]
            material = images[0] if images else ""
            digest = hashlib.sha256(material.encode()).hexdigest()[:12]
            if "Look at this photo and reply with one JSON object" in content:
                score = 1 + (int(digest[:2], 16) % 10)
                payload = {}
                if "Describe this photo so it can be found later" in content:
                    payload["caption"] = (
                        f"Test caption {digest}. Two people walking a dog on a beach "
                        "at sunset, calm mood."
                    )
                if "How aesthetically pleasing" in content:
                    payload["aesthetic"] = {"score": score, "reason": f"Test reason {digest}."}
                if "technical quality" in content:
                    payload["technical"] = {
                        "score": max(1, score - 1),
                        "reason": f"Clean enough {digest}.",
                    }
                if "meaningful moment" in content:
                    payload["keeper"] = {
                        "score": score,
                        "reason": f"Worth another look {digest}.",
                    }
                if "whiteboard" in content and "screenshot" in content:
                    payload["capture"] = {"category": "none"}
                if "couple means two people" in content:
                    payload["people"] = {
                        "count": "couple", "pose": "candid", "energy": "calm",
                    }
                if "food, nature, city" in content:
                    payload["scene"] = {"category": "nature"}
                reply = jsonlib.dumps(payload)
            elif content.startswith("How aesthetically"):
                score = 1 + (int(digest[:2], 16) % 10)
                reply = jsonlib.dumps({
                    "score": score,
                    "reason": f"Test reason {digest}.",
                })
            else:
                reply = (
                    f"Test caption {digest}. Two people walking a dog on a beach "
                    "at sunset, calm mood."
                )
            return FakeResponse({"message": {"role": "assistant", "content": reply}})
        embeddings = [raw_vector(item).tolist() for item in json["input"]]
        return FakeResponse({"embeddings": embeddings})

    monkeypatch.setattr("requests.Session.post", post)
    return calls


@pytest.fixture
def library(monkeypatch):
    import osxphotos

    lib = FakeLibrary()
    monkeypatch.setattr(osxphotos, "PhotosDB", lambda *a, **k: lib)
    return lib


@pytest.fixture
def client(patched_paths):
    import importlib

    import server

    importlib.reload(server)
    from fastapi.testclient import TestClient

    with TestClient(server.app) as test_client:
        yield test_client
    # The data-dir monkeypatch is undone after this fixture. A job still
    # running here would fall through to the real PhotoSearch directory.
    server.index_job.join(timeout=10)
    if server.index_job.alive():
        raise RuntimeError("index job still running after the test")
