import io
import base64

import pytest
import requests
from PIL import Image

import captioner
from captioner import CAPTION_PX, CaptionError, Captioner, resolve_model
from tests.conftest import FakeResponse


def test_resolve_model_prefers_the_cli_then_the_environment(monkeypatch):
    monkeypatch.delenv("PHOTOSEARCH_CAPTION_MODEL", raising=False)
    assert resolve_model(None) == "gemma3:4b"
    assert resolve_model("  ") == "gemma3:4b"
    monkeypatch.setenv("PHOTOSEARCH_CAPTION_MODEL", "gemma3:12b")
    assert resolve_model(None) == "gemma3:12b"
    assert resolve_model("gemma3:27b") == "gemma3:27b"


def test_caption_sends_a_local_image_and_strips_a_label(monkeypatch):
    calls = []

    def post(self, url, json=None, timeout=None, **kwargs):
        calls.append({"url": url, "json": json, "timeout": timeout})
        if url.endswith("/api/show"):
            return FakeResponse({"capabilities": ["vision"]})
        return FakeResponse({
            "message": {"content": '{"caption": "Caption: a red door at dusk."}'},
        })

    monkeypatch.setattr(requests.Session, "post", post)
    model = Captioner("gemma3:4b")
    text = model.caption(Image.new("RGB", (2000, 1000), (180, 20, 20)))

    assert text == "a red door at dusk."
    assert calls[0]["url"] == "http://127.0.0.1:11434/api/show"
    assert calls[0]["json"] == {"model": "gemma3:4b"}
    chat = calls[1]
    assert chat["url"] == "http://127.0.0.1:11434/api/chat"
    assert chat["json"]["model"] == "gemma3:4b"
    assert chat["json"]["stream"] is False
    assert chat["json"]["options"]["temperature"] == 0.2
    assert chat["timeout"] == captioner.CAPTION_TIMEOUT
    image = chat["json"]["messages"][0]["images"][0]
    decoded = Image.open(io.BytesIO(base64.b64decode(image)))
    assert decoded.format == "JPEG"
    assert max(decoded.size) == CAPTION_PX
    assert "do not guess anyone's name" in chat["json"]["messages"][0]["content"]


def test_missing_model_names_the_pull_command(monkeypatch):
    def post(self, url, json=None, timeout=None, **kwargs):
        return FakeResponse("no such model", status_code=404)

    monkeypatch.setattr(requests.Session, "post", post)
    with pytest.raises(RuntimeError, match=r"ollama pull gemma3:12b") as exc:
        Captioner("gemma3:12b")
    assert "not installed" in str(exc.value)


def test_show_connection_error_names_ollama(monkeypatch):
    def post(self, url, json=None, timeout=None, **kwargs):
        raise requests.ConnectionError("refused")

    monkeypatch.setattr(requests.Session, "post", post)
    with pytest.raises(RuntimeError, match="Can't reach Ollama") as exc:
        Captioner()
    assert "127.0.0.1:11434" in str(exc.value)
    assert exc.value.__cause__ is None


def test_timeout_skips_one_photo_and_a_dropped_connection_aborts(monkeypatch):
    def show_ok(self, url, json=None, timeout=None, **kwargs):
        if url.endswith("/api/show"):
            return FakeResponse({"capabilities": ["vision"]})
        raise requests.Timeout("slow")

    monkeypatch.setattr(requests.Session, "post", show_ok)
    model = Captioner()
    with pytest.raises(CaptionError, match="timed out"):
        model.caption(Image.new("RGB", (8, 8), "red"))

    def drop(self, url, json=None, timeout=None, **kwargs):
        if url.endswith("/api/show"):
            return FakeResponse({"capabilities": ["vision"]})
        raise requests.ConnectionError("reset")

    monkeypatch.setattr(requests.Session, "post", drop)
    model = Captioner()
    with pytest.raises(RuntimeError, match="Can't reach Ollama"):
        model.caption(Image.new("RGB", (8, 8), "blue"))


def test_empty_and_http_errors_are_per_photo(monkeypatch):
    mode = {"status": 200, "content": ""}

    def post(self, url, json=None, timeout=None, **kwargs):
        if url.endswith("/api/show"):
            return FakeResponse({"capabilities": ["vision"]})
        if mode["status"] != 200:
            return FakeResponse("busy", status_code=mode["status"])
        return FakeResponse({"message": {"content": mode["content"]}})

    monkeypatch.setattr(requests.Session, "post", post)
    model = Captioner()
    with pytest.raises(CaptionError, match="empty caption"):
        model.caption(Image.new("RGB", (8, 8), "red"))
    mode["content"] = "Caption:"
    with pytest.raises(CaptionError, match="empty caption"):
        model.caption(Image.new("RGB", (8, 8), "red"))
    mode["status"] = 500
    with pytest.raises(CaptionError, match="Ollama returned 500"):
        model.caption(Image.new("RGB", (8, 8), "red"))
