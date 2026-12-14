import os
import re

import requests

import features as feature_mod
from embedder import jpeg_base64
from features import Feature, VisionParse, parse_vision_response

OLLAMA_HOST = "http://127.0.0.1:11434"
CHAT_URL = f"{OLLAMA_HOST}/api/chat"
SHOW_URL = f"{OLLAMA_HOST}/api/show"

# Smallest Gemma 3 tag that accepts images. gemma3:270m and gemma3:1b are
# text-only. Confirmed on the Ollama library: gemma3:4b is text + image.
DEFAULT_CAPTION_MODEL = "gemma3:4b"
# Bump when CAPTION_PROMPT changes so the next run re-captions.
PROMPT_VERSION = "1"
# gemma3's vision encoder is 896px. Larger JPEGs are thrown away by Ollama.
CAPTION_PX = 896
CAPTION_TIMEOUT = 180
MAX_CAPTION_CHARS = 2000

CAPTION_PROMPT = """Describe this photo so it can be found later by someone searching a personal photo library.

Write 2 to 4 sentences of plain prose covering:
- the main subjects, and how many people are visible (use a word such as "none", "one", or "three"; do not guess anyone's name)
- what the people or animals are doing
- the setting and the notable objects
- any text that is clearly readable, quoted exactly
- the time of day and the mood, when the picture shows them

Describe only what is visible. Do not add a title, a list, or a preamble."""

_LABEL = re.compile(r"^(caption|description)\s*:\s*", re.IGNORECASE)


class CaptionError(Exception):
    """This photo could not be captioned. Other photos should still be indexed."""


def resolve_model(override: str | None = None) -> str:
    """CLI flag, then PHOTOSEARCH_CAPTION_MODEL, then the default tag."""
    if override is not None and override.strip():
        return override.strip()
    env = os.environ.get("PHOTOSEARCH_CAPTION_MODEL", "").strip()
    return env or DEFAULT_CAPTION_MODEL


def caption_id(model: str) -> str:
    return f"{model}@{PROMPT_VERSION}"


def _clean_caption(text: str) -> str:
    text = (text or "").strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        text = text[1:-1].strip()
    text = _LABEL.sub("", text, count=1).strip()
    if len(text) > MAX_CAPTION_CHARS:
        text = text[:MAX_CAPTION_CHARS].rstrip()
    return text


def _message_text(payload) -> str:
    if not isinstance(payload, dict):
        return ""
    message = payload.get("message") or {}
    if not isinstance(message, dict):
        return ""
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
        return "\n".join(parts)
    return ""


class Captioner:
    def __init__(self, model: str | None = None, timeout: float = CAPTION_TIMEOUT):
        self.model = model or resolve_model()
        self.timeout = timeout
        self.session = requests.Session()
        self._check()

    def _check(self):
        """Fail before any photo is written if Ollama or the vision model is missing."""
        try:
            response = self.session.post(
                SHOW_URL, json={"model": self.model}, timeout=30
            )
        except requests.ConnectionError:
            raise RuntimeError(
                f"Can't reach Ollama at {SHOW_URL}. Open the Ollama app or run `ollama serve`."
            ) from None
        if response.status_code == 404:
            raise RuntimeError(
                f"Caption model {self.model} is not installed. Run `ollama pull {self.model}`."
            )
        if response.status_code != 200:
            raise RuntimeError(
                f"Ollama returned {response.status_code}: {response.text[:300]}"
            )

    def _complete(self, prompt: str, image, num_predict: int) -> str:
        payload = {
            "model": self.model,
            "messages": [{
                "role": "user",
                "content": prompt,
                "images": [jpeg_base64(image, CAPTION_PX)],
            }],
            "stream": False,
            "keep_alive": "30m",
            "options": {"temperature": 0.2, "num_predict": num_predict},
        }
        try:
            response = self.session.post(CHAT_URL, json=payload, timeout=self.timeout)
        except requests.ConnectionError:
            raise RuntimeError(
                f"Can't reach Ollama at {CHAT_URL}. Open the Ollama app or run `ollama serve`."
            ) from None
        except requests.Timeout:
            raise CaptionError(f"timed out after {self.timeout:.0f}s") from None
        if response.status_code != 200:
            raise CaptionError(
                f"Ollama returned {response.status_code}: {response.text[:200]}"
            )
        try:
            body = response.json()
        except ValueError as exc:
            raise CaptionError(f"Ollama caption response was not JSON: {exc}") from None
        return _message_text(body)

    def extract(self, image, *, include_caption: bool, features: list[Feature]) -> VisionParse:
        """One vision call for the caption and whichever features are due."""
        asked = [feature for feature in features if not feature.derived]
        prompt = feature_mod.build_vision_prompt(
            include_caption=include_caption,
            features=asked,
            caption_prompt=CAPTION_PROMPT,
        )
        limit = 240 + (480 if include_caption else 0) + 140 * len(asked)
        raw = self._complete(prompt, image, num_predict=min(limit, 900))
        parsed = parse_vision_response(raw, include_caption=include_caption, features=asked)
        if parsed.caption:
            parsed.caption = _clean_caption(parsed.caption)
            if not parsed.caption:
                parsed.errors["caption"] = "empty caption"
        return parsed

    def caption(self, image) -> str:
        parsed = self.extract(image, include_caption=True, features=[])
        if not parsed.caption:
            raise CaptionError("empty caption")
        return parsed.caption
