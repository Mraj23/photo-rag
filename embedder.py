import base64
import io

import numpy as np
import pillow_heif
import requests
from PIL import Image, ImageOps

pillow_heif.register_heif_opener()  # lets Pillow open iPhone HEIC files

OLLAMA_URL = "http://127.0.0.1:11434/api/embed"
MODEL = "embeddinggemma-2:440m"
DIM = 768                      # 512 or 256 also work (Matryoshka); changing it re-embeds
# `doc1` is the document-prefix generation. Bump it if DOCUMENT_PREFIX changes
# so rows embedded with the previous prefix are rewritten.
MODEL_ID = f"ollama:{MODEL}:{DIM}:doc1"
QUERY_PREFIX = "task: search result | query: "
DOCUMENT_PREFIX = "title: none | text: "


def load_image(path: str) -> Image.Image:
    """Open any supported format, apply EXIF rotation, return RGB."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        rgb = im.convert("RGB")
        rgb.load()
    return rgb


def jpeg_base64(im: Image.Image, max_px: int, quality: int = 90) -> str:
    im = im.copy()
    im.thumbnail((max_px, max_px))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _normalize(vecs: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    # A zero vector has no direction. Dividing by zero would store NaNs.
    safe = np.where(norms == 0, 1.0, norms)
    return vecs / safe


class Embedder:
    def __init__(self, timeout: float = 300):
        self.session = requests.Session()
        self.timeout = timeout
        self._embed(["warmup"])  # fail fast if Ollama is down or the model is missing

    def _embed(self, inputs: list) -> np.ndarray:
        try:
            r = self.session.post(
                OLLAMA_URL,
                json={"model": MODEL, "input": inputs, "dimensions": DIM, "keep_alive": "10m"},
                timeout=self.timeout,
            )
        except requests.ConnectionError:
            raise RuntimeError(
                f"Can't reach Ollama at {OLLAMA_URL}. Open the Ollama app or run `ollama serve`."
            ) from None
        if r.status_code != 200:
            raise RuntimeError(f"Ollama returned {r.status_code}: {r.text[:300]}")
        vecs = np.asarray(r.json()["embeddings"], dtype=np.float32)
        return _normalize(vecs)

    def documents(self, texts: list[str]) -> np.ndarray:
        """Embed caption documents. Same vector space as `text`, different prefix."""
        return self._embed([DOCUMENT_PREFIX + text for text in texts])

    def text(self, query: str) -> np.ndarray:
        return self._embed([QUERY_PREFIX + query])[0]
