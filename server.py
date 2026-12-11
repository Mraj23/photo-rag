import io
import json
import threading
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles

import db
from embedder import DIM, Embedder, load_image

app = FastAPI()
STATIC_DIR = Path(__file__).parent / "static"

# Created on first use so importing this module does not contact Ollama
# and tests can redirect db paths before anything is loaded.
_embedder = None
_index = None
_init_lock = threading.Lock()


class VectorIndex:
    def __init__(self):
        self.lock = threading.Lock()
        self.version = None
        self.meta = []
        self.paths = {}
        self.matrix = np.zeros((0, DIM), dtype=np.float32)
        self.load()

    def _current_version(self):
        return db.VERSION_FILE.read_text() if db.VERSION_FILE.exists() else ""

    def load(self):
        conn = db.connect()
        rows = conn.execute(
            "SELECT uuid, date_taken, labels, path, embedding FROM photos"
        ).fetchall()
        conn.close()
        self.meta = [
            {"uuid": u, "date": d, "labels": json.loads(l or "[]")}
            for u, d, l, _, _ in rows
        ]
        self.paths = {u: p for u, _, _, p, _ in rows}
        self.matrix = (
            np.vstack([np.frombuffer(e, dtype=np.float32) for *_, e in rows])
            if rows else np.zeros((0, DIM), dtype=np.float32)
        )
        self.version = self._current_version()

    def refresh_if_changed(self):
        with self.lock:
            if self._current_version() != self.version:
                self.load()


def get_embedder() -> Embedder:
    global _embedder
    if _embedder is None:
        with _init_lock:
            if _embedder is None:
                _embedder = Embedder()
    return _embedder


def get_index() -> VectorIndex:
    global _index
    if _index is None:
        with _init_lock:
            if _index is None:
                _index = VectorIndex()
    return _index


@app.get("/api/stats")
def stats():
    index = get_index()
    index.refresh_if_changed()
    return {"total": len(index.meta)}


@app.get("/api/search")
def search(q: str = Query(..., min_length=1, max_length=200), k: int = Query(60, le=500)):
    index = get_index()
    index.refresh_if_changed()
    n = len(index.meta)
    if n == 0:
        return {"total": 0, "results": []}
    try:
        query = get_embedder().text(q)
    except RuntimeError as exc:
        # Same message the indexer raises. A generic 500 hides it from the page.
        raise HTTPException(503, str(exc)) from None
    scores = index.matrix @ query
    k = min(k, n)
    top = np.argpartition(-scores, k - 1)[:k]
    top = top[np.argsort(-scores[top])]
    return {
        "total": n,
        "results": [{**index.meta[i], "score": round(float(scores[i]), 4)} for i in top],
    }


@app.get("/api/image/{uuid}")
def image(uuid: str):
    index = get_index()
    index.refresh_if_changed()
    path = index.paths.get(uuid)  # only paths from our own DB, never user input
    if not path or not Path(path).exists():
        raise HTTPException(404, "Photo file not found on disk")
    im = load_image(path)
    im.thumbnail((1600, 1600))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=88)
    return Response(buf.getvalue(), media_type="image/jpeg")


def mount_files():
    """Mount thumbs and the frontend. The thumbs directory has to exist first:
    StaticFiles rejects a missing directory, including on a first launch before
    any index run."""
    db.DATA_DIR.mkdir(parents=True, exist_ok=True)
    db.THUMB_DIR.mkdir(exist_ok=True)
    app.mount("/thumbs", StaticFiles(directory=db.THUMB_DIR), name="thumbs")
    app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")


mount_files()
