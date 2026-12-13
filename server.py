import io
import json
import threading
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles

import db
import index as index_mod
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


def _now():
    return datetime.now(timezone.utc).isoformat()


def format_index_summary(result):
    seen = result["seen"]
    scope = "1 photo" if seen == 1 else f"{seen} photos"
    missing = result["unavailable"]
    missing_text = "1 with no local file" if missing == 1 else f"{missing} with no local file"
    return (
        f"{scope} in scope, {result['embedded']} embedded, "
        f"{result['failed']} failed, {result['removed']} removed, {missing_text}"
    )


class IndexJob:
    """One on-demand indexing run, started from the API and tracked in memory.

    The file lock inside `index.main` still stops a CLI run and this job from
    overlapping. The in-memory state is what makes a second POST return 409
    immediately, including on macOS where `flock` is per-process and would not
    see this job's lock as taken.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._state = "idle"
        self._started_at = None
        self._finished_at = None
        self._album = None
        self._summary = None
        self._error = None
        self._thread = None

    def snapshot(self):
        with self._lock:
            return {
                "state": self._state,
                "started_at": self._started_at,
                "finished_at": self._finished_at,
                "album": self._album,
                "summary": self._summary,
                "error": self._error,
            }

    def start(self, album):
        with self._lock:
            if self._state == "running":
                return False
            # Only probe the file lock while this process is not the holder.
            if index_mod.lock_held():
                return False
            self._state = "running"
            self._started_at = _now()
            self._finished_at = None
            self._album = album
            self._summary = None
            self._error = None
            thread = threading.Thread(
                target=self._execute, args=(album,), name="photosearch-index", daemon=True
            )
            self._thread = thread
        thread.start()
        return True

    def _execute(self, album):
        argv = ["--album", album] if album else []
        try:
            result = index_mod.main(argv)
        except Exception as exc:
            traceback.print_exc()
            self._finish("failed", error=str(exc))
            return
        if not isinstance(result, dict) or result.get("busy"):
            self._finish("failed", error="Another index run is in progress; exiting.")
            return
        self._finish("succeeded", summary=format_index_summary(result))

    def _finish(self, state, summary=None, error=None):
        with self._lock:
            self._state = state
            self._finished_at = _now()
            self._summary = summary
            self._error = error

    def join(self, timeout=None):
        with self._lock:
            thread = self._thread
        if thread is not None:
            thread.join(timeout)

    def alive(self):
        with self._lock:
            thread = self._thread
        return thread is not None and thread.is_alive()


index_job = IndexJob()


@app.get("/api/stats")
def stats():
    index = get_index()
    index.refresh_if_changed()
    return {"total": len(index.meta), "index": index_job.snapshot()}


@app.post("/api/index", status_code=202)
async def start_index(request: Request, album: str | None = Query(default=None)):
    """Start an indexing run and return without waiting for it to finish."""
    raw = await request.body()
    if raw.strip():
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            raise HTTPException(422, "Request body must be JSON") from None
        if not isinstance(data, dict):
            raise HTTPException(422, "Request body must be a JSON object")
        if "album" in data and data["album"] is not None:
            if not isinstance(data["album"], str):
                raise HTTPException(422, "album must be a string")
            album = data["album"]
    if isinstance(album, str):
        album = album.strip() or None
    else:
        album = None
    if not index_job.start(album):
        raise HTTPException(409, "An index job is already running")
    return index_job.snapshot()


@app.get("/api/index/status")
def index_status():
    return index_job.snapshot()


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
    if uuid not in index.paths:
        raise HTTPException(404, "Photo file not found on disk")
    path = index.paths[uuid]  # only paths from our own DB, never user input
    if path and Path(path).is_file():
        im = load_image(path)
        im.thumbnail((1600, 1600))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=88)
        return Response(buf.getvalue(), media_type="image/jpeg")
    # The original can disappear after indexing when iCloud evicts it. The
    # thumbnail written at index time is still local.
    thumb = (db.THUMB_DIR / f"{uuid}.jpg").resolve()
    if thumb.is_file() and thumb.parent == db.THUMB_DIR.resolve():
        return Response(thumb.read_bytes(), media_type="image/jpeg")
    raise HTTPException(404, "Photo file not found on disk")


def mount_files():
    """Mount thumbs and the frontend. The thumbs directory has to exist first:
    StaticFiles rejects a missing directory, including on a first launch before
    any index run."""
    db.DATA_DIR.mkdir(parents=True, exist_ok=True)
    db.THUMB_DIR.mkdir(exist_ok=True)
    app.mount("/thumbs", StaticFiles(directory=db.THUMB_DIR), name="thumbs")
    app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")


mount_files()
