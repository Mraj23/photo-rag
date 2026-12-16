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
import features as features_mod
import index as index_mod
import search as ranking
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
            "SELECT uuid, date_taken, labels, path, embedding, description, place, persons, lat, lon "
            "FROM photos"
        ).fetchall()
        feature_rows = conn.execute(
            "SELECT uuid, name, score, reason, detail, category, flag FROM photo_features"
        ).fetchall()
        conn.close()
        by_photo = {}
        for uuid, name, score, reason, detail, category, flag in feature_rows:
            try:
                payload = json.loads(detail) if detail else {}
            except (TypeError, json.JSONDecodeError):
                payload = {}
            if not isinstance(payload, dict):
                payload = {}
            by_photo.setdefault(uuid, {})[name] = {
                "score": score,
                "reason": reason or "",
                "category": category,
                "flag": None if flag is None else bool(flag),
                "detail": payload,
            }
        self.meta = []
        self.paths = {}
        vectors = []
        for uuid, taken, labels, path, embedding, description, place, persons, lat, lon in rows:
            try:
                people = json.loads(persons or "[]")
            except (TypeError, json.JSONDecodeError):
                people = []
            if not isinstance(people, list):
                people = []
            lat, lon = index_mod.clean_coordinates(lat, lon)
            self.meta.append({
                "uuid": uuid,
                "date": taken,
                "labels": json.loads(labels or "[]"),
                "description": description,
                "place": place,
                "persons": [name for name in people if isinstance(name, str)],
                "lat": lat,
                "lon": lon,
                "features": by_photo.get(uuid, {}),
            })
            self.paths[uuid] = path
            vectors.append(np.frombuffer(embedding, dtype=np.float32))
        self.matrix = (
            np.vstack(vectors) if vectors else np.zeros((0, DIM), dtype=np.float32)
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
        f"{scope} in scope, {result['captioned']} captioned, "
        f"{result['reembedded']} re-embedded, {result['scored']} scored, "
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
        self._progress = None
        self._thread = None

    def snapshot(self):
        with self._lock:
            started = self._started_at
            state = self._state
            progress = self._progress
            body = {
                "state": state,
                "started_at": started,
                "finished_at": self._finished_at,
                "album": self._album,
                "summary": self._summary,
                "error": self._error,
                "progress": progress,
            }
        elapsed = None
        eta = None
        if started and state == "running":
            try:
                began = datetime.fromisoformat(started)
                elapsed = round((datetime.now(timezone.utc) - began).total_seconds(), 1)
            except ValueError:
                elapsed = None
            if progress and progress.get("total") is not None:
                average, _measured = db.caption_average()
                eta = round(max(0, progress["total"] - progress["done"]) * average, 1)
        body["elapsed"] = elapsed
        body["eta"] = eta
        return body

    def start(self, argv, album=None):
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
            self._progress = None
            thread = threading.Thread(
                target=self._execute, args=(list(argv),), name="photosearch-index", daemon=True
            )
            self._thread = thread
        thread.start()
        return True

    def cancel(self):
        with self._lock:
            running = self._state == "running"
        if not running:
            return False
        index_mod.request_cancel()
        return True

    def _execute(self, argv):
        def on_progress(done, total, uuid, seconds):
            with self._lock:
                self._progress = {
                    "done": done,
                    "total": total,
                    "uuid": uuid,
                    "seconds": round(float(seconds), 2),
                }

        try:
            result = index_mod.main(argv, on_progress=on_progress)
        except Exception as exc:
            traceback.print_exc()
            self._finish("failed", error=str(exc))
            return
        if not isinstance(result, dict) or result.get("busy"):
            self._finish("failed", error="Another index run is in progress; exiting.")
            return
        if result.get("cancelled"):
            self._finish("cancelled", summary=format_index_summary(result))
            return
        self._finish("succeeded", summary=format_index_summary(result))

    def _finish(self, state, summary=None, error=None):
        with self._lock:
            self._state = state
            self._finished_at = _now()
            self._summary = summary
            self._error = error
            self._progress = None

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


DEFAULT_INDEX_SETTINGS = {
    "source": "favorites",
    "albums": [],
    "folder": "",
    "since": "",
    "until": "",
    "limit": 200,
    "order": "newest",
    "include_screenshots": False,
    "skip_existing": True,
}


def _stored_settings():
    conn = db.connect()
    try:
        raw = db.app_get(conn, "index_settings")
    finally:
        conn.close()
    if not raw:
        return dict(DEFAULT_INDEX_SETTINGS)
    try:
        saved = json.loads(raw)
    except json.JSONDecodeError:
        return dict(DEFAULT_INDEX_SETTINGS)
    if not isinstance(saved, dict):
        return dict(DEFAULT_INDEX_SETTINGS)
    merged = dict(DEFAULT_INDEX_SETTINGS)
    merged.update({key: saved[key] for key in DEFAULT_INDEX_SETTINGS if key in saved})
    return merged


def _save_settings(settings):
    conn = db.connect()
    try:
        db.app_set(conn, "index_settings", json.dumps(settings))
        conn.commit()
    finally:
        conn.close()


def _argv_from_settings(data, album_query=None):
    """Translate a panel or a legacy album request into CLI flags."""
    data = dict(data or {})
    if album_query and "source" not in data and "album" not in data:
        data["album"] = album_query
    argv = []
    label = None
    source = data.get("source")
    if source == "favorites":
        argv.append("--favorites")
        label = "Favorites"
    elif source == "folder":
        folder = data.get("folder")
        if not isinstance(folder, str) or not folder.strip():
            raise HTTPException(422, "folder is required")
        argv.extend(["--folder", folder.strip()])
        label = folder.strip()
    elif source == "albums":
        names = data.get("albums") or []
        if isinstance(names, str):
            names = [names]
        if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
            raise HTTPException(422, "albums must be a list of strings")
        clean = [name.strip() for name in names if name.strip()]
        for name in clean:
            argv.extend(["--album", name])
        label = ", ".join(clean) or None
    elif "album" in data and data["album"] is not None:
        if not isinstance(data["album"], str):
            raise HTTPException(422, "album must be a string")
        name = data["album"].strip()
        if name:
            argv.extend(["--album", name])
            label = name
    elif source not in (None, "", "library"):
        raise HTTPException(422, "source must be favorites, albums, folder, or library")
    if data.get("since"):
        if not isinstance(data["since"], str):
            raise HTTPException(422, "since must be a date")
        argv.extend(["--since", data["since"].strip()])
    if data.get("until"):
        if not isinstance(data["until"], str):
            raise HTTPException(422, "until must be a date")
        argv.extend(["--until", data["until"].strip()])
    if data.get("limit") not in (None, ""):
        try:
            limit = int(data["limit"])
        except (TypeError, ValueError):
            raise HTTPException(422, "limit must be an integer") from None
        if limit < 1 or limit > 100000:
            raise HTTPException(422, "limit must be from 1 to 100000")
        argv.extend(["--limit", str(limit)])
    if data.get("order"):
        if data["order"] not in ("newest", "oldest", "random"):
            raise HTTPException(422, "order must be newest, oldest, or random")
        argv.extend(["--order", data["order"]])
    if data.get("skip_existing"):
        argv.append("--skip-existing")
    if data.get("include_screenshots"):
        argv.append("--include-screenshots")
    return argv, label


@app.get("/api/library")
def library():
    return index_mod.library_catalog()


@app.get("/api/index/settings")
def index_settings():
    return _stored_settings()


@app.post("/api/index/preview")
async def index_preview(request: Request):
    raw = await request.body()
    try:
        data = json.loads(raw) if raw.strip() else {}
    except json.JSONDecodeError:
        raise HTTPException(422, "Request body must be JSON") from None
    if not isinstance(data, dict):
        raise HTTPException(422, "Request body must be a JSON object")
    argv, _label = _argv_from_settings(data)
    try:
        return index_mod.preview_selection(index_mod.parser().parse_args(argv))
    except RuntimeError as exc:
        raise HTTPException(422, str(exc)) from None


@app.post("/api/index/cancel")
def cancel_index():
    if not index_job.cancel():
        raise HTTPException(409, "No index job is running")
    return index_job.snapshot()


@app.post("/api/index", status_code=202)
async def start_index(request: Request, album: str | None = Query(default=None)):
    """Start an indexing run and return without waiting for it to finish."""
    raw = await request.body()
    data = {}
    if raw.strip():
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            raise HTTPException(422, "Request body must be JSON") from None
        if not isinstance(data, dict):
            raise HTTPException(422, "Request body must be a JSON object")
    argv, label = _argv_from_settings(data, album)
    if data.get("source"):
        _save_settings({**DEFAULT_INDEX_SETTINGS, **{key: data[key] for key in DEFAULT_INDEX_SETTINGS if key in data}})
    if not index_job.start(argv, label):
        raise HTTPException(409, "An index job is already running")
    return index_job.snapshot()


@app.get("/api/index/status")
def index_status():
    return index_job.snapshot()


def _feature_score(item, name):
    got = (item.get("features") or {}).get(name)
    if not got or got.get("score") is None:
        return None
    return got["score"]


@app.get("/api/features")
def feature_list():
    return {"features": [feature.as_public() for feature in features_mod.FEATURES]}


def _has_feature(item, name):
    return name in (item.get("features") or {})


def _feature_sort_key(item, feature):
    got = item["features"][feature.name]
    if feature.sort_by:
        primary = _feature_score(item, feature.sort_by)
        primary = primary if primary is not None else 0
    elif feature.score_type == "number":
        primary = got.get("score") if got.get("score") is not None else 0
    else:
        primary = 0
    if feature.sort == "asc":
        return (primary, item["uuid"])
    return (-primary, item["uuid"])


def _tokens(values: list[str] | None, allowed: set[str], label: str) -> set[str]:
    found = set()
    for value in values or []:
        for part in str(value).split(","):
            token = part.strip().lower()
            if not token:
                continue
            if token not in allowed:
                raise HTTPException(422, f"{label} must be one of {', '.join(sorted(allowed))}")
            found.add(token)
    return found


def _filters_from(
    min_aesthetic, min_technical, min_keeper,
    scene, people, pose, energy, capture, wallpaper,
) -> ranking.Filters:
    mins = {}
    for name, value in (
        ("aesthetic", min_aesthetic),
        ("technical", min_technical),
        ("keeper", min_keeper),
    ):
        if value is not None:
            mins[name] = float(value)
    scenes = _tokens(scene, set(features_mod.SCENE.categories), "scene")
    counts = _tokens(people, set(features_mod.PEOPLE.categories), "people")
    poses = _tokens(pose, {"candid", "posed", "mixed", "none"}, "pose")
    energies = _tokens(energy, {"calm", "lively", "intense"}, "energy")
    capture_allowed = set(features_mod.CAPTURE.categories) | {"any"}
    chosen = _tokens(capture, capture_allowed, "capture")
    captures = None
    capture_default = True
    if "any" in chosen:
        capture_default = False
    elif chosen:
        captures = frozenset(chosen)
        capture_default = False
    return ranking.Filters(
        min_scores=mins,
        scenes=frozenset(scenes),
        people=frozenset(counts),
        poses=frozenset(poses),
        energies=frozenset(energies),
        captures=None if captures is None else frozenset(captures),
        capture_default=capture_default,
        wallpaper=bool(wallpaper),
    )


def _boosts_from(boost_aesthetic, boost_technical, boost_keeper) -> dict:
    boosts = {}
    for name, value in (
        ("aesthetic", boost_aesthetic),
        ("technical", boost_technical),
        ("keeper", boost_keeper),
    ):
        if value is None:
            continue
        if value < 0 or value > 1:
            raise HTTPException(422, f"boost_{name} must be from 0 to 1")
        if value > 0:
            boosts[name] = float(value)
    return boosts


@app.get("/api/features/{name}")
def feature_browse(
    name: str,
    k: int = Query(60, le=500),
    category: str | None = Query(default=None),
    min_aesthetic: float | None = Query(default=None, ge=1, le=10),
    min_technical: float | None = Query(default=None, ge=1, le=10),
    min_keeper: float | None = Query(default=None, ge=1, le=10),
    scene: list[str] = Query(default=[]),
    people: list[str] = Query(default=[]),
    pose: list[str] = Query(default=[]),
    energy: list[str] = Query(default=[]),
    capture: list[str] = Query(default=[]),
    wallpaper: bool = Query(default=False),
):
    feature = features_mod.by_name(name)
    if feature is None:
        raise HTTPException(404, "Unknown feature")
    index = get_index()
    index.refresh_if_changed()
    filters = _filters_from(
        min_aesthetic, min_technical, min_keeper,
        scene, people, pose, energy, capture, wallpaper,
    )
    # The capture tab exists to list screenshots and documents. The search
    # default that hides those must not empty this tab.
    if feature.name == "capture" and not capture:
        filters.capture_default = False
    kept, excluded = ranking.apply_filters(index.meta, filters)
    ranked = [item for item in kept if _has_feature(item, name)]
    if feature.flagged_only:
        ranked = [
            item for item in ranked
            if item["features"][name].get("flag")
            or (
                item["features"][name].get("category")
                not in (None, "none")
                and feature.score_type == "category"
            )
        ]
    if category:
        wanted = category.strip().lower()
        ranked = [
            item for item in ranked
            if (item["features"][name].get("category") or "").lower() == wanted
        ]
    ranked.sort(key=lambda item: _feature_sort_key(item, feature))
    results = []
    for item in ranked[:k]:
        got = item["features"][name]
        results.append({
            **item,
            "feature_score": got.get("score"),
            "feature_reason": got.get("reason") or "",
            "feature_category": got.get("category"),
            "feature_flag": got.get("flag"),
            "feature_detail": got.get("detail") or {},
        })
    return {
        "feature": name,
        "title": feature.title,
        "label": feature.label,
        "score_type": feature.score_type,
        "sort": feature.sort,
        "categories": list(feature.categories),
        "total": len(index.meta),
        "scored": len(ranked),
        "excluded": excluded,
        "results": results,
    }


def _public_hit(item):
    """Fields the page shows. Ranking numbers stay available for the API."""
    return {
        "uuid": item["uuid"],
        "date": item.get("date"),
        "place": item.get("place"),
        "description": item.get("description"),
        "labels": item.get("labels") or [],
        "persons": item.get("persons") or [],
    }


@app.get("/api/search")
def search(
    q: str | None = Query(default=None, max_length=200),
    view: str | None = Query(default=None),
    k: int = Query(60, le=500),
    min_aesthetic: float | None = Query(default=None, ge=1, le=10),
    min_technical: float | None = Query(default=None, ge=1, le=10),
    min_keeper: float | None = Query(default=None, ge=1, le=10),
    scene: list[str] = Query(default=[]),
    people: list[str] = Query(default=[]),
    pose: list[str] = Query(default=[]),
    energy: list[str] = Query(default=[]),
    capture: list[str] = Query(default=[]),
    wallpaper: bool = Query(default=False),
    boost_aesthetic: float | None = Query(default=None),
    boost_technical: float | None = Query(default=None),
    boost_keeper: float | None = Query(default=None),
):
    index = get_index()
    index.refresh_if_changed()
    text = (q or "").strip()
    if view is not None and view not in ranking.VIEWS:
        raise HTTPException(422, "view must be one of " + ", ".join(ranking.VIEWS))
    if not text and view is None:
        raise HTTPException(422, "q is required")
    if view is not None and not text:
        chosen = [item for item in index.meta if ranking.in_view(item, view)]
        chosen.sort(key=ranking.browse_key)
        return {
            "total": len(chosen),
            "excluded": 0,
            "view": view,
            "results": [
                {**_public_hit(item), "score": None, "similarity": None}
                for item in chosen[:k]
            ],
        }
    if view is not None:
        pool = [item for item in index.meta if ranking.in_view(item, view)]
        if not pool:
            return {"total": 0, "excluded": 0, "view": view, "results": []}
        fused = _hybrid(index, pool, text, len(pool))
        return {"total": len(pool), "excluded": 0, "view": view, "results": fused[:k]}
    filters = _filters_from(
        min_aesthetic, min_technical, min_keeper,
        scene, people, pose, energy, capture, wallpaper,
    )
    meta, excluded = ranking.apply_filters(index.meta, filters)
    n = len(meta)
    if n == 0:
        return {"total": 0, "excluded": excluded, "results": []}
    # Keyword lookup hits SQLite and does not touch the in-memory matrix, so a
    # caption run can commit rows without blocking this request.
    fused = _hybrid(index, meta, text, n)
    boosts = _boosts_from(boost_aesthetic, boost_technical, boost_keeper)
    ranked = ranking.apply_boosts(fused, boosts)[:k]
    return {
        "total": n,
        "excluded": excluded,
        "results": ranked,
    }


def _ranked_in_view(index, view, text):
    """Photos in a category, best first. A text query uses the default fusion."""
    chosen = [item for item in index.meta if ranking.in_view(item, view)]
    if not text:
        chosen.sort(key=ranking.browse_key)
        return chosen
    if not chosen:
        return []
    return _hybrid(index, chosen, text, len(chosen))


def _hybrid(index, meta, text, limit):
    """Caption cosine plus the field-weighted keyword index."""
    parsed = ranking.prepare(text)
    by_uuid = {item["uuid"]: i for i, item in enumerate(index.meta)}
    try:
        query = get_embedder().text(parsed.embed_text)
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from None
    matrix = index.matrix[[by_uuid[item["uuid"]] for item in meta]]
    scores = matrix @ query
    return ranking.rank(scores, meta, parsed, limit)


@app.get("/api/map")
def photo_map(
    q: str | None = Query(default=None, max_length=200),
    view: str = Query(default="all"),
):
    """Photos to plot. Results are only those with a real GPS point."""
    if view not in ranking.VIEWS:
        raise HTTPException(422, "view must be one of " + ", ".join(ranking.VIEWS))
    index = get_index()
    index.refresh_if_changed()
    text = (q or "").strip()
    chosen = _ranked_in_view(index, view, text)
    located = [
        item for item in chosen
        if item.get("lat") is not None and item.get("lon") is not None
    ]
    return {
        "total": len(chosen),
        "located": len(located),
        "view": view,
        "results": [
            {**_public_hit(item), "lat": item["lat"], "lon": item["lon"]}
            for item in located
        ],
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
