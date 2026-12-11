import argparse
import fcntl
import inspect
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from functools import cached_property

import osxphotos

import db
import embedder
from embedder import Embedder, load_image

BATCH_SIZE = 32
THUMB_PX = 480

# Thumbnail / preview attributes other than the documented path_derivatives list.
# "rendered" is included so a future path_rendered is picked up; "render" alone
# would also match unrelated helpers such as render_template.
_PREVIEW_ATTR = re.compile(r"thumb|preview|deriv|rendered", re.IGNORECASE)
_preview_names_cache = {}


def _on_disk(value):
    """File paths named by `value`. A path, or a list of paths, are both accepted."""
    if isinstance(value, (str, os.PathLike)):
        items = [value]
    elif isinstance(value, (list, tuple)):
        items = value
    else:
        return []
    found = []
    for item in items:
        if not isinstance(item, (str, os.PathLike)):
            continue
        path = os.fspath(item)
        if path and os.path.isfile(path):
            found.append(path)
    return found


def _extra_preview_names(photo):
    """Attribute names that may point at a local thumbnail or preview.

    Class attributes are cached. Instance attributes are read from `__dict__`
    so a Mock is not asked to invent a missing name.
    """
    cls = type(photo)
    names = _preview_names_cache.get(cls)
    if names is None:
        names = []
        seen = set()
        for base in cls.mro():
            for name in vars(base):
                if name in seen or name.startswith("_") or name == "path_derivatives":
                    continue
                if _PREVIEW_ATTR.search(name) is None:
                    continue
                seen.add(name)
                names.append(name)
        _preview_names_cache[cls] = names

    extra = []
    seen = set(names)
    for name in getattr(photo, "__dict__", {}):
        if name in seen or name.startswith("_") or name == "path_derivatives":
            continue
        if _PREVIEW_ATTR.search(name) is None:
            continue
        seen.add(name)
        extra.append(name)
    return names + extra


def _preview_values(photo):
    for name in _extra_preview_names(photo):
        # getattr_static does not call __getattr__, so mocks stay unchanged
        # when the attribute is not really there.
        static = inspect.getattr_static(photo, name, None)
        if static is None:
            continue
        if not isinstance(static, (property, cached_property)) and callable(static):
            continue
        try:
            yield getattr(photo, name)
        except Exception:
            continue


def pick_file(p):
    """Return (path, is_derivative), or (None, None) if nothing is on disk.

    The edited file, then the original, count as the full photo. When neither
    is on disk (Optimize Mac Storage, or an iCloud original that was evicted),
    the largest local derivative is used instead. If `path_derivatives` is
    empty, any other thumbnail or preview path osxphotos exposes is checked.
    Derivative-backed rows stay `is_derivative = 1` so a later run upgrades
    them once the full file has been downloaded.
    """
    full = []
    if getattr(p, "hasadjustments", False) and getattr(p, "path_edited", None):
        full.append(p.path_edited)
    if getattr(p, "path", None):
        full.append(p.path)
    for path in full:
        if path and os.path.isfile(path):
            return os.fspath(path), 0

    previews = _on_disk(getattr(p, "path_derivatives", None))
    if not previews:
        for value in _preview_values(p):
            previews.extend(_on_disk(value))
    if previews:
        return max(previews, key=os.path.getsize), 1
    return None, None


def needs_work(prev, mod, is_deriv):
    if prev is None:
        return True
    prev_mod, prev_deriv, prev_model = prev
    return prev_mod != mod or prev_model != embedder.MODEL_ID or (prev_deriv == 1 and is_deriv == 0)


def lock_held():
    """True when some other run already holds the index lock.

    The probe locks and then unlocks. The server must not call this while its
    own job is inside `main`: on macOS `flock` is per-process, so this probe
    would take the same lock and unlocking it would release the job.
    """
    db.DATA_DIR.mkdir(parents=True, exist_ok=True)
    lock = open(db.LOCK_FILE, "a+")
    try:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        fcntl.flock(lock, fcntl.LOCK_UN)
        return False
    finally:
        lock.close()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--album", help="only index photos in this album")
    args = ap.parse_args(argv)

    # connect() is what creates the data directory, but the lock has to be
    # taken first. Make the directory here so the first run can open the lock.
    db.DATA_DIR.mkdir(parents=True, exist_ok=True)
    lock = open(db.LOCK_FILE, "w")
    try:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("Another index run is in progress; exiting.")
            return {"busy": True}
        return _run(args)
    finally:
        lock.close()


def _run(args):
    conn = db.connect()
    try:
        existing = {
            uuid: (mod, deriv, model)
            for uuid, mod, deriv, model in conn.execute(
                "SELECT uuid, date_modified, is_derivative, model FROM photos"
            )
        }

        library = osxphotos.PhotosDB()
        albums = [args.album] if args.album else None
        photos = library.photos(movies=False, albums=albums)

        seen, todo, unavailable = set(), [], 0
        for p in photos:
            seen.add(p.uuid)
            path, is_deriv = pick_file(p)
            if path is None:
                unavailable += 1
                continue
            mod = (p.date_modified or p.date).isoformat()
            if needs_work(existing.get(p.uuid), mod, is_deriv):
                todo.append((p, path, is_deriv, mod))

        # Fail before any photo write if this run needs the model. Otherwise a
        # down Ollama commits deletions and then crashes before index.version
        # is updated, so the server keeps serving photos that were removed.
        if todo:
            emb = Embedder()

        # Deletions only make sense on a full-library run.
        removed = 0
        if not args.album:
            for uuid in set(existing) - seen:
                conn.execute("DELETE FROM photos WHERE uuid = ?", (uuid,))
                (db.THUMB_DIR / f"{uuid}.jpg").unlink(missing_ok=True)
                removed += 1
            conn.commit()

        print(f"{len(seen)} photos in scope, {len(todo)} to embed, "
              f"{removed} removed, {unavailable} with no local file")

        done, failed = 0, 0
        if todo:
            start = time.time()
            for i in range(0, len(todo), BATCH_SIZE):
                batch, images = [], []
                for item in todo[i:i + BATCH_SIZE]:
                    try:
                        images.append(load_image(item[1]))
                        batch.append(item)
                    except Exception as e:  # corrupt file, unsupported RAW, etc.
                        failed += 1
                        print(f"  skip {item[0].uuid}: {e}", file=sys.stderr)
                if not batch:
                    continue

                vectors = emb.images(images)
                now = datetime.now(timezone.utc).isoformat()
                for (p, path, is_deriv, mod), im, vec in zip(batch, images, vectors):
                    thumb = im.copy()
                    thumb.thumbnail((THUMB_PX, THUMB_PX))
                    thumb.save(db.THUMB_DIR / f"{p.uuid}.jpg", "JPEG", quality=82)
                    # osxphotos documents location as a tuple or None.
                    lat, lon = p.location if p.location else (None, None)
                    conn.execute(
                        "INSERT OR REPLACE INTO photos VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                        (p.uuid, path, is_deriv, p.date.isoformat() if p.date else None,
                         mod, lat, lon, json.dumps(p.labels or []), embedder.MODEL_ID,
                         vec.astype("float32").tobytes(), now),
                    )
                conn.commit()
                done += len(batch)
                # A batch faster than the clock would otherwise divide by zero
                # after the commit and skip the version bump.
                elapsed = max(time.time() - start, 1e-6)
                rate = done / elapsed
                print(f"  {done}/{len(todo)} embedded ({rate:.0f}/s)")

            print(f"Done. {done} embedded, {failed} failed.")

        if todo or removed:
            db.VERSION_FILE.write_text(datetime.now(timezone.utc).isoformat())
        return {
            "busy": False,
            "seen": len(seen),
            "embedded": done,
            "failed": failed,
            "removed": removed,
            "unavailable": unavailable,
        }
    finally:
        conn.close()


if __name__ == "__main__":
    main()
