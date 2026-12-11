import argparse
import fcntl
import json
import os
import sys
import time
from datetime import datetime, timezone

import osxphotos

import db
import embedder
from embedder import Embedder, load_image

BATCH_SIZE = 32
THUMB_PX = 480


def pick_file(p):
    """Return (path, is_derivative), or (None, None) if nothing is on disk."""
    path = p.path_edited if p.hasadjustments and p.path_edited else p.path
    if path and os.path.exists(path):
        return path, 0
    previews = [d for d in (p.path_derivatives or []) if os.path.exists(d)]
    if previews:
        return max(previews, key=os.path.getsize), 1
    return None, None


def needs_work(prev, mod, is_deriv):
    if prev is None:
        return True
    prev_mod, prev_deriv, prev_model = prev
    return prev_mod != mod or prev_model != embedder.MODEL_ID or (prev_deriv == 1 and is_deriv == 0)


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
            return
        _run(args)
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

        if todo:
            start, done, failed = time.time(), 0, 0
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
    finally:
        conn.close()


if __name__ == "__main__":
    main()
