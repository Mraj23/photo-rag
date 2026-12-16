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

import captioner
import db
import embedder
import features as features_mod
import search as search_text
from captioner import CaptionError, Captioner
from embedder import Embedder, load_image

THUMB_PX = 480
# Search reloads the whole matrix when index.version changes. Publishing every
# photo would reload on every query during a long run; every few photos is
# enough for new captions to show up before the run finishes.
PUBLISH_EVERY = 10
_MONTHS = (
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
)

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


def _optional_str(value, limit=500):
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    if len(text) > limit:
        text = text[:limit].rstrip()
    return text


def _name_list(value, limit=30):
    if isinstance(value, str):
        value = [value]
    if not value or isinstance(value, (bytes, bytearray)):
        return []
    try:
        iterator = iter(value)
    except TypeError:
        return []
    names = []
    for item in iterator:
        if not isinstance(item, str):
            continue
        text = item.strip()
        if text and text not in names:
            names.append(text)
        if len(names) >= limit:
            break
    return names


def _safe_attr(photo, name):
    try:
        return getattr(photo, name, None)
    except Exception:
        return None


def place_name(photo):
    """Place name Photos already stored. This does not geocode."""
    place = _safe_attr(photo, "place")
    if place is None:
        return None
    if isinstance(place, str):
        return _optional_str(place, limit=300)
    name = _optional_str(_safe_attr(place, "name"), limit=300)
    if name:
        return name
    names = _safe_attr(place, "names")
    if names is None:
        return None
    parts = []
    for attr in ("city", "state_province", "country"):
        text = _optional_str(_safe_attr(names, attr), limit=120)
        if text and text not in parts:
            parts.append(text)
    return ", ".join(parts) if parts else None


def photo_facts(photo):
    labels = _name_list(_safe_attr(photo, "labels"))
    taken = _safe_attr(photo, "date")
    return {
        "taken": taken if isinstance(taken, datetime) else None,
        "place": place_name(photo),
        "albums": _name_list(_safe_attr(photo, "albums"), limit=20),
        "persons": _name_list(_safe_attr(photo, "persons"), limit=20),
        "labels": labels,
        "title": _optional_str(_safe_attr(photo, "title"), limit=200),
        "notes": _optional_str(_safe_attr(photo, "description"), limit=500),
        "keywords": _name_list(_safe_attr(photo, "keywords")),
    }


def format_taken(dt):
    return f"{dt.day} {_MONTHS[dt.month - 1]} {dt.year}"


def build_document(caption, facts):
    """Caption plus the metadata that should be searchable.

    The vision model never sees this metadata, so a place name or a face
    label cannot be invented by the caption. It is appended afterwards and
    embedded with the caption.
    """
    lines = [caption.strip()]
    bits = []
    taken = facts.get("taken")
    if taken is not None:
        bits.append(f"Date: {format_taken(taken)}")
    if facts.get("place"):
        bits.append(f"Place: {facts['place']}")
    if facts.get("albums"):
        bits.append("Albums: " + ", ".join(facts["albums"]))
    if facts.get("persons"):
        bits.append("People: " + ", ".join(facts["persons"]))
    if facts.get("title"):
        bits.append(f"Title: {facts['title']}")
    if facts.get("notes"):
        bits.append(f"Notes: {facts['notes']}")
    if facts.get("keywords"):
        bits.append("Keywords: " + ", ".join(facts["keywords"]))
    if facts.get("labels"):
        bits.append("Labels: " + ", ".join(facts["labels"]))
    if bits:
        lines.append(". ".join(bits) + ".")
    return "\n\n".join(lines)


def work_kind(prev, mod, is_deriv, caption_id, rebuilt_document):
    """'caption', 'embed', or None.

    'caption' runs the vision model. 'embed' keeps the stored caption and
    only rewrites the text vector, which is what an embedding-model change
    or a new album name needs. `rebuilt_document` is the document the stored
    caption would produce with the photo's metadata right now.
    """
    if prev is None:
        return "caption"
    prev_mod, prev_deriv, prev_model, description, prev_caption, prev_document = prev
    image_changed = prev_mod != mod or (prev_deriv == 1 and is_deriv == 0)
    if image_changed or not description or prev_caption != caption_id:
        return "caption"
    if prev_model != embedder.MODEL_ID or (prev_document or "") != (rebuilt_document or ""):
        return "embed"
    return None


def _fmt_eta(seconds):
    seconds = max(0, int(round(seconds)))
    if seconds < 60:
        return f"{seconds}s"
    minutes, _sec = divmod(seconds, 60)
    if minutes < 60:
        return f"{minutes} min"
    hours, minutes = divmod(minutes, 60)
    return f"{hours} h {minutes} min"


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


def main(argv=None, on_progress=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--album", help="only index photos in this album")
    ap.add_argument(
        "--caption-model",
        help="Ollama vision model that writes captions "
        f"(default: {captioner.DEFAULT_CAPTION_MODEL}, or $PHOTOSEARCH_CAPTION_MODEL)",
    )
    ap.add_argument(
        "--locations",
        action="store_true",
        help="write GPS coordinates for photos already indexed; do not caption or call Ollama",
    )
    ap.add_argument(
        "--search-text",
        action="store_true",
        help="rebuild the keyword index from text already stored; no captions and no Ollama",
    )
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
        if args.search_text and not args.locations:
            return _search_text_only()
        if args.locations:
            result = _locations_only(args)
            if args.search_text:
                _search_text_only()
            return result
        return _run(args, on_progress)
    finally:
        lock.close()


def _store_feature(conn, photo, feature, value, vision_model):
    detail = json.dumps(value, ensure_ascii=False)
    score = value.get("score")
    reason = value.get("reason")
    category = value.get("category")
    flag = value.get("flag")
    if feature.score_type == "record":
        category = value.get("count")
        flag = None
    elif feature.score_type == "category" and feature.flagged_only:
        flag = 0 if category == "none" else 1
    elif feature.score_type == "boolean":
        flag = 1 if flag else 0
    if flag is True:
        flag = 1
    elif flag is False:
        flag = 0
    db.upsert_feature(
        conn, photo.uuid, feature.name, feature.model_id(vision_model),
        score=score, reason=reason, category=category, flag=flag, detail=detail,
    )


def _load_feature_map(conn, uuid):
    rows = conn.execute(
        "SELECT name, score, reason, detail, category, flag FROM photo_features WHERE uuid = ?",
        (uuid,),
    ).fetchall()
    stored = {}
    for name, score, reason, detail, category, flag in rows:
        try:
            payload = json.loads(detail) if detail else {}
        except json.JSONDecodeError:
            payload = {}
        if not isinstance(payload, dict):
            payload = {}
        stored[name] = {
            "score": score,
            "reason": reason,
            "detail": payload,
            "category": category,
            "flag": flag,
        }
    return stored


def _refresh_derived(conn, photo, vision_model):
    """Recompute derived features from rows already stored for this photo."""
    stored = _load_feature_map(conn, photo.uuid)
    wrote = 0
    for feature in features_mod.FEATURES:
        if not feature.derived:
            continue
        if feature.name == "wallpaper":
            value = features_mod.derive_wallpaper(stored)
        else:
            continue
        if value is None:
            continue
        _store_feature(conn, photo, feature, value, vision_model)
        wrote += 1
        mark = "yes" if value.get("flag") else "no"
        print(f"  {feature.name} {photo.uuid} {mark}", flush=True)
    if wrote:
        conn.commit()
    return wrote


def _write_parsed(conn, photo, targets, parsed, vision_model):
    saved = 0
    for feature in targets:
        value = parsed.values.get(feature.name)
        if value is None:
            problem = parsed.errors.get(feature.name, "missing")
            print(f"  skip {photo.uuid} {feature.name}: {problem}", file=sys.stderr, flush=True)
            continue
        _store_feature(conn, photo, feature, value, vision_model)
        saved += 1
        if feature.score_type == "number":
            print(f"  {feature.name} {photo.uuid} score {value['score']:.1f}", flush=True)
        elif feature.score_type == "category":
            print(f"  {feature.name} {photo.uuid} {value['category']}", flush=True)
        elif feature.score_type == "record":
            print(
                f"  {feature.name} {photo.uuid} "
                f"{value.get('count')} {value.get('pose')} {value.get('energy')}",
                flush=True,
            )
    return saved


def _ask_vision(cap, image, include_caption, targets):
    """One Ollama call. Fields that do not parse are left for the next run."""
    started = time.perf_counter()
    parsed = cap.extract(image, include_caption=include_caption, features=targets)
    return parsed, time.perf_counter() - started


def _publish():
    db.VERSION_FILE.write_text(datetime.now(timezone.utc).isoformat())


def clean_coordinates(lat, lon):
    """A real GPS point, or no location.

    osxphotos uses ``(None, None)`` when a photo has no GPS. The Photos
    database also stores the sentinels ``0, 0`` and ``-180, -180`` for a
    missing location. A point on the equator (latitude 0 and some other
    longitude) is kept.
    """
    try:
        lat = float(lat)
        lon = float(lon)
    except (TypeError, ValueError):
        return None, None
    if lat != lat or lon != lon:  # NaN
        return None, None
    if (lat == 0.0 and lon == 0.0) or (lat == -180.0 and lon == -180.0):
        return None, None
    if abs(lat) > 90 or abs(lon) > 180:
        return None, None
    return lat, lon


def _location(photo):
    # osxphotos documents location as a tuple or None. (None, None) means no GPS.
    if not photo.location:
        return None, None
    try:
        lat, lon = photo.location
    except (TypeError, ValueError):
        return None, None
    return clean_coordinates(lat, lon)


def _same_coord(left, right):
    if left is None or right is None:
        return left is None and right is None
    return float(left) == float(right)


def _scrub_sentinels(conn):
    """Clear stored 0,0 and -180,-180 values left by older index runs."""
    cur = conn.execute(
        """UPDATE photos SET lat = NULL, lon = NULL
           WHERE NOT (lat IS NULL AND lon IS NULL)
             AND (
               lat IS NULL OR lon IS NULL
               OR (lat = 0 AND lon = 0)
               OR (lat = -180 AND lon = -180)
               OR lat < -90 OR lat > 90
               OR lon < -180 OR lon > 180
             )"""
    )
    return cur.rowcount


def update_locations(conn, photos):
    """Write GPS for photos that are already indexed.

    This does not caption, embed, or insert a row. A photo that has never
    been indexed is left alone.
    """
    changed = _scrub_sentinels(conn)
    stored = {
        uuid: (lat, lon)
        for uuid, lat, lon in conn.execute("SELECT uuid, lat, lon FROM photos")
    }
    for photo in photos:
        if photo.uuid not in stored:
            continue
        lat, lon = _location(photo)
        old_lat, old_lon = stored[photo.uuid]
        if _same_coord(old_lat, lat) and _same_coord(old_lon, lon):
            continue
        conn.execute(
            "UPDATE photos SET lat = ?, lon = ? WHERE uuid = ?",
            (lat, lon, photo.uuid),
        )
        changed += 1
    if changed:
        conn.commit()
    return changed


def _locations_only(args):
    """Read GPS from the library and update rows. Does not call Ollama."""
    conn = db.connect()
    try:
        library = osxphotos.PhotosDB()
        albums = [args.album] if args.album else None
        photos = library.photos(movies=False, albums=albums)
        changed = update_locations(conn, photos)
        if changed:
            _publish()
        print(
            f"Locations: updated {changed} of {len(photos)} photos. No model calls.",
            flush=True,
        )
        return {
            "busy": False,
            "seen": len(photos),
            "captioned": 0,
            "reembedded": 0,
            "scored": 0,
            "failed": 0,
            "removed": 0,
            "unavailable": 0,
            "locations": changed,
        }
    finally:
        conn.close()


def _search_text_only():
    """Fill photos_fts from the database. Does not open the Photos library."""
    conn = db.connect()
    try:
        count = search_text.backfill_fts(conn)
        conn.commit()
        print(f"Search text: indexed {count} photos from stored fields. No model calls.", flush=True)
        return {
            "busy": False,
            "seen": count,
            "captioned": 0,
            "reembedded": 0,
            "scored": 0,
            "failed": 0,
            "removed": 0,
            "unavailable": 0,
            "locations": 0,
        }
    finally:
        conn.close()


def _store(conn, photo, path, is_deriv, mod, facts, caption, cap_id, document, vec):
    now = datetime.now(timezone.utc).isoformat()
    lat, lon = _location(photo)
    taken = facts["taken"].isoformat() if facts["taken"] is not None else None
    conn.execute(
        """INSERT OR REPLACE INTO photos (
            uuid, path, is_derivative, date_taken, date_modified, lat, lon, labels,
            model, embedding, indexed_at, description, caption_model, place, albums,
            persons, document
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            photo.uuid, path, is_deriv, taken, mod, lat, lon,
            json.dumps(facts["labels"], ensure_ascii=False),
            embedder.MODEL_ID, vec.astype("float32").tobytes(), now,
            caption, cap_id, facts["place"],
            json.dumps(facts["albums"], ensure_ascii=False),
            json.dumps(facts["persons"], ensure_ascii=False),
            document,
        ),
    )
    db.upsert_fts(
        conn, photo.uuid,
        **search_text.make_fields(
            description=caption,
            place=facts.get("place"),
            albums=facts.get("albums"),
            persons=facts.get("persons"),
            labels=facts.get("labels"),
            document=document,
            date=facts.get("taken"),
            **search_text.feature_bits(conn, photo.uuid),
        ),
    )


def _run(args, on_progress=None):
    conn = db.connect()
    try:
        existing = {
            uuid: row
            for uuid, *row in conn.execute(
                "SELECT uuid, date_modified, is_derivative, model, "
                "description, caption_model, document FROM photos"
            )
        }
        stored_features = {}
        for uuid, name, model in conn.execute(
            "SELECT uuid, name, model FROM photo_features"
        ):
            stored_features.setdefault(uuid, {})[name] = model

        cap_model = captioner.resolve_model(args.caption_model)
        cap_id = captioner.caption_id(cap_model)

        library = osxphotos.PhotosDB()
        albums = [args.album] if args.album else None
        photos = library.photos(movies=False, albums=albums)

        # Refresh GPS even when the caption is already current, so a normal
        # index run backfills coordinates without calling Ollama.
        located = update_locations(conn, photos)

        seen, todo, unavailable = set(), [], 0
        for photo in photos:
            seen.add(photo.uuid)
            path, is_deriv = pick_file(photo)
            if path is None:
                unavailable += 1
                continue
            mod = (photo.date_modified or photo.date).isoformat()
            facts = photo_facts(photo)
            prev = existing.get(photo.uuid)
            rebuilt = None
            if prev and prev[3] and prev[4] == cap_id:
                rebuilt = build_document(prev[3], facts)
            kind = work_kind(prev, mod, is_deriv, cap_id, rebuilt)
            # A new or edited photo is judged from scratch in one vision call.
            # A current caption only asks for vision features that are missing,
            # and derived features are computed locally when their inputs exist.
            stored_models = stored_features.get(photo.uuid, {})
            if kind == "caption":
                vision = features_mod.vision_features()
            else:
                vision = features_mod.due_features(stored_models, cap_model)
            derived = features_mod.due_derived(stored_models, cap_model)
            if kind == "caption":
                action = "caption"
            elif kind == "embed" and (vision or derived):
                action = "embed-score"
            elif kind == "embed":
                action = "embed"
            elif vision:
                action = "score"
            elif derived:
                action = "derive"
            else:
                continue
            todo.append((action, photo, path, is_deriv, mod, facts, prev, vision))

        n_caption = sum(1 for item in todo if item[0] == "caption")
        n_embed = sum(1 for item in todo if item[0] in ("embed", "embed-score"))
        n_score = sum(1 for item in todo if item[0] in ("caption", "score", "embed-score"))

        # Fail before any photo write if this run needs a model. Otherwise a
        # down Ollama commits deletions and then crashes before index.version
        # is updated, so the server keeps serving photos that were removed.
        needs_embed = n_caption or n_embed
        emb = Embedder() if needs_embed else None
        cap = Captioner(cap_model) if n_score else None

        # Deletions only make sense on a full-library run.
        removed = 0
        if not args.album:
            for uuid in set(existing) - seen:
                conn.execute("DELETE FROM photos WHERE uuid = ?", (uuid,))
                db.delete_fts(conn, uuid)
                db.delete_features(conn, uuid)
                (db.THUMB_DIR / f"{uuid}.jpg").unlink(missing_ok=True)
                removed += 1
            conn.commit()
            if removed:
                _publish()

        print(
            f"{len(seen)} photos in scope, {n_caption} to caption, "
            f"{n_embed} to re-embed, {n_score} to score, "
            f"{removed} removed, {unavailable} with no local file",
            flush=True,
        )
        if n_score:
            print(f"Caption model: {cap_model}", flush=True)

        done, failed, captioned, reembedded, scored = 0, 0, 0, 0, 0
        caption_time = 0.0
        if todo:
            start = time.time()
            for kind, photo, path, is_deriv, mod, facts, prev, due in todo:
                if kind == "derive":
                    wrote = _refresh_derived(conn, photo, cap_model)
                    if not wrote:
                        continue
                    scored += wrote
                    done += 1
                    reported = 0.0
                    print(f"  derive {done}/{len(todo)} {photo.uuid}", flush=True)
                    if on_progress is not None:
                        on_progress(done, len(todo), photo.uuid, reported)
                    if done % PUBLISH_EVERY == 0:
                        _publish()
                    continue

                image = None
                try:
                    if kind in ("caption", "score", "embed-score"):
                        image = load_image(path)
                except CaptionError as exc:
                    failed += 1
                    print(f"  skip {photo.uuid}: {exc}", file=sys.stderr, flush=True)
                    continue
                except RuntimeError:
                    # Ollama is gone. Keep the photos already committed and stop.
                    raise
                except Exception as exc:  # corrupt file, unsupported RAW, etc.
                    failed += 1
                    print(f"  skip {photo.uuid}: {exc}", file=sys.stderr, flush=True)
                    continue

                parsed = None
                seconds = 0.0
                photo_scored = 0
                try:
                    if kind == "caption":
                        parsed, seconds = _ask_vision(cap, image, True, due)
                        if not parsed.caption:
                            failed += 1
                            problem = parsed.errors.get("caption", "empty caption")
                            print(f"  skip {photo.uuid}: {problem}", file=sys.stderr, flush=True)
                            continue
                        caption = parsed.caption
                    elif kind in ("score", "embed-score") and due:
                        parsed, seconds = _ask_vision(cap, image, False, due)
                        caption = prev[3]
                    elif kind in ("score", "embed-score"):
                        caption = prev[3]
                    else:
                        caption = prev[3]
                except CaptionError as exc:
                    failed += 1
                    print(f"  skip {photo.uuid}: {exc}", file=sys.stderr, flush=True)
                    continue
                except RuntimeError:
                    raise

                if kind == "caption":
                    # The picture changed, so drop judgments from the previous file
                    # and keep only what this call parsed.
                    db.delete_features(conn, photo.uuid)
                if parsed is not None:
                    photo_scored = _write_parsed(conn, photo, due, parsed, cap.model)
                if kind == "score" and photo_scored == 0:
                    failed += 1
                    continue
                if photo_scored:
                    conn.commit()
                derived_wrote = _refresh_derived(conn, photo, cap_model)
                if photo_scored or derived_wrote:
                    scored += 1

                if kind != "score":
                    document = build_document(caption, facts)
                    vector = emb.documents([document])[0]
                    if kind == "caption":
                        thumb = image.copy()
                        thumb.thumbnail((THUMB_PX, THUMB_PX))
                        thumb.save(db.THUMB_DIR / f"{photo.uuid}.jpg", "JPEG", quality=82)
                    _store(
                        conn, photo, path, is_deriv, mod, facts, caption, cap_id,
                        document, vector,
                    )
                    conn.commit()
                else:
                    search_text.refresh_photo(conn, photo.uuid)
                    conn.commit()

                done += 1
                if kind == "caption":
                    captioned += 1
                    caption_time += seconds
                    remaining = n_caption - captioned
                    average = caption_time / captioned
                    eta = f", about {_fmt_eta(average * remaining)} left" if remaining else ""
                    print(
                        f"  caption {done}/{len(todo)} {photo.uuid} {seconds:.1f}s "
                        f"(avg {average:.1f}s{eta})",
                        flush=True,
                    )
                    reported = seconds
                elif kind == "score":
                    reported = seconds
                    print(
                        f"  score {done}/{len(todo)} {photo.uuid} {reported:.1f}s",
                        flush=True,
                    )
                else:
                    reembedded += 1
                    reported = seconds
                    print(
                        f"  re-embed {done}/{len(todo)} {photo.uuid} {reported:.1f}s",
                        flush=True,
                    )
                if on_progress is not None:
                    on_progress(done, len(todo), photo.uuid, reported)
                if done % PUBLISH_EVERY == 0:
                    _publish()

            elapsed = max(time.time() - start, 1e-6)
            print(
                f"Done. {captioned} captioned, {reembedded} re-embedded, "
                f"{scored} scored, {failed} failed. "
                f"({done / elapsed:.2f}/s)",
                flush=True,
            )

        if done or removed or scored or located:
            _publish()
        return {
            "busy": False,
            "seen": len(seen),
            "captioned": captioned,
            "reembedded": reembedded,
            "scored": scored,
            "failed": failed,
            "removed": removed,
            "unavailable": unavailable,
            "locations": located,
        }
    finally:
        conn.close()


if __name__ == "__main__":
    main()
