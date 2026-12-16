import re
import sqlite3
from dataclasses import dataclass, field

import numpy as np

import db
import features as features_mod

# Reciprocal rank fusion. k=60 is the usual constant: it keeps rank 1 from
# swamping the rest of the list. The keyword list is weighted below the
# caption list so an exact word moves a photo up, while a clearly better
# description still ranks first. Image vectors are not in this mix. They were
# the weak signal this pipeline replaces, and text-to-image cosine is not on
# the same scale as caption cosine.
RRF_K = 60
VECTOR_WEIGHT = 1.0
KEYWORD_WEIGHT = 0.35
VECTOR_POOL = 300
KEYWORD_POOL = 30

_WORD = re.compile(r"[^\W_]+", re.UNICODE)
_STOP = frozenset(
    "a an the of in on at to for and or with from by into over under".split()
)


def fts_query(text: str) -> str | None:
    """Turn a user query into an FTS5 MATCH string, or None when nothing is left.

    Tokens are quoted so punctuation and words like AND cannot change the
    query. Stopwords and single letters are dropped so "at the beach" does
    not match every photo.
    """
    tokens = []
    seen = set()
    for word in _WORD.findall(text or ""):
        key = word.casefold()
        if len(key) < 2 or key in _STOP or key in seen:
            continue
        seen.add(key)
        tokens.append('"' + word.replace('"', "") + '"')
    if not tokens:
        return None
    return " OR ".join(tokens)


def keyword_uuids(query: str, limit: int = KEYWORD_POOL) -> list[str]:
    match = fts_query(query)
    if not match or limit <= 0:
        return []
    conn = db.connect()
    try:
        try:
            rows = conn.execute(
                "SELECT uuid FROM photos_fts WHERE photos_fts MATCH ? "
                "ORDER BY bm25(photos_fts) LIMIT ?",
                (match, limit),
            ).fetchall()
        except sqlite3.OperationalError:
            return []
    finally:
        conn.close()
    return [row[0] for row in rows]


def fuse(scores: np.ndarray, meta: list[dict], keyword_ids: list[str], limit: int) -> list[dict]:
    """Order photos by weighted reciprocal rank fusion.

    `scores[i]` is the cosine of meta[i] against the query. Every returned
    hit has `score` (the fused rank score, highest first) and `similarity`
    (the caption cosine). A photo only needs to appear in one of the two lists.
    """
    n = len(meta)
    if n == 0 or limit <= 0:
        return []
    uuid_at = [item["uuid"] for item in meta]
    index_of = {uuid: i for i, uuid in enumerate(uuid_at)}

    pool = min(VECTOR_POOL, n)
    if pool == n:
        order = np.argsort(-scores, kind="stable")
    else:
        part = np.argpartition(-scores, pool - 1)[:pool]
        order = part[np.argsort(-scores[part], kind="stable")]

    fused = {}
    similarity = {}
    for rank, idx in enumerate(order, start=1):
        uuid = uuid_at[idx]
        similarity[uuid] = float(scores[idx])
        fused[uuid] = VECTOR_WEIGHT / (RRF_K + rank)

    seen = set()
    rank = 0
    for uuid in keyword_ids:
        if uuid in seen or uuid not in index_of:
            continue
        seen.add(uuid)
        rank += 1
        if rank > KEYWORD_POOL:
            break
        idx = index_of[uuid]
        similarity.setdefault(uuid, float(scores[idx]))
        fused[uuid] = fused.get(uuid, 0.0) + KEYWORD_WEIGHT / (RRF_K + rank)

    ranked = sorted(fused, key=lambda uuid: (-fused[uuid], -similarity.get(uuid, 0.0), uuid))
    hits = []
    for uuid in ranked[:limit]:
        hits.append({
            **meta[index_of[uuid]],
            "score": round(fused[uuid], 4),
            "similarity": round(similarity[uuid], 4),
        })
    return hits


@dataclass
class Filters:
    """Hard filters. A set that is empty is not a filter.

    `capture_default` is the legacy hide: known screenshots and documents drop
    out, and a photo with no capture label stays. An explicit `captures` set
    is stricter and also drops photos that have no capture label.
    """

    min_scores: dict = field(default_factory=dict)
    scenes: frozenset = frozenset()
    people: frozenset = frozenset()
    poses: frozenset = frozenset()
    energies: frozenset = frozenset()
    captures: frozenset | None = None
    capture_default: bool = True
    wallpaper: bool = False

    def active(self) -> bool:
        return bool(
            self.min_scores or self.scenes or self.people or self.poses
            or self.energies or self.captures is not None or self.wallpaper
            or self.capture_default
        )


def _feature(item, name):
    return (item.get("features") or {}).get(name) or {}


def _numeric_score(item, name):
    score = _feature(item, name).get("score")
    if score is None:
        return None
    return float(score)


def _category(item, name):
    value = _feature(item, name).get("category")
    if isinstance(value, str) and value:
        return value.strip().lower()
    return None


def _people_value(item, key):
    feature = _feature(item, "people")
    detail = feature.get("detail") or {}
    if not isinstance(detail, dict):
        detail = {}
    if key == "count":
        value = detail.get("count") or feature.get("category")
    else:
        value = detail.get(key)
    if isinstance(value, str) and value:
        return value.strip().lower()
    return None


def _capture_category(item):
    return _category(item, "capture")


def passes_filters(item, filters: Filters) -> bool:
    for name, minimum in filters.min_scores.items():
        score = _numeric_score(item, name)
        if score is None or score < minimum:
            return False
    if filters.scenes:
        if _category(item, "scene") not in filters.scenes:
            return False
    if filters.people and _people_value(item, "count") not in filters.people:
        return False
    if filters.poses and _people_value(item, "pose") not in filters.poses:
        return False
    if filters.energies and _people_value(item, "energy") not in filters.energies:
        return False
    if filters.captures is not None:
        if _capture_category(item) not in filters.captures:
            return False
    elif filters.capture_default and _capture_category(item) in features_mod.CAPTURE_HIDDEN:
        return False
    if filters.wallpaper and _feature(item, "wallpaper").get("flag") is not True:
        return False
    return True


def apply_filters(items, filters: Filters):
    """Return (kept, excluded_count). Hard filters drop photos with no value."""
    kept = [item for item in items if passes_filters(item, filters)]
    return kept, len(items) - len(kept)


def normalized_score(score, feature) -> float:
    span = feature.score_max - feature.score_min
    if span <= 0:
        return 0.0
    value = (float(score) - feature.score_min) / span
    return min(1.0, max(0.0, value))


def blend_score(fused: float, item, boosts: dict) -> float:
    """Scale a fusion score by normalized feature scores.

    final = fused * (1 + sum of boost * normalized score)

    A boost of 0 adds nothing. A missing score adds nothing and does not
    remove the photo. `boost` is 0 to 1, where 1 is a strong preference.
    """
    extra = 0.0
    for name, weight in (boosts or {}).items():
        if weight is None or weight <= 0:
            continue
        feature = features_mod.by_name(name)
        if feature is None or feature.score_type != "number":
            continue
        score = _numeric_score(item, name)
        if score is None:
            continue
        extra += float(weight) * normalized_score(score, feature)
    if extra == 0.0:
        return fused
    return fused * (1.0 + extra)


# The page's category pills. Screenshots and documents stay out of every
# view except "captures". Scene values in the registry are food, nature,
# city, travel, pets, events, and other. Scenery is the place-like ones.
KEEPER_BEST = 7
SCENERY_SCENES = frozenset({"nature", "city", "travel"})
VIEWS = ("all", "best", "wallpapers", "people", "scenery", "captures")


def _people_count(item) -> str | None:
    return _people_value(item, "count")


def is_capture(item) -> bool:
    return _capture_category(item) in features_mod.CAPTURE_HIDDEN


def is_best_shot(item) -> bool:
    """Keeper score of 7 or more. If keeper was never scored, fall back to a strong photo."""
    keeper = _numeric_score(item, "keeper")
    if keeper is not None:
        return keeper >= KEEPER_BEST
    aesthetic = _numeric_score(item, "aesthetic")
    technical = _numeric_score(item, "technical")
    if aesthetic is None or technical is None:
        return False
    return aesthetic >= 8 and technical >= 7


def is_wallpaper(item) -> bool:
    return _feature(item, "wallpaper").get("flag") is True


def has_people(item) -> bool:
    named = item.get("persons") or []
    if any(isinstance(name, str) and name.strip() for name in named):
        return True
    return _people_count(item) in {"solo", "couple", "group"}


def is_scenery(item) -> bool:
    return _category(item, "scene") in SCENERY_SCENES


def in_view(item, view: str) -> bool:
    if view == "captures":
        return is_capture(item)
    if is_capture(item):
        return False
    if view == "all":
        return True
    if view == "best":
        return is_best_shot(item)
    if view == "wallpapers":
        return is_wallpaper(item)
    if view == "people":
        return has_people(item)
    if view == "scenery":
        return is_scenery(item)
    return False


def browse_key(item):
    """Best first when there is no text query: aesthetic, then keeper, then uuid."""
    aesthetic = _numeric_score(item, "aesthetic")
    keeper = _numeric_score(item, "keeper")
    return (
        -(aesthetic if aesthetic is not None else -1),
        -(keeper if keeper is not None else -1),
        item.get("uuid") or "",
    )


def apply_boosts(hits: list[dict], boosts: dict) -> list[dict]:
    """Re-rank fused hits. Order is unchanged when every boost is 0."""
    if not hits:
        return []
    if not boosts or all((weight or 0) <= 0 for weight in boosts.values()):
        return hits
    ranked = []
    for hit in hits:
        blended = blend_score(hit["score"], hit, boosts)
        ranked.append({**hit, "score": round(blended, 4)})
    ranked.sort(key=lambda hit: (-hit["score"], -hit.get("similarity", 0.0), hit["uuid"]))
    return ranked
