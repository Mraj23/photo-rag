import json
import re
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np

import db
import features as features_mod

# Reciprocal rank fusion. k=60 keeps rank 1 from swamping the rest of a list.
# When a query has an exact term or phrase match, the keyword list weighs at
# least as much as caption cosine. When keyword hits are scarce, cosine is
# the fallback. Image vectors are not in this mix.
RRF_K = 60
VECTOR_WEIGHT = 1.0
KEYWORD_WEIGHT = 1.15
FALLBACK_KEYWORD_WEIGHT = 0.45
EXACT_VECTOR_WEIGHT = 0.85
EXACT_TIER = 5.0
VECTOR_POOL = 300
KEYWORD_POOL = 200
EXACT_POOL = 500
FEW_KEYWORD_HITS = 5

_WORD = re.compile(r"[^\W_]+", re.UNICODE)
_QUOTE = re.compile(r'"([^"]+)"')
_YEAR = re.compile(r"(?:19|20)\d{2}")
_STOP = frozenset(
    "a an the of in on at to for and or with from by into over under".split()
)
_MONTHS = (
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
)
_MONTH_INDEX = {name: index for index, name in enumerate(_MONTHS, start=1)}
_SEASON_MONTHS = {
    "winter": frozenset({12, 1, 2}),
    "spring": frozenset({3, 4, 5}),
    "summer": frozenset({6, 7, 8}),
    "autumn": frozenset({9, 10, 11}),
    "fall": frozenset({9, 10, 11}),
}
_SEASON_OF_MONTH = {
    12: "winter", 1: "winter", 2: "winter",
    3: "spring", 4: "spring", 5: "spring",
    6: "summer", 7: "summer", 8: "summer",
    9: "autumn", 10: "autumn", 11: "autumn",
}
_CAPTURE_WORDS = frozenset(features_mod.CAPTURE.categories) - {"none"}
# bm25 weights follow photos_fts column order. uuid is unindexed.
# Names and places outweigh a long caption, which would otherwise dominate.
BM25_WEIGHTS = (0, 1.0, 8.0, 5.0, 10.0, 4.0, 3.0, 6.0, 2.0, 4.0)
_FTS_FIELDS = (
    "description", "place", "albums", "persons", "scene", "people", "capture", "text", "dates",
)


@dataclass
class ParsedQuery:
    original: str
    phrases: list[str]
    terms: list[str]
    embed_text: str
    years: list[int]
    months: frozenset
    places: list[str]
    persons: list[str]


def _quote_token(token: str) -> str:
    return '"' + token.replace('"', "") + '"'


def _json_names(value) -> list[str]:
    if isinstance(value, list):
        raw = value
    elif not value:
        return []
    else:
        try:
            raw = json.loads(value)
        except (TypeError, json.JSONDecodeError):
            return []
    if not isinstance(raw, list):
        return []
    return [item.strip() for item in raw if isinstance(item, str) and item.strip()]


def _name_tokens(value) -> list[str]:
    tokens = []
    for word in _WORD.findall(value or ""):
        key = word.casefold()
        if len(key) >= 3 and key not in _STOP and key not in _MONTH_INDEX and key not in _SEASON_MONTHS:
            tokens.append(key)
    return tokens


def load_vocabulary(conn=None):
    """Place and person tokens already stored. This does not call Ollama."""
    own = conn is None
    if own:
        conn = db.connect()
    places, persons = set(), set()
    try:
        for place, raw in conn.execute("SELECT place, persons FROM photos"):
            for name in _json_names(raw):
                persons.update(_name_tokens(name))
            places.update(_name_tokens(place or ""))
    finally:
        if own:
            conn.close()
    places -= persons
    places -= _CAPTURE_WORDS
    return places, persons


def parse_query(text: str, places=frozenset(), persons=frozenset()) -> ParsedQuery:
    """Split a query into phrases, dates, names, and the words left for search.

    A year, month, or season is a date constraint. A token that equals a place
    or person already in the library is a name constraint. Those words still
    participate in keyword search. The embed text drops only the date words,
    so "beach 2023" means "beach" and the year 2023.
    """
    original = text or ""
    phrases = []
    for phrase in _QUOTE.findall(original):
        cleaned = " ".join(phrase.split()).casefold()
        if cleaned:
            phrases.append(cleaned)
    rest = _QUOTE.sub(" ", original)
    years = []
    months = set()
    place_hits = []
    person_hits = []
    terms = []
    seen = set()
    for word in _WORD.findall(rest):
        key = word.casefold()
        if len(key) < 2 or key in _STOP or key in seen:
            continue
        seen.add(key)
        if _YEAR.fullmatch(key):
            years.append(int(key))
            continue
        if key in _MONTH_INDEX:
            months.add(_MONTH_INDEX[key])
            continue
        if key in _SEASON_MONTHS:
            months.update(_SEASON_MONTHS[key])
            continue
        if key in persons:
            person_hits.append(key)
        elif key in places:
            place_hits.append(key)
        terms.append(key)
    # Date words are not part of the meaning. Stopwords stay, so the embedder
    # still sees a normal sentence such as "snowy mountains at sunset".
    embed_words = []
    for word in _WORD.findall(rest):
        key = word.casefold()
        if _YEAR.fullmatch(key) or key in _MONTH_INDEX or key in _SEASON_MONTHS:
            continue
        embed_words.append(word)
    for phrase in phrases:
        embed_words.append(phrase)
    embed = " ".join(embed_words).strip() or original.strip()
    return ParsedQuery(
        original=original,
        phrases=phrases,
        terms=terms,
        embed_text=embed,
        years=years,
        months=frozenset(months),
        places=place_hits,
        persons=person_hits,
    )


def prepare(text: str) -> ParsedQuery:
    places, persons = load_vocabulary()
    return parse_query(text, places, persons)


def fts_query(text) -> str | None:
    """FTS5 MATCH text. Quoted phrases are required. Other words are OR-ed.

    A word of three letters or more is also a prefix, so "bea" can find "beach".
    Stopwords and single letters are dropped.
    """
    parsed = text if isinstance(text, ParsedQuery) else parse_query(text)
    phrases = [_quote_token(phrase) for phrase in parsed.phrases]
    optional = []
    for term in parsed.terms:
        optional.append(_quote_token(term))
        if len(term) >= 3:
            optional.append(term + "*")
    if phrases and optional:
        return " AND ".join(phrases) + " AND (" + " OR ".join(optional) + ")"
    if phrases:
        return " AND ".join(phrases)
    if optional:
        return " OR ".join(optional)
    return None


def _all_terms_query(parsed: ParsedQuery) -> str | None:
    bits = [_quote_token(phrase) for phrase in parsed.phrases]
    bits.extend(_quote_token(term) for term in parsed.terms)
    if not bits:
        return None
    return " AND ".join(bits)


def _phrase_query(parsed: ParsedQuery) -> str | None:
    if not parsed.phrases:
        return None
    return " AND ".join(_quote_token(phrase) for phrase in parsed.phrases)


def _fts_uuids(match: str | None, limit: int) -> list[str]:
    if not match:
        return []
    conn = db.connect()
    try:
        sql = (
            "SELECT uuid FROM photos_fts WHERE photos_fts MATCH ? "
            "ORDER BY bm25(photos_fts, "
            + ", ".join("?" for _ in BM25_WEIGHTS)
            + ")"
        )
        params = [match, *BM25_WEIGHTS]
        if limit and limit > 0:
            sql += " LIMIT ?"
            params.append(limit)
        try:
            rows = conn.execute(sql, params).fetchall()
        except sqlite3.OperationalError:
            return []
    finally:
        conn.close()
    return [row[0] for row in rows]


def keyword_uuids(query, limit: int = KEYWORD_POOL) -> list[str]:
    parsed = query if isinstance(query, ParsedQuery) else prepare(query)
    return _fts_uuids(fts_query(parsed), limit)


def _weights(n_exact: int, n_keyword: int) -> tuple[float, float]:
    """Vector weight, keyword weight. Exact matches lean on keywords."""
    if n_exact >= 1:
        return EXACT_VECTOR_WEIGHT, KEYWORD_WEIGHT
    if n_keyword < FEW_KEYWORD_HITS:
        return VECTOR_WEIGHT, FALLBACK_KEYWORD_WEIGHT
    return VECTOR_WEIGHT, KEYWORD_WEIGHT


def fuse(
    scores: np.ndarray,
    meta: list[dict],
    keyword_ids: list[str],
    limit: int,
    exact_ids: list[str] | None = None,
) -> list[dict]:
    """Order photos by tier, then weighted reciprocal rank fusion.

    Tier 2 is a photo that contains every query term or the quoted phrase.
    Those sort above a photo that only matches the caption's meaning. Tier 0
    is everyone else. Inside a tier, keyword rank and caption cosine combine.
    """
    n = len(meta)
    if n == 0 or limit <= 0:
        return []
    scores = np.asarray(scores, dtype=np.float32)
    uuid_at = [item["uuid"] for item in meta]
    index_of = {uuid: i for i, uuid in enumerate(uuid_at)}
    exact = {uuid for uuid in (exact_ids or []) if uuid in index_of}

    pool = min(VECTOR_POOL, n)
    if pool == n:
        order = np.argsort(-scores, kind="stable")
    else:
        part = np.argpartition(-scores, pool - 1)[:pool]
        order = part[np.argsort(-scores[part], kind="stable")]

    vec_rank = {}
    similarity = {}
    for rank, idx in enumerate(order, start=1):
        uuid = uuid_at[idx]
        vec_rank[uuid] = rank
        similarity[uuid] = float(scores[idx])

    # Exact rows lead the keyword list even when BM25 ranked a looser hit higher.
    ordered_keywords = []
    seen = set()
    for uuid in list(exact_ids or []) + list(keyword_ids or []):
        if uuid in seen or uuid not in index_of:
            continue
        seen.add(uuid)
        ordered_keywords.append(uuid)
        if len(ordered_keywords) >= max(KEYWORD_POOL, len(exact)):
            break
    kw_rank = {uuid: rank for rank, uuid in enumerate(ordered_keywords, start=1)}
    vec_w, kw_w = _weights(len(exact), len(kw_rank))

    fused = {}
    for uuid, rank in vec_rank.items():
        similarity.setdefault(uuid, float(scores[index_of[uuid]]))
        tier = EXACT_TIER if uuid in exact else 0.0
        fused[uuid] = tier + vec_w / (RRF_K + rank)
    for uuid, rank in kw_rank.items():
        idx = index_of[uuid]
        similarity.setdefault(uuid, float(scores[idx]))
        tier = EXACT_TIER if uuid in exact else 0.0
        base = tier + vec_w / (RRF_K + vec_rank[uuid]) if uuid in vec_rank else tier
        fused[uuid] = base + kw_w / (RRF_K + rank)

    ranked = sorted(fused, key=lambda uuid: (-fused[uuid], -similarity.get(uuid, 0.0), uuid))
    hits = []
    for uuid in ranked[:limit]:
        hits.append({
            **meta[index_of[uuid]],
            "score": round(fused[uuid], 4),
            "similarity": round(similarity[uuid], 4),
        })
    return hits


def _parse_when(value):
    if isinstance(value, datetime):
        return value
    if not value:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None


def _words(value) -> set[str]:
    return {word.casefold() for word in _WORD.findall(value or "")}


def _constrain(meta, scores, parsed: ParsedQuery):
    """Apply understood names and dates. If nothing matches, keep the full set."""
    if not (parsed.years or parsed.months or parsed.places or parsed.persons):
        return meta, scores
    scores = np.asarray(scores)
    keep = []
    for index, item in enumerate(meta):
        if parsed.years or parsed.months:
            when = _parse_when(item.get("date"))
            if when is None:
                continue
            if parsed.years and when.year not in parsed.years:
                continue
            if parsed.months and when.month not in parsed.months:
                continue
        if parsed.places and not set(parsed.places) <= _words(item.get("place")):
            continue
        if parsed.persons:
            names = set()
            for name in item.get("persons") or []:
                if isinstance(name, str):
                    names.add(name.casefold())
                    names.update(_name_tokens(name))
            if not set(parsed.persons) <= names:
                continue
        keep.append(index)
    if not keep:
        return meta, scores
    return [meta[index] for index in keep], scores[keep]


def rank(scores, meta, query, limit: int) -> list[dict]:
    """Hybrid rank. `scores[i]` is the caption cosine of `meta[i]`."""
    parsed = query if isinstance(query, ParsedQuery) else prepare(query)
    scores = np.asarray(scores, dtype=np.float32)
    if parsed.phrases:
        allow = set(_fts_uuids(_phrase_query(parsed), 0))
        if not allow:
            return []
        keep = [index for index, item in enumerate(meta) if item["uuid"] in allow]
        meta = [meta[index] for index in keep]
        scores = scores[keep] if keep else scores[:0]
    meta, scores = _constrain(meta, scores, parsed)
    if len(meta) == 0 or limit <= 0:
        return []
    keywords = keyword_uuids(parsed)
    exact = _fts_uuids(_all_terms_query(parsed), EXACT_POOL)
    return fuse(scores, meta, keywords, limit, exact_ids=exact)


def date_tokens(value) -> str:
    """Year, month name, and season stored for keyword search."""
    when = _parse_when(value)
    if when is None:
        return ""
    month = _MONTHS[when.month - 1]
    season = _SEASON_OF_MONTH[when.month]
    extra = " fall" if season == "autumn" else ""
    return f"{when.year} {month} {season}{extra}"


def _people_bits(category, detail) -> str:
    if isinstance(detail, str):
        try:
            detail = json.loads(detail) if detail else {}
        except json.JSONDecodeError:
            detail = {}
    if not isinstance(detail, dict):
        detail = {}
    bits = [detail.get("count") or category, detail.get("pose"), detail.get("energy")]
    return " ".join(bit for bit in bits if isinstance(bit, str) and bit and bit != "none")


def _extra_text(document: str, description: str, labels: list[str]) -> str:
    parts = []
    if labels:
        parts.append(" ".join(labels))
    rest = document or ""
    caption = (description or "").strip()
    if caption and rest.startswith(caption):
        rest = rest[len(caption):]
    if rest.strip():
        parts.append(rest)
    return "\n".join(parts)


def make_fields(
    *,
    description="",
    place="",
    albums=None,
    persons=None,
    labels=None,
    document="",
    date=None,
    scene="",
    people="",
    capture="",
) -> dict:
    """One FTS row. Empty strings are stored for columns with nothing to say."""
    album_names = albums if isinstance(albums, list) else _json_names(albums)
    person_names = persons if isinstance(persons, list) else _json_names(persons)
    label_names = labels if isinstance(labels, list) else _json_names(labels)
    caption = (description or "").strip()
    if not caption and document:
        caption = document.strip()
    capture_text = "" if not capture or capture == "none" else capture
    return {
        "description": caption,
        "place": place or "",
        "albums": " ".join(album_names),
        "persons": " ".join(person_names),
        "scene": scene or "",
        "people": people or "",
        "capture": capture_text,
        "text": _extra_text(document or "", description or "", label_names),
        "dates": date_tokens(date),
    }


def feature_bits(conn, uuid: str) -> dict:
    scene = people = capture = ""
    rows = conn.execute(
        "SELECT name, category, detail FROM photo_features "
        "WHERE uuid = ? AND name IN ('scene', 'people', 'capture')",
        (uuid,),
    ).fetchall()
    for name, category, detail in rows:
        if name == "scene":
            scene = category or ""
        elif name == "capture":
            capture = category or ""
        elif name == "people":
            people = _people_bits(category, detail)
    return {"scene": scene, "people": people, "capture": capture}


def fields_for_row(conn, uuid, description, place, albums, persons, labels, document, date) -> dict:
    return make_fields(
        description=description,
        place=place,
        albums=albums,
        persons=persons,
        labels=labels,
        document=document,
        date=date,
        **feature_bits(conn, uuid),
    )


def backfill_fts(conn) -> int:
    """Rebuild the keyword index from rows already stored. No Ollama calls."""
    conn.execute("DELETE FROM photos_fts")
    grouped = {}
    for uuid, name, category, detail in conn.execute(
        "SELECT uuid, name, category, detail FROM photo_features "
        "WHERE name IN ('scene', 'people', 'capture')"
    ):
        slot = grouped.setdefault(uuid, {"scene": "", "people": "", "capture": ""})
        if name == "scene":
            slot["scene"] = category or ""
        elif name == "capture":
            slot["capture"] = category or ""
        else:
            slot["people"] = _people_bits(category, detail)
    count = 0
    rows = conn.execute(
        "SELECT uuid, description, place, albums, persons, labels, document, date_taken FROM photos"
    )
    for uuid, description, place, albums, persons, labels, document, date in rows:
        fields = make_fields(
            description=description,
            place=place,
            albums=albums,
            persons=persons,
            labels=labels,
            document=document,
            date=date,
            **grouped.get(uuid, {}),
        )
        if db.upsert_fts(conn, uuid, **fields):
            count += 1
    return count


def refresh_photo(conn, uuid: str) -> None:
    """Rewrite one keyword row from the photo and feature tables."""
    row = conn.execute(
        "SELECT description, place, albums, persons, labels, document, date_taken "
        "FROM photos WHERE uuid = ?",
        (uuid,),
    ).fetchone()
    if row is None:
        db.delete_fts(conn, uuid)
        return
    description, place, albums, persons, labels, document, date = row
    db.upsert_fts(conn, uuid, **fields_for_row(
        conn, uuid, description, place, albums, persons, labels, document, date,
    ))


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
VIEWS = ("all", "best", "people", "scenery", "captures")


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
