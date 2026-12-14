import re
import sqlite3

import numpy as np

import db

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
