"""Compare the old keyword blend with the hybrid ranker on a tiny labeled set.

Run from the repo: python eval_search.py

The "before" ranker is the previous formula: caption cosine at weight 1.0,
FTS over one combined document at weight 0.35, no date or name understanding.
The "after" ranker is search.rank. Neither step calls Ollama. Cosines are
chosen so a merely similar caption would beat the exact photo under the old
weights.
"""
import tempfile
import time
from pathlib import Path

import numpy as np

import db
import search


CASES = [
    {
        "query": "beach",
        "expect": "beach2023",
        "note": "the word beach beats a closer caption that never says it",
    },
    {
        "query": "beach 2023",
        "expect": "beach2023",
        "note": "the year keeps the 2023 beach above the 2024 one",
    },
    {
        "query": "Mom in Paris",
        "expect": "paris_mom",
        "note": "a known person and place",
    },
    {
        "query": "sunset japan",
        "expect": "japan_sunset",
        "note": "Japan beats a closer sunset somewhere else",
    },
    {
        "query": "receipt",
        "expect": "receipt",
        "note": "the capture type beats a similar blank page",
    },
    {
        "query": '"keep out"',
        "expect": "sign",
        "note": "the quoted phrase, not the same words apart",
    },
    {
        "query": "Sam",
        "expect": "sam",
        "note": "a face name",
    },
    {
        "query": "summer hike",
        "expect": "summer_hike",
        "note": "the season, not the same caption in winter",
    },
]


def _unit(axis, n=16):
    vec = np.zeros(n, dtype=np.float32)
    vec[axis] = 1.0
    return vec


def photos():
    """Cosine against axis 0 is the query. Higher axis-0 weight means a closer meaning."""
    def vec(cosine):
        # Mix the query axis with an orthogonal axis so the vector stays unit length.
        out = np.zeros(16, dtype=np.float32)
        out[0] = cosine
        out[1] = np.sqrt(max(0.0, 1.0 - cosine * cosine))
        return out

    found = [
        dict(uuid="beach2023", description="kids playing at the beach", place="Carmel",
             date="2023-07-04T00:00:00+00:00", persons=[], vector=vec(0.2)),
        dict(uuid="beach2024", description="kids playing at the beach", place="Carmel",
             date="2024-07-04T00:00:00+00:00", persons=[], vector=vec(0.55)),
        dict(uuid="vibe_shore", description="golden sand and waves at dusk", place="Carmel",
             date="2023-07-04T00:00:00+00:00", persons=[], vector=vec(0.96)),
        dict(uuid="paris_mom", description="a street cafe", place="Paris, France",
             date="2019-05-01T00:00:00+00:00", persons=["Mom"], vector=vec(0.15)),
        dict(uuid="japan_sunset", description="sunset over the temple", place="Kyoto, Japan",
             date="2018-09-01T00:00:00+00:00", persons=[], vector=vec(0.25)),
        dict(uuid="ca_sunset", description="sunset over the pacific", place="Big Sur",
             date="2018-09-01T00:00:00+00:00", persons=[], vector=vec(0.93)),
        dict(uuid="receipt", description="a paper slip on a table", place=None,
             date="2020-01-02T00:00:00+00:00", persons=[], capture="receipt", vector=vec(0.1)),
        dict(uuid="blank", description="a flat white rectangle on a desk", place=None,
             date="2020-01-02T00:00:00+00:00", persons=[], vector=vec(0.9)),
        dict(uuid="sign", description='a red sign that says keep out', place=None,
             date="2017-03-03T00:00:00+00:00", persons=[], vector=vec(0.1)),
        dict(uuid="apart", description="keep the dog out of the garden", place=None,
             date="2017-03-03T00:00:00+00:00", persons=[], vector=vec(0.88)),
        dict(uuid="sam", description="a portrait outdoors", place="Austin",
             date="2016-04-04T00:00:00+00:00", persons=["Sam"], vector=vec(0.12)),
        dict(uuid="summer_hike", description="a hike along the trail", place="Yosemite",
             date="2022-08-02T00:00:00+00:00", persons=[], vector=vec(0.3)),
        dict(uuid="winter_hike", description="a hike along the trail", place="Yosemite",
             date="2022-01-15T00:00:00+00:00", persons=[], vector=vec(0.97)),
    ]
    for index in range(40):
        found.append(dict(
            uuid=f"filler{index}",
            description=f"a city street corner number {index}",
            place="Austin",
            date="2021-02-02T00:00:00+00:00",
            persons=[],
            vector=vec(0.82),
        ))
    return found


def _document(photo):
    parts = [photo["description"]]
    if photo.get("place"):
        parts.append(photo["place"])
    if photo.get("persons"):
        parts.append(" ".join(photo["persons"]))
    if photo.get("capture"):
        parts.append(photo["capture"])
    parts.append(search.date_tokens(photo["date"]))
    return " ".join(parts)


def legacy_terms(query):
    """The old tokenizer kept years and seasons. It had no date understanding."""
    text = (query or "").replace('"', " ")
    terms = []
    seen = set()
    for word in search._WORD.findall(text):
        key = word.casefold()
        if len(key) < 2 or key in search._STOP or key in seen:
            continue
        seen.add(key)
        terms.append(key)
    return terms


def legacy_keyword_ids(query, rows):
    """Old FTS shape: one document column, OR of the words, no phrases or dates."""
    terms = legacy_terms(query)
    if not terms:
        return []
    scored = []
    for photo in rows:
        text = _document(photo).casefold()
        hits = sum(1 for term in terms if term in text)
        if hits:
            scored.append((hits, photo["uuid"]))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [uuid for _, uuid in scored]


def legacy_rank(query, rows):
    """Caption weight 1.0, keyword weight 0.35, one combined document."""
    scores = np.array([photo["vector"][0] for photo in rows], dtype=np.float32)
    keywords = legacy_keyword_ids(query, rows)
    # Reimplement the old fuse so this file still measures that formula
    # after search.fuse learned tiers.
    n = len(rows)
    order = np.argsort(-scores, kind="stable")
    fused = {}
    similarity = {}
    for rank, idx in enumerate(order, start=1):
        uuid = rows[idx]["uuid"]
        similarity[uuid] = float(scores[idx])
        fused[uuid] = 1.0 / (search.RRF_K + rank)
    for rank, uuid in enumerate(keywords, start=1):
        if rank > 30:
            break
        fused[uuid] = fused.get(uuid, 0.0) + 0.35 / (search.RRF_K + rank)
        similarity.setdefault(uuid, 0.0)
    ranked = sorted(fused, key=lambda uuid: (-fused[uuid], uuid))
    return ranked


def hybrid_rank(query, rows):
    meta = [
        {"uuid": photo["uuid"], "date": photo["date"], "place": photo.get("place"),
         "persons": photo.get("persons") or []}
        for photo in rows
    ]
    scores = np.array([photo["vector"][0] for photo in rows], dtype=np.float32)
    hits = search.rank(scores, meta, search.prepare(query), limit=len(rows))
    return [hit["uuid"] for hit in hits]


def _metrics(rows_by_query):
    top1 = 0
    mrr = 0.0
    for case, ranked in rows_by_query:
        expect = case["expect"]
        if expect in ranked:
            rank = ranked.index(expect) + 1
            mrr += 1.0 / rank
            top1 += int(rank == 1)
        else:
            rank = None
        case["_rank"] = rank
    n = len(rows_by_query)
    return top1 / n, mrr / n


def _load(rows):
    blob = np.zeros(4, dtype=np.float32).tobytes()
    conn = db.connect()
    try:
        for photo in rows:
            conn.execute(
                """INSERT INTO photos (
                    uuid, path, is_derivative, date_taken, date_modified, labels, model,
                    embedding, indexed_at, description, place, persons
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    photo["uuid"], "/tmp/x", 0, photo["date"], photo["date"], "[]", "eval",
                    blob, photo["date"], photo["description"], photo.get("place"),
                    __import__("json").dumps(photo.get("persons") or []),
                ),
            )
            if photo.get("capture"):
                db.upsert_feature(
                    conn, photo["uuid"], "capture", "eval",
                    category=photo["capture"], flag=1,
                )
        search.backfill_fts(conn)
        conn.commit()
    finally:
        conn.close()


def _bench_vectors():
    rng = np.random.default_rng(0)
    matrix = rng.standard_normal((35000, 768)).astype(np.float32)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    query = matrix[0]
    started = time.perf_counter()
    for _ in range(3):
        matrix @ query
    return (time.perf_counter() - started) / 3


def _bench_fts():
    conn = db.connect()
    try:
        conn.execute("DELETE FROM photos_fts")
        batch = []
        for i in range(35000):
            word = "beach" if i % 50 == 0 else f"note{i % 97}"
            batch.append((f"p{i}", word, "", "", "", "", "", "", word, "2023 summer"))
        conn.executemany(
            "INSERT INTO photos_fts (uuid, description, place, albums, persons, scene, "
            "people, capture, text, dates) VALUES (?,?,?,?,?,?,?,?,?,?)",
            batch,
        )
        conn.commit()
        started = time.perf_counter()
        for _ in range(5):
            conn.execute(
                "SELECT uuid FROM photos_fts WHERE photos_fts MATCH ? "
                "ORDER BY bm25(photos_fts, 0, 1, 8, 5, 10, 4, 3, 6, 2, 4) LIMIT 200",
                ('"beach" OR beach*',),
            ).fetchall()
        return (time.perf_counter() - started) / 5
    finally:
        conn.close()


def main():
    root = Path(tempfile.mkdtemp(prefix="photosearch-eval-"))
    data = root / "PhotoSearch"
    db.DATA_DIR = data
    db.DB_PATH = data / "photosearch.db"
    db.THUMB_DIR = data / "thumbs"
    db.VERSION_FILE = data / "index.version"
    db.LOCK_FILE = data / "index.lock"
    rows = photos()
    _load(rows)

    before = []
    after = []
    print(f"{'query':<16} {'expect':<14} {'before':<8} {'after':<8}")
    for case in CASES:
        old = legacy_rank(case["query"], rows)
        new = hybrid_rank(case["query"], rows)
        before.append((case, old))
        after.append((case, new))
        old_rank = old.index(case["expect"]) + 1 if case["expect"] in old else None
        new_rank = new.index(case["expect"]) + 1 if case["expect"] in new else None
        print(f"{case['query']:<16} {case['expect']:<14} {str(old_rank):<8} {str(new_rank):<8}")
    old_top1, old_mrr = _metrics(before)
    new_top1, new_mrr = _metrics(after)
    print()
    print(f"before  top1 {old_top1:.2f}  MRR {old_mrr:.3f}")
    print(f"after   top1 {new_top1:.2f}  MRR {new_mrr:.3f}")
    vector_s = _bench_vectors()
    keyword_s = _bench_fts()
    print(f"35k caption dot product  {vector_s * 1000:.1f} ms")
    print(f"35k keyword query        {keyword_s * 1000:.1f} ms")
    return new_top1, new_mrr


if __name__ == "__main__":
    main()
