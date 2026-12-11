# Photo search

Search an Apple Photos library with plain text. The app runs entirely on your Mac. It embeds every photo with EmbeddingGemma 2, served locally by Ollama, stores the vectors in SQLite, and serves a search page on localhost. A query such as "kids at the beach" or "snowy mountains at sunset" is embedded in the same vector space as the photos and matched by cosine similarity.

Version 1 is an indexer, a database, a search server, and a single-file frontend. It does not caption photos, run OCR, search faces, index video, mix in keyword ranking, or ship a native app. Those are sketched at the end.

The size target is 10k to 50k photos. At that size a brute-force scan of one numpy matrix is a few milliseconds, so there is no vector index. The database is about 3 KB per photo (768 floats). Thumbnails are about 40 KB each.

## Architecture

```
 Photos.photoslibrary ──(osxphotos, read-only)──▶ index.py ──▶ photosearch.db  (vectors + metadata)
                                                     ▲       └▶ thumbs/<uuid>.jpg
                    Ollama (localhost:11434) ◀───────┤ └ touches index.version when done
                    embeddinggemma-2         ◀───┐                     │
 browser ◀── static/index.html ◀── server.py ──┘◀── reloads vectors when index.version changes
                                      │
                                      └── POST /api/index runs index.py in the background
```

Ollama runs the model for both the indexer and the search server. Neither loads model weights, so the virtualenv stays small and there is no PyTorch install.

`python index.py` is its own process. **Index now** runs that same indexer on a background thread inside the server. Either way the two sides share nothing except the data directory, and a run does not block search. The server picks up new photos on the next query after a run finishes and updates `index.version`.

```
db.py            paths, schema, connection helper
embedder.py      Ollama /api/embed client (shared by the indexer and the server)
index.py         incremental indexer (CLI and the server's background job)
server.py        FastAPI search API, on-demand indexing, and static files
static/index.html
```

Data lives outside the repo, in `~/Library/Application Support/PhotoSearch/`: `photosearch.db`, `thumbs/`, `index.version`, and `index.lock`.

The primary key is the Photos UUID, which stays stable across edits, renames, and album moves. `date_modified` is what the indexer compares to decide whether to re-embed. `model` records which embedding produced the vector, so a later model swap re-embeds without wiping the database.

## Requirements

- macOS 13 or later on Apple Silicon
- Python 3.11+
- A recent Ollama

Image input to Ollama's `/api/embed` is new. EmbeddingGemma 2 support was merged in October 2026, so update Ollama before you start. This project does not vendor model weights and does not check that a given Ollama build actually has the model.

## Setup

Pull the model and check it:

```bash
ollama pull embeddinggemma-2:440m
ollama show embeddinggemma-2:440m    # capabilities should list vision
```

The `440m` tag is the text + vision build. The full `740m` build adds an audio encoder this app does not use. If `ollama show` does not list vision, you are on an old Ollama or the wrong tag. Stick to the default or bf16 builds. The model card warns that float16 silently produces NaN or degraded vectors.

Then the Python side, from a clone of this repo:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

That installs `osxphotos`, `requests`, `pillow`, `pillow-heif`, `fastapi`, `uvicorn[standard]`, and `numpy`.

**Full Disk Access.** `osxphotos` reads the library's internal database, and macOS blocks that by default. Open System Settings → Privacy & Security → Full Disk Access and add your terminal app (Terminal, iTerm, or whatever you use). That covers both `python index.py` and a server you start from the same terminal. A server started by launchd does not inherit it; that case is under [Keep it updated](#keep-it-updated).

**Thumbnails when the full photo is not downloaded.** If Photos is set to "Optimize Mac Storage", the original — and the edited file, when there is one — may not be on disk. The indexer then uses a local preview. It picks the largest file in `path_derivatives` that exists. When that list is empty, it checks any other thumbnail or preview path osxphotos exposes (for example `path_thumbnail` or `path_preview`). Those rows are stored with `is_derivative = 1`, embedded, and given a JPEG thumbnail immediately, so they are searchable before the full photo is downloaded. A later run upgrades them to the full file once it is on disk and re-embeds. The embedder shrinks every image to 768px on the long side, so a preview searches about as well as the original. Photos with no local file at all are skipped and counted in the run summary.

If iCloud removes the source file after a photo was indexed, `/api/image/{uuid}` does not 404. It serves the cached thumbnail in `thumbs/<uuid>.jpg`. An unknown UUID still 404s, and so does a photo whose source file and cached thumbnail are both missing.

**Treat the library as read-only.** Nothing here writes to `Photos.photoslibrary`, and nothing should. Don't open the library's SQLite file with your own connection.

## First run

Start with one album so the first loop is short, then do the full library. Ollama has to be running first (the menu bar app, or `ollama serve`).

```bash
source .venv/bin/activate
python index.py --album "Favorites"     # quick sanity check
python index.py                          # full library
uvicorn server:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000. Once the server is up, **Index now** on that page runs the indexer for you. The terminal commands above do the same work.

The first full run is the slow one. There are no reliable throughput numbers for EmbeddingGemma 2 through Ollama yet, so time the album run and extrapolate. The indexer prints photos per second as it goes. HEIC decoding on the Python side is often a real share of the time too. If it is slow, try a larger `BATCH_SIZE` in `index.py` before anything else. Later runs only touch what changed and usually finish in seconds.

The page is a search box, a masonry grid of thumbnails, and a click-to-enlarge view. The score in the viewer is raw cosine similarity. Text-to-image scores sit well below text-to-text scores, and the number only means something relative to other results for the same query. Look at a few queries on your own library before deciding whether a cutoff makes sense. The score is there for debugging.

## Keep it updated

Indexing is on demand. Nothing runs on a timer.

With the server up, use **Index now** (it reads **Re-index** once the library has been indexed). The button calls `POST /api/index`, stays disabled while the job runs, and polls `GET /api/index/status` until the job succeeds or fails. It then refreshes the photo count. If a search is already on screen, it runs that search again. The server reloads its in-memory vectors when `index.version` changes, so the new photos are searchable without a restart.

`POST /api/index` returns as soon as the run has been accepted. The body may be empty. An optional album limits the run, either as JSON (`{"album": "Favorites"}`) or as a query parameter (`?album=Favorites`). Omit it to index the whole library. The response is `202 Accepted` when a run starts, and `409 Conflict` with `{"detail": "An index job is already running"}` when one is already in progress.

`GET /api/index/status` describes the latest job. The same object is on `GET /api/stats` as `index`:

| Field | Meaning |
|---|---|
| `state` | `idle`, `running`, `succeeded`, or `failed` |
| `started_at`, `finished_at` | UTC timestamps, or null |
| `album` | The album for this run, or null for the whole library |
| `summary` | Counts from the run, once it finishes |
| `error` | The last error, when the run failed |

The CLI is the same indexer:

```bash
python index.py --album "Favorites"
python index.py
```

A file lock (`index.lock`) covers every run, whether it started from the button, the API, or the CLI. A second run does not start. The CLI prints `Another index run is in progress; exiting.` The API returns 409 when it can see the lock or an in-process job. If the lock is taken in the gap after the 202, the job is recorded as failed with that same message.

Ollama has to be running. If it is not, the job fails with `Can't reach Ollama` and does not write photo rows. Set Ollama to open at login (Ollama's settings, or System Settings → General → Login Items). A crash in the middle of a run is different: each batch is committed, so the next run continues with whatever already landed. Search keeps working during a run.

**Full Disk Access for a launchd server.** A server you start from a terminal that already has Full Disk Access can index. launchd does not inherit that permission. Grant it to the real Python binary. The venv's `python` is a symlink, so find the real one and add that path in System Settings:

```bash
.venv/bin/python -c "import os, sys; print(os.path.realpath(sys.executable))"
```

To leave the server up, a launchd agent can run uvicorn with `KeepAlive`. Bind it to loopback. This does not schedule indexing. You still use the button, the API, or the CLI.

```xml
<key>Label</key><string>com.you.photosearch.server</string>
<key>ProgramArguments</key>
<array>
  <string>/Users/you/photosearch/.venv/bin/uvicorn</string>
  <string>server:app</string>
  <string>--host</string>
  <string>127.0.0.1</string>
  <string>--port</string>
  <string>8000</string>
</array>
<key>WorkingDirectory</key><string>/Users/you/photosearch</key>
<key>KeepAlive</key><true/>
<key>RunAtLoad</key><true/>
```

### How changes flow through

| What happens in Photos | What the next run does |
|---|---|
| New photo imported or synced | Embeds it, makes a thumbnail |
| Photo edited (crop, filter) | `date_modified` changed, so it re-embeds from the edited file |
| iCloud original finishes downloading | Upgrades a thumbnail or preview (`is_derivative = 1`) to the full photo and re-embeds |
| Photo deleted | Removes the row and thumbnail (full-library runs only; `--album` does not delete) |
| You change `MODEL`, `DIM`, or the text prefix in `embedder.py` | `MODEL_ID` changes, so the next run re-embeds everything. It is resumable. |

Changing the model gives a mixed index while the re-embed runs. Rows from the old model live in a different vector space and will rank badly. For a personal app that is fine; let one run finish before searching. If it ever matters, filter the server's load query to `WHERE model = ?` for the current model.

A photo is re-embedded when any of these is true:

- Its UUID is not in the database yet.
- Its `date_modified` changed.
- It was embedded from a thumbnail or preview (`is_derivative = 1`) and the full photo is now on disk.
- It was embedded with a different `MODEL_ID`.

Text queries are prefixed with `task: search result | query: ` because EmbeddingGemma 2 was trained with instruction prefixes and Ollama sends text verbatim. Images are sent with no prefix. Ollama cannot decode HEIC, so Pillow (with `pillow-heif`) opens every file, applies EXIF rotation, shrinks the long side to 768px, and sends a JPEG. Ollama returns unit vectors; this client normalizes again so a truncated `dimensions` value (256 or 512) still makes the dot product a cosine.

The version file is how the server knows to reload. The database file's mtime is the wrong signal, because in WAL mode writes land in the `-wal` file first.

## Security

Bind the server to `127.0.0.1` only, as in the command above. It hands your photos to anyone who can reach the port, and there is no auth. Do not put it on `0.0.0.0` or behind a tunnel you do not control.

`/api/image/{uuid}` only opens paths that are already stored in the database, or the cached thumbnail for that same UUID. The UUID in the URL is a lookup key, not a filesystem path. When the recorded file is gone, the cached thumbnail is served only if that UUID is in the index.

## Tests

The automated suite runs on Linux. It does not open a Photos library or talk to Ollama. `osxphotos` is replaced with fake `PhotoInfo` objects pointed at generated JPEGs (and a HEIC, when Pillow can write one). Ollama's `/api/embed` is replaced with a deterministic fake that returns non-unit vectors, so the suite can check that they are normalized. The data directory is redirected to a temp folder.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
pytest
```

GitHub Actions runs that on Ubuntu with Python 3.11 (`.github/workflows/tests.yml`).

What the suite covers:

- A new photo is embedded and gets a thumbnail.
- An edited photo (`date_modified` changes) is re-embedded.
- A deleted photo loses its row and thumbnail, including when an `--album` run must not delete it.
- A preview is upgraded to the original once that file is on disk.
- A `MODEL_ID` change re-embeds.
- The lock makes an overlapping CLI run exit with "Another index run is in progress".
- `POST /api/index` starts a background run. `GET /api/index/status` reports running, succeeded (with a summary), and failed (including "Can't reach Ollama"). A second request while that job or the file lock is held returns 409.
- A photo with only a thumbnail or derivative on disk is embedded with `is_derivative = 1` and upgraded when the full file appears.
- `/api/image` serves the cached thumbnail when the recorded source file is missing, and 404s when the UUID is unknown or neither file exists.
- A crash after the first batch keeps those rows, and the next run embeds only the rest.
- Ollama being unreachable raises "Can't reach Ollama" and writes no photo rows, thumbnails, or version bump.
- Text queries get the task prefix and images do not.
- Vectors are re-normalized, including a zero vector, which stays finite.
- Search ranks by cosine, and stats report the count.
- The server reloads when `index.version` changes, and not merely because a row was committed.
- `/api/image` converts HEIC to JPEG, shrinks a large JPEG, and 404s on an unknown UUID.
- An empty index returns 0 results and does not contact the embedder.
- If Ollama is down and the index is not empty, `/api/search` returns 503 with the "Can't reach Ollama" message. The page shows that text.
- `/` and `/thumbs/...` are served.

### Manual testing checklist

These need a real Mac, a Photos library, and Ollama. The Linux suite cannot see them.

- Index one album, search for something you know is in it, and confirm it shows up near the top.
- Edit a photo in Photos (a heavy crop works well), run the indexer, and confirm the log says 1 to embed and the thumbnail updates.
- Delete a test photo, run the indexer, and confirm the row count drops by 1.
- Click Index now, wait for the finished message, and search for a photo you know was added.
- Run `index.py` twice at once, or start it while a server job is running. The second one should refuse to overlap.
- Kill the indexer halfway through a big run, start it again, and confirm it picks up where it left off.
- Search while the indexer is running. Search should keep working, then reflect the new photos on the first query after the run ends.
- Open a HEIC photo in the viewer to confirm the server converts it.
- If the server is started by launchd, trigger Index now and confirm the library opens. A Full Disk Access failure shows up as the job's error, not as an empty search.
- Quit Ollama and run the indexer. It should exit with the "Can't reach Ollama" message and write nothing.
- Search for something photographed in a screenshot or sign ("parking sign", "wifi password"). EmbeddingGemma 2 can sometimes match text inside images, but nobody has published a solid evaluation of that, so this tells you whether you need the OCR step below.

## Known limits and what to build next

Ordered roughly by payoff per hour of work.

1. **Better image model.** EmbeddingGemma 2 trades some image quality for size. On Google's published MMEB image numbers, Qwen3-VL-Embedding-2B scores far higher (75.0 vs 57.3), at about 3x the parameters. If that model or a successor is available in Ollama, it is a one-line change to `MODEL` and `DIM`. The `model` column handles the migration. This repo does not claim that model is in Ollama today.
2. **Filters.** Dates, GPS, and Apple's labels are already stored. Add `from`/`to` query params and filter the candidate rows before the dot product. Place names need reverse geocoding, but `osxphotos` also exposes `p.place`, which can go in a new column.
3. **Hybrid ranking with Apple labels.** Put labels into an SQLite FTS5 table, run a keyword search alongside the vector search, and merge the two ranked lists with reciprocal rank fusion. This helps on queries with an exact object name.
4. **VLM captions and OCR.** Add a second, slower pass that captions each photo with a local vision model on the same Ollama server, and runs Apple's Vision framework OCR on screenshots and documents. Embed the captions with EmbeddingGemma 2 too (using its document prefix, `title: none | text: `), so captions and photos share one vector space, and add them to the hybrid ranking. Matching text that appears inside a photo is unevaluated today; don't treat a lucky screenshot query as evidence that OCR is unnecessary.
5. **Video.** Sample 3 to 5 frames per video, embed each, and score the video by its best frame.
6. **Native app.** Port to Swift with PhotoKit. `PHPersistentChangeToken` replaces the full metadata scan with a "what changed since last time" query, and EmbeddingGemma 2 can run on-device through MLX or a Core ML conversion instead of Ollama.
