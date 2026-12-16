# Photo search

Search an Apple Photos library with plain text. The app runs entirely on your Mac. While indexing, a local Gemma vision model writes a description of each photo. EmbeddingGemma embeds that description, SQLite stores the vector and the text, and a search page on localhost matches a query against those vectors. A keyword index over the same text boosts exact names, places, and words that appear in the picture.

The page has two tabs, **Photos** and **Map**, a search box, and a row of category pills. **Index** sits in the corner. A pill with no text query browses that category, best photos first (higher aesthetic score, then higher keeper score). A text query uses the default caption ranking inside the selected category. The same pills and query filter the map. The filter and boost parameters below stay on the API; the page does not send them.

| Pill | Which photos |
|---|---|
| All | Everything except screenshots and documents |
| Best shots | Keeper score 7 or higher. If keeper was never scored, aesthetic at least 8 and technical at least 7 |
| People | People count is solo, couple, or group, or Photos has a face name on the photo |
| Scenery | Scene is `nature`, `city`, or `travel` |
| Screenshots & docs | Capture is screenshot, receipt, document, whiteboard, or meme |

Those captures stay out of All and every other pill, on both tabs. The scene values the model can return are `food`, `nature`, `city`, `travel`, `pets`, `events`, and `other`.

## Map

**Map** draws where photos were taken. The outline is Natural Earth 1:110m admin-0 countries, public domain, stored in the repo as `static/ne_110m_countries.geojson`. The page draws it with SVG. There is no tile server, font, or script from the network. Scroll or pinch to zoom, and drag to pan. The first open fits the map to the photos in the current category. Markers cluster as you zoom out. A cluster is a rounded thumbnail with a count. Click it and those photos open in the same masonry grid; click a photo for the caption.

The line on the map, such as "312 of 405 photos have a location", counts photos in the current category and query. Screenshots and documents stay off every pill except Screenshots & docs.

Coordinates come from the Photos library (`photo.location` in osxphotos). Missing GPS is stored as no location. So are the sentinels `0,0` and `-180,-180`, which Photos uses when a picture has no GPS. A real point on the equator is kept.

Latitude and longitude are nullable columns on `photos`. `connect()` adds them if an older database does not have them. If the library was indexed before this map, fill coordinates without captioning and without calling Ollama:

```bash
python index.py --locations
```

That only updates rows that are already indexed. A normal `python index.py` also refreshes coordinates for photos it does not re-caption. Restart the server, or wait for it to notice `index.version`, then open the Map tab.

The size target is 10k to 50k photos. At that size a brute-force scan of one numpy matrix is a few milliseconds, so there is no vector index. The database is about 3 KB per photo for the vector, plus the caption and one small feature row. Thumbnails are about 40 KB each.

## Architecture

```
 Photos.photoslibrary ──(osxphotos, read-only)──▶ index.py ──▶ photosearch.db
                                                     │            photos (caption vector + metadata)
                    Ollama (127.0.0.1:11434) ◀───────┤            photo_features (aesthetic score)
                    gemma3:4b          one JSON call: caption + features            photos_fts (keyword index)
                    embeddinggemma-2   text vectors               thumbs/<uuid>.jpg
 browser ◀── static/index.html ◀── server.py ◀── reloads when index.version changes
                                      │
                                      └── POST /api/index runs index.py in the background
```

Ollama runs both models. This process never loads weights, so the virtualenv stays small and there is no PyTorch install. Every Ollama URL is `http://127.0.0.1:11434`.

`python index.py` is its own process. The corner **Index** button runs that same indexer on a background thread inside the server. Caption and score requests are HTTP calls on that thread, so search keeps answering while a run is in progress. Each photo is committed on its own. Every 10 committed photos, and again at the end of the run, the indexer updates `index.version`. The next search or feature browse reloads from that.

```
db.py            paths, schema, migration, FTS and feature rows
embedder.py      Ollama /api/embed for caption text and queries
captioner.py     Ollama /api/chat for captions and feature scores
features.py      feature registry and JSON score parser
index.py         incremental indexer (CLI and the server's background job)
search.py        cosine similarity plus FTS5 reciprocal rank fusion
server.py        FastAPI search API, feature browse, on-demand indexing
static/index.html
```

Data lives outside the repo, in `~/Library/Application Support/PhotoSearch/`: `photosearch.db`, `thumbs/`, `index.version`, and `index.lock`.

The primary key is the Photos UUID, which stays stable across edits, renames, and album moves. `date_modified` decides whether the picture itself changed. `model` is the embedding that produced the vector. `caption_model` is the vision model and caption-prompt version (`gemma3:4b@1`). Each feature row has its own model id (`gemma3:4b#aesthetic@1`), so a new prompt re-scores without re-captioning, and a new caption prompt re-captions without re-scoring.

## What gets embedded

For each photo the vision model writes a caption. The indexer then appends metadata the model never sees, so a place name or a face label cannot be invented by the caption:

- date, as `4 August 2023`
- place name already stored by Photos (`photo.place`), not a geocoder this app calls
- album names
- people names from Photos face labels
- the photo's title, notes, and keywords
- Apple's labels

That whole text is the document. It is embedded with the EmbeddingGemma document prefix `title: none | text: `. A query is embedded with `task: search result | query: `. Both prefixes are what EmbeddingGemma was trained with, and Ollama sends text verbatim. The stored vector is the document vector, L2-normalized, 768 floats. `MODEL_ID` ends in `doc1`; bump that suffix if the document prefix changes so existing rows are re-embedded.

The caption prompt, in `captioner.CAPTION_PROMPT`, is:

```
Describe this photo so it can be found later by someone searching a personal photo library.

Write 2 to 4 sentences of plain prose covering:
- the main subjects, and how many people are visible (use a word such as "none", "one", or "three"; do not guess anyone's name)
- what the people or animals are doing
- the setting and the notable objects
- any text that is clearly readable, quoted exactly
- the time of day and the mood, when the picture shows them

Describe only what is visible. Do not add a title, a list, or a preamble.
```

Images sent to the vision model are JPEGs with the long side at 896px, which is gemma3's vision-encoder size. EXIF rotation is applied first. Ollama cannot decode HEIC, so Pillow (with `pillow-heif`) opens the file.

## How a search is ranked

A search is a hybrid of two lists. One list is the caption's meaning: cosine similarity between the query and each caption embedding, from Ollama on `127.0.0.1`. The other list is the words themselves. SQLite FTS5 BM25 searches separate fields, and a match in a name or a place counts more than the same word inside a long caption:

| Field | What it holds | Weight |
|---|---|---|
| persons | Face names from Photos | 10 |
| place | City, region, country | 8 |
| capture | screenshot, receipt, document, whiteboard, meme | 6 |
| albums | Album names | 5 |
| dates | Year, month name, season | 4 |
| scene | food, nature, city, travel, pets, events, other | 4 |
| people | People count, pose, and energy | 3 |
| text | Labels, title, notes, keywords, and the rest of the stored document | 2 |
| description | The Gemma caption, including any text it read in the picture | 1 |

The tokenizer is porter with unicode61, and 2- and 3-character prefixes are indexed, so a short stem can still find a word. The two lists are fused with reciprocal rank (`k = 60`).

Exact text outranks a merely similar picture. A photo that contains every query word, or a quoted phrase, is placed in a tier above photos that only match the meaning. Inside that tier, keyword rank weighs 1.15 and the caption cosine weighs 0.85. Quoted phrases have to match in order: `"keep out"` does not match "keep the dog out". When the keyword list has fewer than five hits and none of them contain every term, the cosine weighs 1.0 and keywords weigh 0.45, so meaning is the fallback.

A few words are understood without a model, by looking at values already in the library. A year, month, or season (`summer`, `fall`, `August`, `2023`) limits the results to that date when any photo falls in it. A token that equals a stored place name or face name does the same for place and person. If that limit would match nothing, it is dropped and the words are searched normally. Words that are not a date or a known name stay in both the keyword search and the meaning search. `"beach 2023"` embeds as `beach` and keeps photos from 2023. `"Mom in Paris"` keeps photos of Mom in Paris when those names are in the library.

The page does not add controls for this. In the photo viewer, matched words are marked in the caption.

If the library was indexed before this keyword table existed, the next time the app opens the database it rebuilds the keyword index from the stored caption, place, albums, names, labels, dates, and feature rows. That does not caption anything and does not call Ollama. To run it yourself:

```bash
python index.py --search-text
```

Image vectors are not mixed in. Direct image embeddings from this model were the weak results this pipeline replaces, and text-to-image cosine sits on a lower scale than caption cosine, so a blend would need a calibration set we do not have. The vision model already looks at the picture when it writes the caption.

The page does not show scores. A text query is ordered by the hybrid score above. `similarity` in the JSON is the caption cosine, and `score` is the value used for ordering: the tier and the fusion, then any feature boost below when those query params are set. A category with an empty query does not call the embedder. It sorts by aesthetic score, then keeper score.

### Filters

Hard filters run before the fusion. A photo that is missing the feature a filter asks about is excluded, and the response's `excluded` count is how many photos that removed. `total` is the number that remain.

| Param | Meaning |
|---|---|
| `min_aesthetic`, `min_technical`, `min_keeper` | Minimum score, 1–10 |
| `scene` | Scene category. Repeat the param to allow more than one |
| `people` | People count: `none`, `solo`, `couple`, `group`. Repeatable |
| `pose` | `candid`, `posed`, `mixed`, `none`. Repeatable |
| `energy` | `calm`, `lively`, `intense`. Repeatable |
| `capture` | Capture category. Repeatable. This is the screenshot toggle, generalized |
| `capture=any` | Do not hide screenshots and documents |
| `wallpaper=true` | Only wallpaper-worthy photos |

With no `capture` param, known screenshots, receipts, documents, whiteboards, and memes are hidden, and a photo that has not been classified yet stays searchable. Choosing categories (`capture=none`, or `capture=none&capture=screenshot`) is a hard filter: a photo with no capture label is excluded and counted.

The same params apply to `GET /api/features/{name}`. Boosts are search-only. The page does not send filters or boosts. A category is `view` (`all`, `best`, `people`, `scenery`, `captures`), and the page keeps `view` and `q` in the address bar. There is no Wallpapers pill. The wallpaper score is still computed and stored.

### Boosts

After fusion, three optional weights rescale the score. Each is `0` to `1` (`boost_aesthetic`, `boost_technical` for "prefer sharp", `boost_keeper`). `0` is omitted and changes nothing.

A numeric score is normalized across that feature's 1–10 scale:

```
norm = (score - 1) / 9
```

The blended score is:

```
final = fused * (1 + boost_aesthetic * norm(aesthetic) + boost_technical * norm(technical) + boost_keeper * norm(keeper))
```

`fused` is the reciprocal-rank score from the caption and keyword lists. A missing feature adds nothing to the sum and does not remove the photo. A strong boost (`1`) at a 10 can double a photo's fusion score; a 1 on the same feature adds nothing extra because its norm is 0. The results are sorted by `final`.

## One vision call

A 35k library cannot afford a separate model call per feature. Captioning plus six judgments would be on the order of 200k image requests. The indexer sends **one** JSON request per photo and asks only for the fields that are missing or stale.

That holds quality because each field is validated on its own. A bad score or an unknown category is dropped and the rest of the object is kept. The next run asks again for the missing names only, and does not rewrite the caption or the fields that are already current. Adding a feature later is a new registry entry: photos that already have a caption get one short request for that field.

Wallpaper is not in the request. It is computed from the aesthetic score, the technical score, and the people count.

The request starts with `features.VISION_PREAMBLE` and then the caption prompt and each due feature prompt, verbatim:

```
Look at this photo and reply with one JSON object and nothing else. No markdown.
```

The caption prompt is `captioner.CAPTION_PROMPT`:

```
Describe this photo so it can be found later by someone searching a personal photo library.

Write 2 to 4 sentences of plain prose covering:
- the main subjects, and how many people are visible (use a word such as "none", "one", or "three"; do not guess anyone's name)
- what the people or animals are doing
- the setting and the notable objects
- any text that is clearly readable, quoted exactly
- the time of day and the mood, when the picture shows them

Describe only what is visible. Do not add a title, a list, or a preamble.
```

`features.AESTHETIC_PROMPT`:

```
How aesthetically pleasing is this photo?

Judge the composition, the lighting, the color, and the subject. Do not judge who the people are, and do not invent a story.

The aesthetic value is an object. score is a number from 1 to 10. 1 is a poor snapshot and 10 is a photograph you would print. reason is one sentence explaining the score.
```

`features.TECHNICAL_PROMPT`:

```
How good is the technical quality of this photo?

Judge blur, exposure, and noise. Ignore whether the moment is interesting and ignore who the people are.

The technical value is an object. score is a number from 1 to 10. 1 is unusably blurry, badly exposed, or very noisy. 10 is sharp, well exposed, and clean. reason is one sentence naming the main technical fault or strength.
```

`features.KEEPER_PROMPT`:

```
Is this a meaningful moment worth revisiting, or a utilitarian shot?

A keeper is a moment a person would want to see again: an event, a face they love, a place that mattered. A utilitarian shot is a receipt, a parking spot, a whiteboard, a screenshot, or something kept only to remember a fact.

The keeper value is an object. score is a number from 1 to 10. 1 is purely utilitarian. 10 is a moment worth revisiting. reason is one sentence.
```

`features.CAPTURE_PROMPT`:

```
What kind of captured information is this, if it is not an ordinary photograph?

The capture value is an object. category is one of: screenshot, receipt, document, whiteboard, meme, none.
Use none for ordinary photographs of people, places, food, and events.
Use screenshot for a photo of a screen or a screen grab. Use receipt for a receipt or ticket. Use document for a page of text or a form. Use whiteboard for a whiteboard or handwritten notes on a board. Use meme for an image whose point is a joke or overlay text.
```

`features.PEOPLE_PROMPT`:

```
Who is in the photo, and what is the mood?

The people value is an object.
count is one of: none, solo, couple, group. couple means two people. group means three or more.
pose is one of: candid, posed, mixed, none. Use none when count is none. posed means they are arranged for the camera. candid means they are not.
energy is one of: calm, lively, intense.
```

`features.SCENE_PROMPT`:

```
What kind of scene is this?

The scene value is an object. category is one of: food, nature, city, travel, pets, events, other.
Pick the single best fit. Use pets when an animal is the subject. Use events for parties, ceremonies, and games. Use other when none of the rest fits.
```

`features.WALLPAPER_RULE` is not sent to the model:

```
Derived, no vision prompt. A photo is wallpaper-worthy when its aesthetic score is at least 8, its technical score is at least 7, and the people count is none.
```

Replies are parsed as JSON. Markdown fences, a sentence before the object, a string score, and the keys `rating` and `explanation` are accepted. Numeric scores outside 1–10 are clamped. Categories are matched case-insensitively against the registry. A field that does not parse is skipped; the caption and the other fields are kept.

Each feature is a row in `photo_features` (`uuid`, `name`, `score`, `reason`, `category`, `flag`, `detail`, `model`). `score_type` on the registry is `number`, `category`, `boolean`, or `record`. `detail` holds the JSON payload. A new feature does not need a new column.

`GET /api/features` lists the registry. `GET /api/features/{name}` browses it. Numeric features sort by `sort` (`desc` for aesthetic and keepers, `asc` for technical). Category features take `?category=`. The capture and wallpaper lists include only the flagged rows. The page does not show those scores.

The vision model is the caption model. Change it with `PHOTOSEARCH_CAPTION_MODEL` or `python index.py --caption-model gemma3:12b`. The server's **Index** button uses the environment of the server process. `gemma3:12b` and `gemma3:27b` are the larger vision tags when 4B captions or scores are too thin. `gemma3:270m` and `gemma3:1b` are text-only and cannot caption or score.

## Requirements

- macOS 13 or later on Apple Silicon
- Python 3.11+
- Ollama 0.6 or later (gemma3) and a build that can serve EmbeddingGemma 2

This project does not vendor model weights.

## Setup

Pull both models and check them:

```bash
ollama pull embeddinggemma-2:440m
ollama pull gemma3:4b
ollama show embeddinggemma-2:440m    # capabilities should list vision
ollama show gemma3:4b                # text and image input
```

`embeddinggemma-2:440m` is the text + vision build. The full `740m` build adds an audio encoder this app does not use. The app embeds text only. Stick to the default or bf16 builds of EmbeddingGemma. The model card warns that float16 silently produces NaN or degraded vectors.

`gemma3:4b` is the smallest Gemma 3 tag that accepts images (about 3.4 GB, text and image input on the Ollama library). It needs Ollama 0.6 or later.

Then the Python side, from a clone of this repo:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

That installs `osxphotos`, `requests`, `pillow`, `pillow-heif`, `fastapi`, `uvicorn[standard]`, and `numpy`.

**Full Disk Access.** `osxphotos` reads the library's internal database, and macOS blocks that by default. Open System Settings → Privacy & Security → Full Disk Access and add your terminal app (Terminal, iTerm, or whatever you use). That covers both `python index.py` and a server you start from the same terminal. A server started by launchd does not inherit it; that case is under [Keep it updated](#keep-it-updated).

**Thumbnails when the full photo is not downloaded.** If Photos is set to "Optimize Mac Storage", the original — and the edited file, when there is one — may not be on disk. The indexer then uses a local preview. It picks the largest file in `path_derivatives` that exists. When that list is empty, it checks any other thumbnail or preview path osxphotos exposes (for example `path_thumbnail` or `path_preview`). Those rows are stored with `is_derivative = 1`, captioned from that preview, and given a JPEG thumbnail immediately, so they are searchable before the full photo is downloaded. A later run upgrades them to the full file once it is on disk and captions again. Photos with no local file at all are skipped and counted in the run summary.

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

Open http://127.0.0.1:8000. Once the server is up, **Index** in the corner runs the indexer for you. The terminal commands above do the same work.

Captioning is much slower than the old image embedding. Each photo is one vision request that returns the caption and the due feature scores, and the log prints each of those with its time, a running average, and an estimate for the captions still to go. Time an album and extrapolate. Later runs only touch new photos, edits, derivative upgrades, a model change, or features that were never scored.

An existing database from the image-embedding indexer is migrated in place. `connect()` adds the caption columns with `ALTER TABLE` and creates `photo_features` and the FTS table. Rows that have no caption are captioned on the next run, and the old image vector is replaced by the caption vector. Until that photo is captioned it still sits in the old vector space and will rank poorly. Let the run finish before you judge the results. Photos that already have a caption but no aesthetic score are scored on the next run without a new caption.

The log looks like this:

```
12 photos in scope, 12 to caption, 0 to re-embed, 12 to score, 0 removed, 0 with no local file
Caption model: gemma3:4b
  aesthetic ABCD… 1.8s score 7.5
  caption 1/12 ABCD… 3.2s (avg 3.2s, about 35s left)
```

The page is a search box, category pills, and a masonry grid. **Photos** and **Map** are the two tabs. Each photo keeps its own aspect ratio. Click a photo for the caption, the date, and the place. There are no score badges on the grid.

## Keep it updated

Indexing is on demand. Nothing runs on a timer.

With the server up, **Index** opens a small panel. Choose Favorites, one or more albums, or a folder of images on disk. Optional limits are a date range, a maximum number of photos (the panel defaults to 200), whether screenshots are included, and whether photos that already have a caption are skipped (on by default). When a maximum cuts the set, order them newest first, oldest first, or at random. The panel shows how many photos match and a time estimate for `gemma3:4b`, from the average of the last 20 captions, or 6 seconds each until one has been timed. The last settings are remembered.

Starting the run returns immediately. A progress bar shows done and total, elapsed time, and an estimate of what's left. **Cancel** stops after the current photo. Closing the page does not stop the run; open it again and the bar is still there. Nothing starts on a timer.

The same choices are flags: `--album` (repeat it for more than one), `--folder`, `--favorites`, `--since`, `--until`, `--limit`, `--order`, and `--skip-existing`. Add `--include-screenshots` to keep screenshots. Without these flags, `python index.py` still walks the whole library.

`POST /api/index` returns as soon as the run has been accepted. The body may be empty, which indexes the whole library. A JSON body can be the panel settings (`{"source": "favorites", "limit": 200, "skip_existing": true}`) or the older `{"album": "Favorites"}`. An album query parameter (`?album=Favorites`) still works. The response is `202 Accepted` when a run starts, and `409 Conflict` with `{"detail": "An index job is already running"}` when one is already in progress. `POST /api/index/cancel` asks the run to stop.

`GET /api/index/status` describes the latest job. The same object is on `GET /api/stats` as `index`:

| Field | Meaning |
|---|---|
| `state` | `idle`, `running`, `succeeded`, `cancelled`, or `failed` |
| `started_at`, `finished_at` | UTC timestamps, or null |
| `album` | The album, folder, or Favorites label for this run, or null for the whole library |
| `summary` | Counts from the run, once it finishes |
| `error` | The last error, when the run failed |
| `progress` | While running, `{done, total, uuid, seconds}` for the latest photo. Otherwise null |
| `elapsed`, `eta` | Seconds since the run started, and an estimate for the photos still to go, while it is running |

The CLI is the same indexer:

```bash
python index.py --favorites --limit 200 --skip-existing
python index.py --album "Vacation" --album "Family" --since 2023-01-01
python index.py --folder ~/Pictures/Scans --limit 50 --order newest
python index.py
PHOTOSEARCH_CAPTION_MODEL=gemma3:12b python index.py
python index.py --caption-model gemma3:27b
```

A file lock (`index.lock`) covers every run, whether it started from the button, the API, or the CLI. A second run does not start. The CLI prints `Another index run is in progress; exiting.` The API returns 409 when it can see the lock or an in-process job. If the lock is taken in the gap after the 202, the job is recorded as failed with that same message.

Ollama has to be running, and both models have to be pulled. If Ollama is down, the job fails with `Can't reach Ollama` and does not write photo rows. If the vision model is missing, it fails with `Caption model … is not installed` and the `ollama pull` command, again before any photo write. Set Ollama to open at login. A crash in the middle of a run is different: each photo is committed, so the next run continues with whatever already landed. Search keeps working during a run, and photos from a published batch show up on the next query without waiting for the whole library.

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
| New photo imported or synced | Captions it, scores it, embeds the document, makes a thumbnail |
| Photo edited (crop, filter) | `date_modified` changed, so it re-captions and re-scores from the edited file |
| iCloud original finishes downloading | Upgrades a thumbnail or preview (`is_derivative = 1`) to the full photo, then re-captions and re-scores |
| Photo added to an album, or a place or face name appears | Keeps the caption and re-embeds the document with the new metadata |
| Photo deleted | Removes the row, the feature rows, the FTS row, and the thumbnail (full-library runs only; `--album` does not delete) |
| You change `MODEL`, `DIM`, or the document prefix marker in `embedder.py` | Re-embeds stored captions. It does not call the vision model again |
| You change `CAPTION_PROMPT` and bump `PROMPT_VERSION` | Re-captions, then re-embeds. Existing feature scores stay until the picture changes |
| You change a feature prompt and bump its `prompt_version`, or add a feature | One vision call per photo that asks only for that field. Captions and the other features stay |
| A photo was indexed before captions existed | `description` is null, so the next run captions and scores it |

A photo is captioned again when any of these is true:

- Its UUID is not in the database yet.
- Its `date_modified` changed.
- It was captioned from a thumbnail or preview (`is_derivative = 1`) and the full photo is now on disk.
- It has no caption, or `caption_model` is not the current vision model and prompt version.

It is only re-embedded, caption kept, when the embedding `MODEL_ID` changed or the document text changed (metadata). It is only re-scored when a registered feature is missing or was stored under a different vision model or prompt version.

Changing the embedding model or the caption model gives a mixed index while the run is in progress. For a personal app that is fine; let one run finish before you judge the ranking.

The version file is how the server knows to reload. The database file's mtime is the wrong signal, because in WAL mode writes land in the `-wal` file first.

## Security

Bind the server to `127.0.0.1` only, as in the command above. It hands your photos to anyone who can reach the port, and there is no auth. Do not put it on `0.0.0.0` or behind a tunnel you do not control.

`/api/image/{uuid}` only opens paths that are already stored in the database, or the cached thumbnail for that same UUID. The UUID in the URL is a lookup key, not a filesystem path. When the recorded file is gone, the cached thumbnail is served only if that UUID is in the index. Captions and feature reasons are shown as text, not as HTML.

## Tests

The automated suite runs on Linux. It does not open a Photos library or talk to Ollama. `osxphotos` is replaced with fake `PhotoInfo` objects pointed at generated JPEGs (and a HEIC, when Pillow can write one). Ollama's `/api/embed` and `/api/chat` are replaced with a deterministic fake. Feature replies are JSON scores derived from the image bytes. The data directory is redirected to a temp folder.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
pytest
```

GitHub Actions runs that on Ubuntu with Python 3.11 (`.github/workflows/tests.yml`).

What the suite covers:

- A new photo is captioned, scored, embedded from the document prefix, and gets a thumbnail. The document includes the date, labels, and album. A second run with nothing changed does not call Ollama.
- An edited photo is re-captioned. A derivative is upgraded to the original and captioned again. A thumbnail-only photo is indexed, then upgraded.
- A deleted photo loses its row, its FTS row, its feature row, and its thumbnail. An `--album` run does not delete it.
- An old image-embedding schema gains the caption columns without dropping the row, and the next run captions that photo.
- A photo that already has a caption but no feature score is scored without a new caption. A feature prompt version change re-scores the same way. A caption-model change re-captions.
- A feature reply that is not JSON keeps the caption and leaves the score missing.
- An embedding-model change re-embeds the stored caption and does not call the vision model.
- The lock makes an overlapping CLI run exit with "Another index run is in progress".
- `POST /api/index` starts a background run and reports progress. `GET /api/index/status` reports running, succeeded (with a summary), and failed (including "Can't reach Ollama" and a missing caption model). A second request while that job or the file lock is held returns 409.
- `/api/image` serves the cached thumbnail when the recorded source file is missing, converts HEIC, shrinks a large JPEG, and 404s when the UUID is unknown or neither file exists.
- A crash after two photos keeps those rows, and the next run captions only the rest.
- Ollama being unreachable raises "Can't reach Ollama" and writes no photo rows, thumbnails, or version bump. Deleting the last photo does not contact Ollama.
- Queries use the search prefix. Documents use the document prefix. Vectors are re-normalized, including a zero vector.
- Search order follows caption cosine, and a keyword hit in the caption is fused above a higher cosine that does not share the word. `min_aesthetic` drops photos below the bar. `/api/features/aesthetic` sorts by score.
- The server reloads when `index.version` changes, and not merely because a row was committed.
- An empty index returns 0 results and does not contact the embedder. If Ollama is down and the index is not empty, `/api/search` returns 503. The page shows that text.
- `/` and `/thumbs/...` are served. The page has the search box, the category pills, and no boost controls. `view` browses a category without a query and hides screenshots outside Screenshots & docs.

### Manual testing checklist

These need a real Mac, a Photos library, and Ollama. The Linux suite cannot see them.

- Index one album, search for something you know is in it, and confirm it shows up near the top. Open it and read the caption.
- Open **Best shots** with an empty search and confirm the photographs you would actually print are the ones that remain.
- Open **Screenshots & docs** and confirm those stay out of **All**.
- Edit a photo in Photos (a heavy crop works well), run the indexer, and confirm the log says 1 to caption and the thumbnail updates.
- Delete a test photo, run the indexer, and confirm the row count drops by 1.
- Click Index, wait for the finished message, and search for a photo you know was added. The status line should count photos while it runs.
- Run `index.py` twice at once, or start it while a server job is running. The second one should refuse to overlap.
- Kill the indexer halfway through a big run, start it again, and confirm it picks up where it left off. Search during the run should keep working.
- Open a HEIC photo in the viewer to confirm the server converts it.
- If the server is started by launchd, trigger Index and confirm the library opens. A Full Disk Access failure shows up as the job's error, not as an empty search.
- Quit Ollama and run the indexer. It should exit with the "Can't reach Ollama" message and write nothing.
- Search for a place name or a person's name from Photos, and for a word you can read in a picture.

## Known limits and what to build next

1. **A larger vision model** when 4B captions or scores are too vague. `PHOTOSEARCH_CAPTION_MODEL=gemma3:12b` or `gemma3:27b`. The stored model ids re-caption and re-score on the next run.
2. **Filters.** Dates and place names are already stored. Add `from`/`to` on the query and filter the candidate rows before the dot product.
3. **Dedicated OCR** for screenshots and documents. The caption transcribes text that is clearly readable and misses small print.
4. **More features.** A new `Feature` in `features.py` is enough. The next index run backfills it. `GET /api/features` lists it. The page's pills use the features already stored.
5. **Video.** Sample 3 to 5 frames per video, caption each, and score the video by its best frame.
6. **Native app.** Port to Swift with PhotoKit. `PHPersistentChangeToken` replaces the full metadata scan with a "what changed since last time" query.
