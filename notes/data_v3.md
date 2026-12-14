# Data v3 (YouTube mid-roll dataset, enlarged)

**Status: collection IN PROGRESS** (snapshot 2026-12-12 22:18 PST). Started 21:29 PST (2026-12-13 05:29 UTC).
Re-run `src/summarize_v3.py` for current numbers; it writes `data/v3/summary.csv`, `channels.csv` and `skip_reasons.csv`.

## Files (all new; nothing outside data/v3 was modified)
- `data/v3/videos_v3.jsonl`: superset of `data/videos_big.jsonl`. Seeded records carry `source: "videos_big"`; new ones carry `source: "v3"`.
  New records have the old fields plus `comments, channel_id, channel_handle, subscribers, language, captions{manual,auto}, collected_at, transcript`.
  Subscriber counts for seeded channels: see `data/v3/channels.csv` (`subscribers_latest`).
- `data/v3/transcripts/<id>.json`: `[[start_s, dur_s, text], ...]`, same as `data/transcripts/` (the 54 legacy files were copied in). Index: `transcripts_index.jsonl`.
- `data/v3/channels.jsonl`: cached channel listings (eligible ids, most recent first). `skips.jsonl`: per-video skip reasons. `fetch.log`: progress.

## Method
- 21 genres, 255 handles (the 13 genres from fetch_big plus Education & how-to, Music analysis, Sports, Comedy & sketch, News & commentary, Travel, Beauty & fashion, Kids-safe science, and top-ups for Cars, Fitness, Music). 222 handles listed OK; the rest were 404 or "no videos tab" (bad or renamed handles; see `skip_reasons.csv`).
- Per channel: the 90 most recent videos between 8 and 60 min are tried in recency order until 60 have a heatmap. Jobs are interleaved round-robin across channels, so genres fill evenly.
- 4 workers, random sleeps, and a global exponential backoff on HTTP 429 / "confirm you're not a bot". It stops after 6 consecutive strikes.

## Blocking encountered
- Video and metadata pages: no bot blocks so far. (One early false positive, "Sign in to confirm your age", is now classified as age-restricted.)
- Caption downloads (timedtext): HTTP 429 after about 50 quick downloads, then tarpitting (slow drip, about 15 min) before 429s. The earlier transcript run (data/transcripts.log) hit the same thing. The metadata run therefore uses `--no-transcripts`. Transcripts come from the separate, slowly paced back-fill: 6 s or more between downloads, adaptive spacing, 40 s hard deadline per download, and it stops after 12 caption 429s.

## Reproduce / resume (all resumable; re-running skips finished work)
```
# run from the repository root
uv pip install --python .venv/bin/python yt-dlp youtube-transcript-api requests
.venv/bin/python src/fetch_v3.py --per-channel 60 --workers 4 --no-transcripts >> data/v3/fetch.log 2>&1   # metadata
.venv/bin/python src/fetch_transcripts_v3.py --target 4000 --workers 2 --interval 8 >> data/v3/fetch.log 2>&1  # transcripts (after metadata)
.venv/bin/python src/summarize_v3.py > data/v3/summary_digest.md
```
`--relist` refreshes the cached channel listings. Analyses should read only complete lines of `videos_v3.jsonl` (the writer appends while it runs).
