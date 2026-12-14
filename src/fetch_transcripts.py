"""Download timestamped English transcripts (YouTube captions) for a genre-balanced sample of videos.

Goes slowly on purpose (one at a time, a few seconds apart, long pause on HTTP 429) so YouTube doesn't block us.
Resumable. Output: data/transcripts/<id>.json  ->  [[start_seconds, duration_seconds, text], ...]  (caption lines)

Usage: python src/fetch_transcripts.py [per_genre]
"""
import json, sys, time, random, pathlib, collections, tempfile
from youtube_transcript_api import YouTubeTranscriptApi
API = YouTubeTranscriptApi()

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "videos_big.jsonl"
OUT = ROOT / "data" / "transcripts"


def words_from_json3(path):
    out = []
    for e in json.load(open(path)).get("events", []):
        t0 = e.get("tStartMs", 0)
        for s in e.get("segs") or []:
            w = s.get("utf8", "").strip()
            if w and w != "\n":
                out.append([round((t0 + s.get("tOffsetMs", 0)) / 1000, 2), w])
    return out


def fetch(vid, tmp=None):
    try:
        t = API.fetch(vid, languages=["en", "en-US", "en-GB"])
    except Exception as e:
        if "429" in str(e) or "IpBlocked" in type(e).__name__ or "RequestBlocked" in type(e).__name__:
            raise RuntimeError("429")
        return None
    return [[round(x.start, 2), round(x.duration, 2), x.text] for x in t.snippets]


def main(per_genre=50):
    OUT.mkdir(parents=True, exist_ok=True)
    vids = [json.loads(l) for l in SRC.open()]
    random.seed(0); random.shuffle(vids)
    by = collections.defaultdict(list)
    for v in vids:
        by[v.get("genre", "Other")].append(v)
    # the 168 original videos first, then a balanced sample per genre
    small = {json.loads(l)["id"] for l in (ROOT / "data" / "videos.jsonl").open()}
    order = [v for v in vids if v["id"] in small]
    for g, vs in by.items():
        order += [v for v in vs if v["id"] not in small][:per_genre]
    todo = [v for v in order if not (OUT / f"{v['id']}.json").exists()]
    print(f"{len(order)} videos in sample, {len(todo)} to fetch", flush=True)
    ok = miss = 0
    for n, v in enumerate(todo, 1):
        for attempt in range(4):
            try:
                with tempfile.TemporaryDirectory() as tmp:
                    w = fetch(v["id"], tmp)
                break
            except Exception as e:
                if "429" in str(e):
                    wait = 600 * (attempt + 1); print(f"  rate limited, waiting {wait}s", flush=True); time.sleep(wait)
                else:
                    w = None; break
        else:
            w = None
        if w:
            json.dump(w, open(OUT / f"{v['id']}.json", "w")); ok += 1
        else:
            miss += 1
        if n % 25 == 0 or n == len(todo):
            print(f"[{n}/{len(todo)}] saved {ok}, no transcript {miss}", flush=True)
        time.sleep(random.uniform(8, 14))
    print("DONE", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 50)
