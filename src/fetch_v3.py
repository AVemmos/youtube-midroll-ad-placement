"""v3 collection: superset of data/videos_big.jsonl with more videos per channel and ~100 more channels.

Record format = fetch_big.py's (id, channel, genre, title, duration, views, likes, comments, category, upload_date,
heatmap, chapters, sponsor) plus new fields on newly fetched records:
  channel_id, channel_handle, subscribers (channel_follower_count), language, collected_at (UTC date),
  captions ({"manual": bool, "auto": bool} English availability), transcript ("manual" | "auto" | null)
Seeded records (from videos_big.jsonl) carry "source": "videos_big"; new ones "source": "v3".

For every newly fetched video the English transcript is downloaded in the same pass (one extra GET of the
json3 caption track whose URL yt-dlp already returned) into data/v3/transcripts/<id>.json, same format as
data/transcripts/: [[start_seconds, duration_seconds, text], ...].

Resumable: videos already saved, or skipped for a permanent reason (data/v3/skips.jsonl), are not refetched.
Channel listings are cached in data/v3/channels.jsonl (use --relist to refresh).
Politeness: <=4 workers, random sleeps, global exponential backoff on HTTP 429 / "confirm you're not a bot";
gives up (saving everything) after repeated blocks.

Usage: python src/fetch_v3.py [--per-channel 60] [--workers 4] [--relist] [--no-transcripts] [--max-minutes N]
"""
import json, sys, time, random, threading, pathlib, argparse, datetime, collections
from concurrent.futures import ThreadPoolExecutor
import requests, yt_dlp

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from fetch import sponsor_segments, MIN_LEN, MAX_LEN          # noqa: E402  (same rules as before)
from fetch_big import GENRES as OLD_GENRES                     # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
V3 = ROOT / "data" / "v3"
OUT = V3 / "videos_v3.jsonl"
SKIPS = V3 / "skips.jsonl"
CHANNELS = V3 / "channels.jsonl"
TR_DIR = V3 / "transcripts"
TR_INDEX = V3 / "transcripts_index.jsonl"
SEED = ROOT / "data" / "videos_big.jsonl"

NEW_GENRES = {
    "Education & how-to": ["crashcourse", "TEDEd", "hankschannel", "LEMMiNO", "Thoughty2", "BigThink", "ThioJoe",
                           "Computerphile", "DIYPerks", "HomeRepairTutor", "ThisOldHouse", "NeetCode", "TheCherno"],
    "Music analysis": ["8bitMusicTheory", "Polyphonic", "SamuraiGuitarist", "Tantacrul", "CharlesCornell", "NahreSol",
                       "PaulDavids", "ToddintheShadows", "theneedledrop", "AmpedUpOnMusic", "SongExploder"],
    "Sports": ["JomboyMedia", "SecretBase", "JxmyHighroller", "TifoFootball_", "ThinkingBasketball", "GoodGood",
               "RickShielsPGA", "BobDoesSports", "ChainBear", "NoahPetersen", "TheOverlap", "Hoopshype"],
    "Comedy & sketch": ["Dropout", "smosh", "JaidenAnimations", "theodd1sout", "tryguys", "DannyGonzalez",
                        "DrewGooden", "gusjohnson", "CallMeKevin", "codyko", "SuperMega", "Hasanabi"],
    "News & commentary": ["PhilipDeFranco", "TLDRnews", "CNBC", "wsj", "LastWeekTonight", "SomeMoreNews",
                          "CaspianReport", "VisualPolitikEN", "FinancialTimes", "60minutes", "VICE", "Bloomberg"],
    "Travel": ["karaandnate", "BestEverFoodReviewShow", "MarkWiens", "BaldandBankrupt", "IndigoTraveller",
               "Lostleblanc", "WoltersWorld", "NoelPhilips", "RuhiCenet", "JoeHattab", "SamChuiTravel", "PeterSantenello"],
    "Beauty & fashion": ["jamescharles", "NikkieTutorials", "safiyany", "JennIm", "bestdressed", "minale",
                         "gentlemansgazette", "AlexCosta", "BradMondoNYC", "LabMuffinBeautyScience", "Hyram", "MichellePhan"],
    "Kids-safe science": ["TheActionLab", "physicsgirl", "NightHawkInLight", "CodysLab", "TheBackyardScientist",
                          "TheKingofRandom", "styropyro", "AppliedScience", "ExplosionsFire", "TechIngredients",
                          "Brainiac75", "HydraulicPressChannel"],
}
# top-ups for genres that were thin in videos_big
EXTRA = {
    "Cars": ["Hagerty", "ChrisFix", "MightyCarMods", "matarmstrong", "TopGear", "JayLenosGarage"],
    "Fitness & health": ["natachaoceane", "SquatUniversity", "MikeThurston", "GregDoucette", "SeanNalewanyj", "DoctorMike"],
    "Music": ["Fil Henley".replace(" ", ""), "ProfessorofRock", "MusicIsWin"],
}


def all_genres():
    g = {k: list(v) for k, v in OLD_GENRES.items()}
    for src in (NEW_GENRES, EXTRA):
        for k, v in src.items():
            g.setdefault(k, [])
            g[k] += [h for h in v if h.lower() not in {x.lower() for x in g[k]}]
    return g


BLOCK_MARKERS = ("http error 429", "too many requests", "not a bot", "confirm you’re", "confirm you're", "rate-limit", "ratelimit")
PERMANENT = (("members", "members-only"), ("private", "private"), ("unavailable", "unavailable"),
             ("age", "age-restricted"), ("premiere", "premiere"), ("live event", "live"), ("removed", "removed"),
             ("copyright", "copyright"), ("terminated", "terminated"))


def _utcnow():
    return datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)


class CapGate:
    """Separate pacing for caption (timedtext) downloads, which YouTube rate-limits much harder than page loads.
    Minimum spacing between downloads (adaptive), exponential cooldown after a 429. Non-blocking by default:
    when not allowed, the caller simply defers the transcript to the back-fill script."""
    def __init__(self, interval=6.0, base_cool=180, max_cool=3600):
        self.interval, self.base_cool, self.max_cool = interval, base_cool, max_cool
        self.next_ok = 0.0; self.strikes = 0; self.ok_streak = 0; self.n429 = 0
        self.lk = threading.Lock()

    def acquire(self, block=False, stop=lambda: False):
        while True:
            with self.lk:
                now = time.time()
                if now >= self.next_ok:
                    self.next_ok = now + self.interval * random.uniform(0.8, 1.4)
                    return True
                d = self.next_ok - now
            if not block or stop():
                return False
            time.sleep(min(d, 5))

    def ok(self):
        with self.lk:
            self.ok_streak += 1
            if self.ok_streak >= 30 and self.strikes:
                self.strikes -= 1; self.ok_streak = 0

    def hit429(self):
        with self.lk:
            self.n429 += 1; self.strikes += 1; self.ok_streak = 0
            self.interval = min(self.interval * 1.5, 40)
            cool = min(self.base_cool * 2 ** (self.strikes - 1), self.max_cool) * random.uniform(1, 1.2)
            self.next_ok = time.time() + cool
            log(f"!! caption 429 #{self.n429}: captions cooling down {cool:.0f}s, spacing now {self.interval:.1f}s")


class Blocked(Exception):
    pass


class _Quiet:
    def debug(self, m): pass
    def info(self, m): pass
    def warning(self, m): pass
    def error(self, m): pass


_local = threading.local()
_lock = threading.Lock()


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def ydl(flat=False):
    key = "flat" if flat else "full"
    if not hasattr(_local, key):
        opts = {"quiet": True, "no_warnings": True, "skip_download": True, "logger": _Quiet(), "socket_timeout": 30}
        if flat:
            opts.update(extract_flat=True, playlistend=200)
        setattr(_local, key, yt_dlp.YoutubeDL(opts))
    return getattr(_local, key)


class Gate:
    """Global politeness gate: every worker waits here; a block anywhere pauses everyone with exponential backoff."""
    def __init__(self, base=60, max_strikes=6):
        self.pause_until = 0.0; self.strikes = 0; self.ok_streak = 0
        self.base, self.max_strikes = base, max_strikes
        self.stopped = False; self.blocks = []
        self.lk = threading.Lock()

    def wait(self):
        while True:
            with self.lk:
                d = self.pause_until - time.time()
            if self.stopped or d <= 0:
                return not self.stopped
            time.sleep(min(d, 10))

    def success(self):
        with self.lk:
            self.ok_streak += 1
            if self.ok_streak >= 40 and self.strikes:
                self.strikes -= 1; self.ok_streak = 0

    def block(self, what, msg):
        with self.lk:
            if time.time() < self.pause_until:  # another worker already triggered this pause
                return
            self.strikes += 1; self.ok_streak = 0
            self.blocks.append((_utcnow().isoformat(timespec="seconds"), what, msg[:120]))
            if self.strikes > self.max_strikes:
                self.stopped = True
                log(f"!! BLOCKED persistently ({what}): {msg[:120]} -- stopping, everything saved so far is kept")
                return
            wait = self.base * 2 ** (self.strikes - 1) * random.uniform(1.0, 1.3)
            self.pause_until = time.time() + wait
            log(f"!! block #{self.strikes} ({what}): {msg[:100]} -- pausing all workers {wait:.0f}s")


def classify(err):
    s = err.lower()
    if "confirm your age" in s or "age-restricted" in s or "inappropriate for some users" in s:
        return "age-restricted"
    if any(m in s for m in BLOCK_MARKERS):
        return "BLOCK"
    for key, reason in PERMANENT:
        if key in s:
            return reason
    return "error:" + err[:60]


# ---------------- transcripts ----------------
def pick_caption(info):
    """Return (kind, lang, url) of the best English json3 track: manual English first, else English ASR."""
    subs = info.get("subtitles") or {}
    for lang in ("en", "en-US", "en-GB", "en-CA", "en-AU"):
        for f in subs.get(lang) or []:
            if f.get("ext") == "json3":
                return "manual", lang, f["url"]
    for lang in [k for k in subs if k.startswith("en")]:
        for f in subs[lang]:
            if f.get("ext") == "json3":
                return "manual", lang, f["url"]
    auto = info.get("automatic_captions") or {}
    spoken = (info.get("language") or "")
    # auto 'en' on a non-English video is a machine translation -> only accept ASR of English speech
    if "en-orig" in auto or spoken.startswith("en"):
        for lang in ("en-orig", "en"):
            for f in auto.get(lang) or []:
                if f.get("ext") == "json3":
                    return "auto", lang, f["url"]
    return None, None, None


def json3_to_lines(j):
    out = []
    for e in j.get("events", []):
        segs = e.get("segs")
        if not segs:
            continue
        text = "".join(s.get("utf8", "") for s in segs).strip()
        if not text:
            continue
        out.append([round(e.get("tStartMs", 0) / 1000, 2), round(e.get("dDurationMs", 0) / 1000, 2), text])
    return out


def caption_flags(info):
    subs = info.get("subtitles") or {}; auto = info.get("automatic_captions") or {}
    return {"manual": any(k.startswith("en") for k in subs),
            "auto": "en-orig" in auto or ((info.get("language") or "").startswith("en") and "en" in auto)}


def save_transcript(vid, info, cap, sess=None, block=False, stop=lambda: False):
    """Download + save transcript. Returns 'manual'/'auto', None (no English captions), 'deferred' (rate-paced
    out or 429; left for the back-fill) or 'failed'."""
    kind, lang, url = pick_caption(info)
    if not kind:
        write_index({"id": vid, "kind": None, "lang": None, "n_lines": 0})
        return None
    if not cap.acquire(block=block, stop=stop):
        return "deferred"
    # hard wall-clock deadline: YouTube sometimes tarpits caption downloads (slow drip) before answering 429
    t_start = time.time(); body = b""
    try:
        with (sess or requests).get(url, timeout=(10, 15), stream=True) as r:
            if r.status_code == 429:
                cap.hit429(); return "deferred"
            if r.status_code != 200:
                return "failed"
            for chunk in r.iter_content(65536):
                body += chunk
                if time.time() - t_start > 40:
                    cap.hit429(); return "deferred"   # treat a tarpit like a rate limit
    except Exception:
        return "failed"
    try:
        lines = json3_to_lines(json.loads(body))
    except Exception:
        return "failed"
    if not lines:
        write_index({"id": vid, "kind": None, "lang": lang, "n_lines": 0, "note": "empty track"})
        return None
    tmp = TR_DIR / f".{vid}.tmp"
    tmp.write_text(json.dumps(lines)); tmp.rename(TR_DIR / f"{vid}.json")
    write_index({"id": vid, "kind": kind, "lang": lang, "n_lines": len(lines)})
    cap.ok()
    return kind


def write_index(rec):
    rec["fetched_at"] = _utcnow().isoformat(timespec="seconds")
    with _lock, TR_INDEX.open("a") as f:
        f.write(json.dumps(rec) + "\n")


# ---------------- videos ----------------
def build_record(i, genre, channel, handle):
    return {
        "id": i["id"], "channel": channel, "genre": genre, "title": i.get("title"), "duration": i.get("duration"),
        "views": i.get("view_count"), "likes": i.get("like_count"), "comments": i.get("comment_count"),
        "category": (i.get("categories") or [None])[0], "upload_date": i.get("upload_date"),
        "heatmap": [[h["start_time"], h["end_time"], h["value"]] for h in i["heatmap"]],
        "chapters": [[c["start_time"], c["end_time"], c.get("title")] for c in (i.get("chapters") or [])],
        "sponsor": sponsor_segments(i["id"]),
        "channel_id": i.get("channel_id"), "channel_handle": handle, "subscribers": i.get("channel_follower_count"),
        "language": i.get("language"), "captions": caption_flags(i),
        "collected_at": _utcnow().strftime("%Y-%m-%d"), "source": "v3",
    }


def extract(vid, gate):
    """yt-dlp full extraction with block handling. Returns (info, None) or (None, reason)."""
    for attempt in range(4):
        if not gate.wait():
            return None, "stopped"
        time.sleep(random.uniform(0.4, 1.5))
        try:
            i = ydl().extract_info(f"https://www.youtube.com/watch?v={vid}", download=False)
            gate.success()
            return i, None
        except Exception as e:
            reason = classify(str(e))
            if reason == "BLOCK":
                gate.block("video", str(e)); continue
            return None, reason
    return None, "blocked-retries"


def list_channel(genre, handle, gate):
    for attempt in range(3):
        if not gate.wait():
            return None
        time.sleep(random.uniform(0.5, 1.5))
        try:
            info = ydl(flat=True).extract_info(f"https://www.youtube.com/@{handle}/videos", download=False)
            gate.success()
            ents = info.get("entries") or []
            return {"handle": handle, "genre": genre, "name": info.get("channel") or info.get("uploader") or handle,
                    "channel_id": info.get("channel_id"), "n_listed": len(ents),
                    "eligible": [e["id"] for e in ents if MIN_LEN <= (e.get("duration") or 0) <= MAX_LEN],
                    "listed_at": _utcnow().strftime("%Y-%m-%d"), "error": None}
        except Exception as e:
            if classify(str(e)) == "BLOCK":
                gate.block("channel", str(e)); continue
            return {"handle": handle, "genre": genre, "name": None, "eligible": [], "error": str(e)[:120],
                    "listed_at": _utcnow().strftime("%Y-%m-%d")}
    return None


def load_jsonl(p):
    if not p.exists():
        return []
    out = []
    for l in p.open():
        try:
            out.append(json.loads(l))
        except json.JSONDecodeError:
            pass  # a torn last line after a crash
    return out


def seed():
    V3.mkdir(parents=True, exist_ok=True); TR_DIR.mkdir(exist_ok=True)
    if not OUT.exists():
        with OUT.open("w") as f:
            for r in load_jsonl(SEED):
                r["source"] = "videos_big"; f.write(json.dumps(r) + "\n")
        log(f"seeded {OUT.name} from {SEED.name}")
    # copy the earlier transcripts (same format) so v3 is self-contained
    legacy = ROOT / "data" / "transcripts"
    have_idx = {r["id"] for r in load_jsonl(TR_INDEX)}
    for p in legacy.glob("*.json"):
        dst = TR_DIR / p.name
        if not dst.exists():
            dst.write_bytes(p.read_bytes())
        if p.stem not in have_idx:
            n = len(json.loads(p.read_text()))
            write_index({"id": p.stem, "kind": "legacy", "lang": "en", "n_lines": n, "note": "copied from data/transcripts"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-channel", type=int, default=60)
    ap.add_argument("--max-try", type=int, default=90, help="max eligible (most recent) videos tried per channel")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--relist", action="store_true")
    ap.add_argument("--no-transcripts", action="store_true")
    ap.add_argument("--max-minutes", type=float, default=0)
    a = ap.parse_args()
    a.workers = min(a.workers, 4)
    seed()
    t0 = time.time()
    gate = Gate(); cap = CapGate()

    recs = load_jsonl(OUT)
    done = {r["id"] for r in recs}
    skipped = {r["id"]: r["reason"] for r in load_jsonl(SKIPS) if not r["reason"].startswith(("error", "stopped", "blocked"))}
    log(f"start: {len(done)} videos saved, {len(skipped)} permanently skipped")

    # ---- channel listings (cached) ----
    genres = all_genres()
    cached = {} if a.relist else {c["handle"].lower(): c for c in load_jsonl(CHANNELS) if not c.get("error")}
    todo_ch = [(g, h) for g, hs in genres.items() for h in hs if h.lower() not in cached]
    log(f"{sum(map(len, genres.values()))} channel handles in {len(genres)} genres; listing {len(todo_ch)} (rest cached)")
    with ThreadPoolExecutor(a.workers) as ex, CHANNELS.open("a") as cf:
        for c in ex.map(lambda gh: list_channel(*gh, gate), todo_ch):
            if c is None:
                continue
            cf.write(json.dumps(c) + "\n"); cf.flush()
            if c["error"]:
                log(f"  channel @{c['handle']}: FAILED ({c['error'][:70]})")
            else:
                cached[c["handle"].lower()] = c
                log(f"  channel {c['name'][:30]:30s} [{c['genre']}] {len(c['eligible'])} eligible of {c['n_listed']} listed")
    if gate.stopped:
        log("stopped during listing"); return

    # ---- build jobs: round-robin by recency rank so every channel/genre progresses evenly ----
    by_name = collections.Counter(r["channel"] for r in recs)
    by_handle = collections.Counter((r.get("channel_handle") or "").lower() for r in recs)
    have, queues = {}, {}
    for h, c in cached.items():
        have[h] = max(by_handle[h], by_name[c["name"]] + (by_name[c["handle"]] if c["handle"] != c["name"] else 0))
        q = [v for v in c["eligible"][: a.max_try] if v not in done and v not in skipped]
        if have[h] < a.per_channel and q:
            queues[h] = q
    jobs = []
    for rank in range(a.max_try):
        layer = [(queues[h][rank], h) for h in queues if rank < len(queues[h])]
        random.shuffle(layer); jobs += layer
    log(f"{len(cached)} channels listed; {len(jobs)} candidate videos queued (target {a.per_channel}/channel)")

    stats = collections.Counter(); n = 0
    fout, fskip = OUT.open("a"), SKIPS.open("a")
    sess_local = threading.local()

    def work(job):
        nonlocal n
        vid, h = job
        c = cached[h]
        with _lock:
            if have[h] >= a.per_channel:
                stats["channel full"] += 1; return
        if gate.stopped or (a.max_minutes and time.time() - t0 > a.max_minutes * 60):
            return
        i, reason = extract(vid, gate)
        rec = None
        if i is not None and not i.get("heatmap"):
            reason = "no heatmap"
        elif i is not None and not (MIN_LEN <= (i.get("duration") or 0) <= MAX_LEN):
            reason = "duration out of range"
        elif i is not None:
            rec = build_record(i, c["genre"], c["name"], c["handle"])
            if not a.no_transcripts:
                if not hasattr(sess_local, "s"):
                    sess_local.s = requests.Session()
                rec["transcript"] = save_transcript(vid, i, cap, sess_local.s)
                if rec["transcript"] in ("failed", "deferred"):
                    stats["transcript " + rec["transcript"]] += 1
        with _lock:
            n += 1
            if rec:
                fout.write(json.dumps(rec) + "\n"); fout.flush()
                have[h] += 1; stats["saved"] += 1
                if rec.get("transcript") in ("manual", "auto"):
                    stats["transcripts"] += 1
            elif reason:
                fskip.write(json.dumps({"id": vid, "channel_handle": h, "reason": reason,
                                        "at": _utcnow().isoformat(timespec="seconds")}) + "\n")
                fskip.flush(); stats[reason if not reason.startswith("error") else "error"] += 1
            if n % 50 == 0:
                el = time.time() - t0
                log(f"[{n} processed / {len(jobs)} queued] {dict(stats)} {el/60:.1f} min")

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(work, jobs))
    fout.close(); fskip.close()
    log(f"DONE run: {dict(stats)}; blocks: {gate.blocks}; caption 429s: {cap.n429}; stopped={gate.stopped}; {(time.time()-t0)/60:.1f} min")
    log(f"total in {OUT.name}: {len(load_jsonl(OUT))}")


if __name__ == "__main__":
    main()
