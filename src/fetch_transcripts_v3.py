"""Back-fill English transcripts for data/v3/videos_v3.jsonl (mainly the seeded videos_big records, whose caption
URLs were never fetched; fetch_v3.py already grabs transcripts for videos it collects itself).

Output: data/v3/transcripts/<id>.json -> [[start_seconds, duration_seconds, text], ...]  (same as data/transcripts/)
Index:  data/v3/transcripts_index.jsonl  (id, kind manual|auto|legacy|null, lang, n_lines, fetched_at)

Order: stratified round-robin over genres; within a genre, videos with sponsor AND chapters first, then sponsor,
then chapters, then the rest (random within each tier, fixed seed). Resumable: ids already in the index (with a
transcript or a definitive "no English captions") are skipped. Same global backoff as fetch_v3.py.

Usage: python src/fetch_transcripts_v3.py [--target 4000] [--workers 2] [--max-minutes N]
"""
import json, sys, time, random, pathlib, argparse, collections, threading
from concurrent.futures import ThreadPoolExecutor
import requests

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import fetch_v3 as F  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=4000, help="stop when this many transcripts exist in total")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--max-minutes", type=float, default=0)
    ap.add_argument("--interval", type=float, default=6.0, help="min seconds between caption downloads")
    a = ap.parse_args()
    F.seed()
    t0 = time.time(); gate = F.Gate(); cap = F.CapGate(interval=a.interval)
    vids = F.load_jsonl(F.OUT)
    idx = {r["id"]: r for r in F.load_jsonl(F.TR_INDEX)}
    have = {p.stem for p in F.TR_DIR.glob("*.json")}
    settled = have | {i for i, r in idx.items() if r.get("kind") is None and r.get("note") != "failed"}
    rng = random.Random(0)
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for v in vids:
        if v["id"] in settled:
            continue
        tier = 0 if (v["sponsor"] and v["chapters"]) else 1 if v["sponsor"] else 2 if v["chapters"] else 3
        by[v.get("genre", "Other")][tier].append(v)
    queues = {}
    for g, tiers in by.items():
        q = []
        for t in sorted(tiers):
            rng.shuffle(tiers[t]); q += tiers[t]
        queues[g] = q
    order = []
    while any(queues.values()):
        for g in list(queues):
            if queues[g]:
                order.append(queues[g].pop(0))
    F.log(f"[transcripts] {len(have)} transcripts exist; {len(order)} candidates; target {a.target}")
    stats = collections.Counter(); lk = threading.Lock(); local = threading.local()

    def work(v):
        with lk:
            if len(have) >= a.target:
                return
        if gate.stopped or (a.max_minutes and time.time() - t0 > a.max_minutes * 60):
            return
        i, reason = F.extract(v["id"], gate)
        if i is None:
            with lk:
                stats["extract " + reason] += 1
            return
        if not hasattr(local, "s"):
            local.s = requests.Session()
        kind = F.save_transcript(v["id"], i, cap, local.s, block=True, stop=lambda: gate.stopped)
        if cap.n429 >= 12:
            gate.stopped = True  # timedtext persistently blocked: stop rather than hammer
        with lk:
            stats[str(kind)] += 1
            if kind in ("manual", "auto"):
                have.add(v["id"])
            n = sum(stats.values())
            if n % 50 == 0:
                F.log(f"[transcripts] {n} processed, {len(have)} total transcripts, {dict(stats)}, "
                      f"{(time.time()-t0)/60:.1f} min")

    with ThreadPoolExecutor(min(a.workers, 4)) as ex:
        list(ex.map(work, order))
    F.log(f"[transcripts] DONE: {len(have)} transcripts; {dict(stats)}; blocks {gate.blocks}; caption 429s {cap.n429}; stopped={gate.stopped}; "
          f"{(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
