"""Build the explorer's data files from data/videos_big.jsonl (+ data/transcripts/).

  explorer/index.json        light list: id, channel, genre, title, duration, views, gain, sparkline, has-transcript
  explorer/g/<genre>.json    per-genre details: chapters, sponsors, ad plans, ad-cost and audience curves
  explorer/tx/<id>.json      transcript lines [[start_s, text], ...] for videos that have one
"""
import sys, json, re, pathlib
import numpy as np
from multiprocessing import Pool
HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))
from model import load_videos, build, Params, solve_dp, even_spacing, evaluate
from experiments import budget, LAM

TX = ROOT / "data" / "transcripts"
slug = lambda g: re.sub(r"[^a-z]+", "-", g.lower()).strip("-")
r3 = lambda a: [round(float(x), 3) for x in a]
r2 = lambda a: [round(float(x), 2) for x in a]


def one(v):
    try:
        inst = build(v, Params()); K = budget(inst)
        ads, _ = solve_dp(inst, K, LAM)
    except Exception:
        return None
    even = even_spacing(inst, len(ads)) if ads else []
    eo, ee = evaluate(inst, ads, LAM), evaluate(inst, even, LAM)
    gain = round(100 * (eo["impressions"] / ee["impressions"] - 1), 1) if ads and ee["impressions"] else 0.0
    # sparkline/main curve: raw heatmap resampled to 100 points (same as before)
    hm = v["heatmap"]; mids = [(a + b) / 2 for a, b, _ in hm]; vals = [c for *_, c in hm]
    c = np.interp((np.arange(100) + .5) * v["duration"] / 100, mids, vals)
    slot = lambda t: round((t + .5) * inst.dt)
    light = dict(id=v["id"], ch=v["channel"], g=v.get("genre") or "Other", t=v["title"], d=v["duration"],
                 views=v.get("views") or 0, gain=gain, c=r2(c), tx=(TX / f"{v['id']}.json").exists())
    detail = dict(chap=[[int(a), t or ""] for a, _, t in v.get("chapters") or []],
                  sp=[[int(s["start"]), int(s["end"]), s["category"]] for s in v.get("sponsor") or []],
                  opt=[slot(a) for a in ads], even=[slot(a) for a in even],
                  q=r2(100 * inst.q), h=r2(100 * inst.h), cn=r3(evaluate(inst, [], LAM)["curve"]),
                  ce=r3(ee["curve"]), co=r3(eo["curve"]), ok=[i for i, a in enumerate(inst.allowed) if not a])
    return light, detail


if __name__ == "__main__":
    vids = load_videos(ROOT / "data" / "videos_big.jsonl")
    with Pool() as p:
        out = [o for o in p.map(one, vids, chunksize=20) if o]
    (HERE / "g").mkdir(exist_ok=True); (HERE / "tx").mkdir(exist_ok=True)
    for f in list((HERE / "g").glob("*.json")) + list((HERE / "tx").glob("*.json")):
        f.unlink()
    light = [l for l, _ in out]
    by = {}
    for l, d in out:
        by.setdefault(slug(l["g"]), {})[l["id"]] = d
    for g, m in by.items():
        json.dump(m, open(HERE / "g" / f"{g}.json", "w"), separators=(",", ":"), ensure_ascii=False)
    json.dump(light, open(HERE / "index.json", "w"), separators=(",", ":"), ensure_ascii=False)
    n = 0
    for l in light:
        if l["tx"]:
            tr = json.load(open(TX / f"{l['id']}.json"))
            json.dump([[round(s, 1), re.sub(r"\s+", " ", t).strip()] for s, _, t in tr],
                      open(HERE / "tx" / f"{l['id']}.json", "w"), separators=(",", ":"), ensure_ascii=False); n += 1
    old = HERE / "data.json"
    if old.exists():
        old.unlink()
    print(len(light), "videos,", len(by), "genres,", n, "transcripts")
    print("index.json", (HERE / "index.json").stat().st_size // 1024, "KB; largest genre file",
          max(f.stat().st_size for f in (HERE / "g").glob("*.json")) // 1024, "KB")
