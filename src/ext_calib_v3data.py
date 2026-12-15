"""ext_calib round 2 (v3 data): snapshot loading, per-second replay arrays, sponsor-read tables, choice features.

Data: data/v3/snapshot_r2.jsonl only (frozen; its id list is verified against snapshot_r2.meta.json).
Never reads data/v3/videos_v3.jsonl (still being appended).

Conventions
  * "SB segment"   any SponsorBlock segment of category sponsor or selfpromo (these are cut / masked).
  * "read"         a segment of category sponsor (the unit of analysis).
  * raw timeline   the video as published; content timeline: every SB segment cut out.
  * The replay heatmap has 100 bins of width D/100; bin 0 is the opening spike and is never used as a level.
"""
import sys, json, pathlib, hashlib, re
import numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from model import ROOT

SNAP = ROOT / "data" / "v3" / "snapshot_r2.jsonl"
import snapshot_util; snapshot_util.ensure(SNAP)  # unpack the shipped .gz on first use
META = ROOT / "data" / "v3" / "snapshot_r2.meta.json"
OUT = ROOT / "results" / "ext_calib" / "v3"
FIG = ROOT / "figs" / "ext_calib" / "v3"
SB_CATS = ("sponsor", "selfpromo")
SPONSOR_TITLE = re.compile(r"sponsor|\bad\b|ad[- ]?spot|ad break|advert|brought to you|partner", re.I)
T = 100
REGIME_S = 60.0          # pre-roll: < 60 s of content before the read; end-roll: < 60 s of content after it


def _norm(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def load_snapshot():
    """All snapshot videos, with verified id hash and a subscriber count for every channel."""
    vids = [json.loads(l) for l in open(SNAP)]
    meta = json.load(open(META))
    ids = sorted(v["id"] for v in vids)
    h = hashlib.sha256("\n".join(ids).encode()).hexdigest()
    assert h == meta["id_sha256"] and len(ids) == meta["n_videos"] == len(set(ids)), "snapshot hash/count mismatch"
    ch = pd.read_csv(ROOT / "data" / "v3" / "channels.csv")
    subs = {}
    for r in ch.itertuples():
        subs[_norm(r.channel)] = r.subscribers_latest
        subs[_norm(r.handle)] = r.subscribers_latest
    for v in vids:
        if not v.get("subscribers"):
            v["subscribers"] = subs.get(_norm(v["channel"]))
    return vids, meta


def merge(segs):
    out = []
    for s, e in sorted([list(x) for x in segs]):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def sb_segments(v):
    D = float(v["duration"])
    return merge([(max(0.0, s["start"]), min(D, s["end"])) for s in v.get("sponsor") or []
                  if s.get("category") in SB_CATS and s["end"] > s["start"]])


def reads(v):
    D = float(v["duration"])
    return sorted([(max(0.0, s["start"]), min(D, s["end"])) for s in v.get("sponsor") or []
                   if s.get("category") == "sponsor" and s["end"] > s["start"]])


def per_second(v):
    """Replay level on a 1-s grid (piecewise constant per heatmap bin); bin 0 (opening spike) -> NaN."""
    D = float(v["duration"])
    hm = np.array(v["heatmap"], float)
    sec = np.arange(int(np.floor(D))) + 0.5
    idx = np.clip(np.searchsorted(hm[:, 1], sec, side="right"), 0, len(hm) - 1)
    val = hm[idx, 2].copy()
    val[idx == 0] = np.nan
    return val, D / len(hm)


def chapter_starts(v, titled=False):
    """Chapter start times (> 0). titled=True returns only sponsor-titled ones; False excludes them."""
    out = []
    for c in v.get("chapters") or []:
        if c[0] <= 0:
            continue
        st = bool(SPONSOR_TITLE.search(str(c[2])))
        if st == titled:
            out.append(float(c[0]))
    return out


def cmap_factory(cut):
    def cmap(t):
        return t - sum(min(max(t - s, 0), e - s) for s, e in cut)
    return cmap


# ---------------------------------------------------------------- choice features (content timeline)
def _slot_curve(vsec, Dc):
    """Per-slot interest curve as in model.build: slot means, 5-slot smoothing, opening 3% -> median, min-max."""
    n = len(vsec)
    edges = np.linspace(0, n, T + 1).astype(int)
    raw = np.array([np.nanmean(vsec[a:b]) if b > a and np.isfinite(vsec[a:b]).any() else np.nan
                    for a, b in zip(edges[:-1], edges[1:])])
    raw = pd.Series(raw).interpolate(limit_direction="both").to_numpy()
    I = np.convolve(np.pad(raw, 2, mode="edge"), np.ones(5) / 5, mode="valid")
    mids = (np.arange(T) + 0.5) * Dc / T
    I[mids < 0.03 * Dc] = np.median(I)
    lo, hi = I.min(), max(I.min() + 1e-9, I.max())
    return (I - lo) / (hi - lo), lo, hi


def content_features(v, cut, chap_raw, choice_raw=None):
    """Three constructions of the interest features on the content timeline.

    cut       list of (s, e) raw-time segments to cut (zero-length allowed: a pseudo-read insertion point)
    chap_raw  chapter start times (raw) to map onto the content timeline (chapters inside a cut are dropped)
    Returns dict with I/ahead/now per construction, chap (bool T), Dc, dt, slot-start times.
      mask   round-1 operator: linear interpolation over [p - 1 bin, p + max(45 s, 2 bins)] at every cut point p;
             ahead = mean interest over the next minute (slots).
      nomask raw spliced heatmap; same ahead.
      sym    the same zones set to missing for every cut point; ahead = mean over [t+45 s, t+105 s] and
             now = mean over [t-60 s, t) of the observed seconds -- the same operator for every slot.
    """
    val, bw = per_second(v)
    sec = np.arange(len(val)) + 0.5
    keep = np.ones(len(val), bool)
    for s, e in cut:
        keep &= ~((sec >= s) & (sec < e))
    cmap = cmap_factory(cut)
    vk = val[keep]
    Dc = float(cmap(float(v["duration"])))
    pts = sorted({cmap(s) for s, _ in cut})
    v_mask, v_nan = vk.copy(), vk.copy()
    for p in pts:
        a, b = int(max(0, np.floor(p - bw))), int(min(len(vk) - 1, np.ceil(p + max(45.0, 2 * bw))))
        if b <= a:
            continue
        la = v_mask[a - 1] if a > 0 and np.isfinite(v_mask[a - 1]) else v_mask[b]
        lb = v_mask[b] if np.isfinite(v_mask[b]) else la
        v_mask[a:b] = np.linspace(la, lb, b - a + 2)[1:-1]
        v_nan[a:b] = np.nan
    dt = Dc / T
    k = max(1, int(round(60.0 / dt)))
    out = dict(Dc=Dc, dt=dt, cmap=cmap)
    for name, vs in (("mask", v_mask), ("nomask", vk)):
        I, _, _ = _slot_curve(vs, Dc)
        out[f"I_{name}"] = I
        out[f"ahead_{name}"] = np.array([I[t:t + k].mean() for t in range(T)])
        out[f"now_{name}"] = I
    I, lo, hi = _slot_curve(v_nan, Dc)
    out["I_sym"] = I
    n = len(v_nan)

    def wmean(a, b):
        a, b = int(max(0, a)), int(min(n, b))
        x = v_nan[a:b] if b > a else np.array([])
        x = x[np.isfinite(x)]
        return (x.mean() - lo) / (hi - lo) if len(x) else np.nan
    ts = np.arange(T) * dt
    ah = np.array([wmean(t + 45, t + 105) for t in ts])
    nw = np.array([wmean(t - 60, t) for t in ts])
    out["ahead_sym"] = np.where(np.isfinite(ah), ah, I.mean())
    out["now_sym"] = np.where(np.isfinite(nw), nw, I.mean())
    chap = np.zeros(T, bool)
    for c in chap_raw:
        if any(s - 2 <= c < e - 2 for s, e in cut if e > s):
            continue
        j = int(round(cmap(c) / dt))
        if 0 < j < T:
            chap[j] = True
    out["chap"] = chap
    out["m"] = (np.arange(T) + 0.5) * dt / 60.0
    out["allowed"] = (ts >= REGIME_S) & (ts <= Dc - REGIME_S)
    if choice_raw is not None:
        p = cmap(choice_raw)
        out["p"] = p
        al = np.where(out["allowed"])[0]
        out["c"] = int(al[np.argmin(np.abs(al * dt - p))]) if len(al) else -1
    return out
