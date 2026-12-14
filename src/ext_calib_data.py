"""ext_calib (A): placement dataset from real creator sponsor reads.

Each video with a SponsorBlock read becomes one discrete choice: the slot where the creator starts the FIRST
read. Two timelines are built:

  raw      the video as published (what experiments.sponsor() uses). The replay heatmap inside the read is
           depressed because viewers skip it, so "interest of the next minute" at the read start is
           mechanically low. Kept only to show that contamination.
  content  every sponsor/selfpromo segment is cut out of the video (heatmap, chapters, duration). The choice is
           the content-time point where the read was inserted, so the "next minute" is real content.
           Chapters that start inside a cut segment (e.g. "Sponsor message") are dropped; the content chapter
           that resumes after the read maps onto the insertion point. This is the primary timeline.

Samples: 'sponsor' (first segment of category sponsor) and 'any' (first sponsor OR selfpromo segment).
"""
import sys, json, pathlib, re
import numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from model import build, Params, ROOT

OUT = ROOT / "results" / "ext_calib"
T = 100
SPONSOR_TITLE = re.compile(r"sponsor|\bad\b|ad[- ]?spot|ad break|advert|brought to you|partner", re.I)


def merge(segs):
    segs = sorted([list(s) for s in segs])
    out = []
    for s, e in segs:
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def to_content(v, mask=True):
    """Cut all sponsor/selfpromo segments out of video v. Returns (new video dict, map old time -> content time, cuts).

    mask: viewers who skip a read land just after it, so the replay heatmap spikes for ~30-40 s after every read
    (and the coarse heatmap bins smear the read's low level ~1 bin before it). Both are artefacts of the read
    itself, so around every cut point we replace [p - 1 bin, p + max(45 s, 2 bins)] by a straight line between
    the levels on either side. mask=False keeps the raw spliced heatmap (sensitivity)."""
    D = float(v["duration"])
    cut = merge([(max(0, s["start"]), min(D, s["end"])) for s in v.get("sponsor") or []
                 if s.get("category") in ("sponsor", "selfpromo") and s["end"] > s["start"]])

    def cmap(t):
        return t - sum(min(max(t - s, 0), e - s) for s, e in cut)

    Dc = cmap(D)
    # heatmap on a 1-second grid (piecewise constant per bin), drop cut seconds, re-bin into 100 bins
    hm = np.array(v["heatmap"], float)
    sec = np.arange(int(np.floor(D))) + 0.5
    val = hm[np.clip(np.searchsorted(hm[:, 1], sec, side="right"), 0, len(hm) - 1), 2]
    keep = np.ones(len(sec), bool)
    for s, e in cut:
        keep &= ~((sec >= s) & (sec < e))
    vk = val[keep].copy()
    if mask:
        bw = D / len(hm)
        for p in sorted({cmap(s0) for s0, _ in cut}):
            a, b = int(max(0, np.floor(p - bw))), int(min(len(vk) - 1, np.ceil(p + max(45.0, 2 * bw))))
            if b <= a:
                continue
            la = vk[a - 1] if a > 0 else vk[b]
            lb = vk[b] if b < len(vk) - 1 or a == 0 else la
            vk[a:b] = np.linspace(la, lb, b - a + 2)[1:-1] if b - a > 0 else vk[a:b]
    edges = np.linspace(0, len(vk), 101).astype(int)
    hb = np.array([vk[a:b].mean() if b > a else np.nan for a, b in zip(edges[:-1], edges[1:])])
    hb = pd.Series(hb).interpolate(limit_direction="both").to_numpy()
    step = Dc / 100
    heat = [[i * step, (i + 1) * step, float(hb[i])] for i in range(100)]
    chaps = []
    for c in v.get("chapters") or []:
        inside = any(s - 2 <= c[0] < e - 2 for s, e in cut)
        if inside or SPONSOR_TITLE.search(str(c[2])):
            continue
        chaps.append([cmap(c[0]), None, c[2]])
    nv = dict(v, duration=Dc, heatmap=heat, chapters=chaps, sponsor=[])
    return nv, cmap, cut


def first_read(v, cats):
    segs = [s for s in v.get("sponsor") or [] if s.get("category") in cats]
    return min(segs, key=lambda s: s["start"]) if segs else None


def video_arrays(inst):
    """Everything f_theta needs that depends only on the video (and T)."""
    T, dt, D = inst.T, inst.dt, inst.duration
    I = inst.interest
    k = max(1, int(round(60.0 / dt)))
    ahead = np.array([I[t:t + k].mean() for t in range(T)])
    chap = np.zeros(T, bool)
    for c in inst.chapters:
        if 0 <= c < T:
            chap[c] = True
    mids = (np.arange(T) + 0.5) * dt
    return dict(I=I, ahead=ahead, chap=chap, allowed=inst.allowed.copy(), m=mids / 60.0, D=np.full(T, D), dt=np.full(T, dt))


def build_dataset():
    OUT.mkdir(parents=True, exist_ok=True)
    small_ids = {json.loads(l)["id"] for l in open(ROOT / "data" / "videos.jsonl")}
    vids = [json.loads(l) for l in open(ROOT / "data" / "videos_big.jsonl")]
    rows, arrays = [], {}
    excl = dict(total=len(vids), no_read=0, bad=0)
    for sample, cats in (("sponsor", ("sponsor",)), ("any", ("sponsor", "selfpromo"))):
        for v in vids:
            r = first_read(v, cats)
            if r is None:
                if sample == "sponsor":
                    excl["no_read"] += 1
                continue
            try:
                nv, cmap, cut = to_content(v)
                nv0 = to_content(v, mask=False)[0]
                if nv["duration"] < 180:
                    raise ValueError("content too short")
                inst_c = build(nv, Params(T=T))
                inst_r = build(v, Params(T=T))
                inst_n = build(nv0, Params(T=T))
            except Exception as ex:
                if sample == "sponsor":
                    excl["bad"] += 1
                continue
            for tl, inst, s in (("content", inst_c, cmap(r["start"])), ("content_nomask", inst_n, cmap(r["start"])),
                                ("raw", inst_r, r["start"])):
                al = np.where(inst.allowed)[0]
                c_raw = int(round(s / inst.dt))
                c = int(min(max(c_raw, al[0]), al[-1]))
                A = video_arrays(inst)
                key = (sample, tl, v["id"])
                arrays[key] = A
                rows.append(dict(sample=sample, timeline=tl, video=v["id"], channel=v["channel"], genre=v.get("genre"),
                                 in168=v["id"] in small_ids, duration_min=float(v["duration"]) / 60,
                                 timeline_min=inst.duration / 60, T=T, dt_s=inst.dt, read_cat=r["category"],
                                 read_start_s=r["start"], read_len_s=r["end"] - r["start"], choice_time_s=s,
                                 c_unclamped=c_raw, c=c, frac=c / T, clamped=c != c_raw,
                                 clamp_side="lead" if c_raw < al[0] else ("tail" if c_raw > al[-1] else ""),
                                 n_allowed=len(al), n_chapters=int(A["chap"].sum()), has_chapters=bool(A["chap"].any()),
                                 chapter_at_c=bool(A["chap"][c]),
                                 n_reads=len([x for x in v.get("sponsor") or [] if x.get("category") in cats]),
                                 cut_min=sum(e - s0 for s0, e in cut) / 60))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "placements.csv", index=False)
    np.savez_compressed(OUT / "arrays.npz", **{f"{k[0]}|{k[1]}|{k[2]}|{n}": a for k, A in arrays.items() for n, a in A.items()})
    summ = [dict(item="videos in videos_big.jsonl", n=excl["total"]),
            dict(item="no sponsor-category read", n=excl["no_read"]),
            dict(item="excluded (content < 3 min or build error)", n=excl["bad"])]
    for (smp, tl), g in df.groupby(["sample", "timeline"]):
        summ += [dict(item=f"{smp}/{tl}: placements", n=len(g)),
                 dict(item=f"{smp}/{tl}: channels", n=g.channel.nunique()),
                 dict(item=f"{smp}/{tl}: genres", n=g.genre.nunique()),
                 dict(item=f"{smp}/{tl}: in 168-video set", n=int(g.in168.sum())),
                 dict(item=f"{smp}/{tl}: clamped lead (read in first minute)", n=int((g.clamp_side == "lead").sum())),
                 dict(item=f"{smp}/{tl}: clamped tail (read in last 30 s)", n=int((g.clamp_side == "tail").sum())),
                 dict(item=f"{smp}/{tl}: interior (not clamped)", n=int((~g.clamped).sum())),
                 dict(item=f"{smp}/{tl}: with chapters", n=int(g.has_chapters.sum())),
                 dict(item=f"{smp}/{tl}: chapter boundary exactly at choice", n=int(g.chapter_at_c.sum()))]
    pd.DataFrame(summ).to_csv(OUT / "data_summary.csv", index=False)
    print(pd.DataFrame(summ).to_string())
    return df


def load(sample="sponsor", timeline="content", interior=False):
    """Stacked arrays (N x T) plus the placements frame for one sample/timeline."""
    df = pd.read_csv(OUT / "placements.csv")
    df = df[(df["sample"] == sample) & (df.timeline == timeline)].reset_index(drop=True)
    if interior:
        df = df[~df.clamped].reset_index(drop=True)
    z = np.load(OUT / "arrays.npz")
    X = {n: np.stack([z[f"{sample}|{timeline}|{vid}|{n}"] for vid in df.video]) for n in
         ("I", "ahead", "chap", "allowed", "m", "D", "dt")}
    X["D"], X["dt"] = X["D"][:, 0], X["dt"][:, 0]
    X["c"] = df.c.to_numpy()
    return df, X


if __name__ == "__main__":
    build_dataset()
