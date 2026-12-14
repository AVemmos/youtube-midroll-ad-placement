"""Scale track runner.  python src/ext_scale_run.py [snapshot|audit|dpcheck|bench|pareto|disc|summary|figs|all]

Data: the frozen snapshot data/v3/snapshot_r2.jsonl only (never videos_v3.jsonl). 4 worker processes at most.
"""
import sys, json, time, pathlib, datetime, collections
import numpy as np, pandas as pd
from multiprocessing import Pool

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import model
from ext_scale import *

NPROC = 4
B = 1000
RES.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
DBINS = [0, 12, 20, 30, 1e9]
DLAB = ["8-12 min", "12-20 min", "20-30 min", "30+ min"]
SIMPLE = ["Even spacing", "Chapter breaks", "Lowest-interest moments", "Even, snapped to chapter", "Random feasible (mean of 20)"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def snapshot():
    vids, ids, sha = load_snapshot()
    chans = sorted({v["channel"] for v in vids})
    with open(RES / "v3_snapshot_ids.txt", "w") as f:
        f.write(f"# source: data/v3/snapshot_r2.jsonl (frozen copy; videos_v3.jsonl not read)\n")
        f.write(f"# n_videos: {len(ids)}\n# n_channels: {len(chans)}\n# sha256(sorted ids joined by newline): {sha}\n")
        f.write(f"# written: {datetime.datetime.now().isoformat(timespec='seconds')}\n")
        f.write("\n".join(ids) + "\n")
    log("snapshot", len(ids), len(chans), sha)


# ---------------------------------------------------------------- (A) audit
def _q(x, name, rows, sec):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    for p in (0, 10, 25, 50, 75, 90, 100):
        rows.append(dict(section=sec, item=f"{name} p{p}", value=float(np.percentile(x, p))))
    rows.append(dict(section=sec, item=f"{name} n", value=len(x)))


def _build_check(v):
    out = []
    for sname, kw in SETTINGS.items():
        try:
            inst = build(v, Params(**kw))
            bad = []
            if not np.all(np.isfinite(inst.h)) or not np.all(np.isfinite(inst.q)):
                bad.append("non-finite h/q")
            if inst.allowed.sum() == 0:
                bad.append("no allowed slot")
            if np.ptp(inst.interest) == 0:
                bad.append("flat heatmap")
            out.append((sname, ";".join(bad) or "ok"))
        except Exception as e:
            out.append((sname, f"exception {type(e).__name__}: {str(e)[:60]}"))
    return v["id"], out


def audit():
    vids, ids, sha = load_snapshot()
    df = pd.DataFrame([dict(id=v["id"], channel=v["channel"], genre=v.get("genre"), source=v.get("source"),
                            minutes=v["duration"] / 60, views=v.get("views"), subs=v.get("subscribers"),
                            handle=v.get("channel_handle"), upload=v.get("upload_date"),
                            n_chap=len([c for c in v.get("chapters", []) if c[0] > 0]),
                            n_sponsor=len([s for s in v.get("sponsor", []) if s.get("category") == "sponsor"]),
                            n_bins=len(v["heatmap"]), transcript=bool(v.get("transcript"))) for v in vids])
    orig = {json.loads(l)["id"] for l in open(ROOT / "data" / "videos.jsonl")}
    ch = pd.read_csv(ROOT / "data" / "v3" / "channels.csv")
    subs_by_name = dict(zip(ch.channel, ch.subscribers_latest))
    df["subs"] = df.subs.fillna(df.channel.map(subs_by_name))
    rows = []
    S = "overall"
    for k, v in [("videos", len(df)), ("channels", df.channel.nunique()), ("genres", df.genre.nunique()),
                 ("id sha256", sha), ("videos from videos_big (seed)", (df.source == "videos_big").sum()),
                 ("videos new in v3", (df.source == "v3").sum()), ("original 168 in snapshot", df.id.isin(orig).sum()),
                 ("share with chapters (>=1 start after 0 s)", (df.n_chap > 0).mean()),
                 ("share with SponsorBlock sponsor segment", (df.n_sponsor > 0).mean()),
                 ("share with transcript field", df.transcript.mean()),
                 ("upload_date min", df.upload.min()), ("upload_date max", df.upload.max()),
                 ("channels with subscriber count", df.dropna(subset=["subs"]).channel.nunique())]:
        rows.append(dict(section=S, item=k, value=v))
    _q(df.minutes, "duration_min", rows, "distribution")
    _q(df.views, "views", rows, "distribution")
    _q(df.groupby("channel").subs.first(), "subscribers (per channel)", rows, "distribution")
    _q(df.groupby("channel").size(), "videos per channel", rows, "distribution")
    _q(df.n_bins, "heatmap bins", rows, "distribution")
    for g, d in df.groupby("genre"):
        rows += [dict(section="genre", item=f"{g} | videos", value=len(d)),
                 dict(section="genre", item=f"{g} | channels", value=d.channel.nunique()),
                 dict(section="genre", item=f"{g} | share chapters", value=(d.n_chap > 0).mean()),
                 dict(section="genre", item=f"{g} | share sponsor", value=(d.n_sponsor > 0).mean()),
                 dict(section="genre", item=f"{g} | median minutes", value=d.minutes.median()),
                 dict(section="genre", item=f"{g} | median views", value=d.views.median())]
    df["dbin"] = pd.cut(df.minutes, DBINS, labels=DLAB, right=False)
    for b, d in df.groupby("dbin", observed=True):
        rows.append(dict(section="duration bin", item=f"{b} | videos", value=len(d)))
    with Pool(NPROC) as pool:
        chk = pool.map(_build_check, vids, chunksize=50)
    cnt = collections.Counter((s, r) for _, out in chk for s, r in out)
    for (s, r), c in sorted(cnt.items()):
        rows.append(dict(section="build()", item=f"{s} | {r}", value=c))
    # skips: only lines written before the snapshot was frozen
    cutoff = datetime.datetime.fromtimestamp(SNAP.stat().st_mtime, datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    sk = []
    for l in open(ROOT / "data" / "v3" / "skips.jsonl"):
        try:
            r = json.loads(l)
        except Exception:
            continue
        if r.get("at", "") <= cutoff:
            sk.append(r)
    sk = pd.DataFrame(sk)
    h2g = dict(zip(ch.handle.str.lower(), ch.genre))
    sk["genre"] = sk.channel_handle.str.lower().map(h2g)
    rows.append(dict(section="skips", item="cutoff (UTC, snapshot mtime)", value=cutoff))
    new = df[df.source == "v3"]
    tried_all = len(new) + len(sk)
    for reason, c in sk.reason.value_counts().items():
        rows.append(dict(section="skips", item=f"{reason} | count", value=c))
        rows.append(dict(section="skips", item=f"{reason} | share of tried v3 videos", value=c / tried_all))
    rows.append(dict(section="skips", item="tried v3 videos (saved v3 + skipped)", value=tried_all))
    for g in sorted(set(new.genre) | set(sk.genre.dropna())):
        saved = (new.genre == g).sum(); nh = ((sk.genre == g) & (sk.reason == "no heatmap")).sum(); ns = (sk.genre == g).sum()
        rows.append(dict(section="skips by genre", item=f"{g} | tried", value=saved + ns))
        rows.append(dict(section="skips by genre", item=f"{g} | share skipped for no heatmap", value=nh / max(1, saved + ns)))
    rows.append(dict(section="skips", item="skips with unmapped genre", value=int(sk.genre.isna().sum())))
    sr = pd.read_csv(ROOT / "data" / "v3" / "skip_reasons.csv")
    rows.append(dict(section="channels", item="channel listings failed (skip_reasons.csv)", value=int((sr.kind == "channel_failed").sum())))
    rows.append(dict(section="selection", item="statement",
                     value="hand-picked popular channels (21 genres); the most recent 8-60 min uploads; only videos with a most-replayed heatmap, which YouTube shows only for videos with enough views"))
    pd.DataFrame(rows).to_csv(RES / "dataset_audit.csv", index=False)
    log("audit rows", len(rows))


# ---------------------------------------------------------------- (B) DP check
def _dpcheck(args):
    i, v = args
    K = i % 8 + 1; lam = (1.0, 10.0, 100.0)[(i // 8) % 3]; alpha = (1.5, 0.0, -1.5)[(i // 24) % 3]
    inst = build(v, Params(alpha=alpha))
    t = time.perf_counter(); a, va = model.solve_dp(inst, K, lam); ta = time.perf_counter() - t
    t = time.perf_counter(); b, vb = solve_fast(inst, K, lam); tb = time.perf_counter() - t
    ea, eb = evaluate(inst, a, lam)["obj"], evaluate(inst, b, lam)["obj"]
    return dict(video=v["id"], channel=v["channel"], K=K, lam=lam, alpha=alpha, n_ads_ref=len(a), n_ads_fast=len(b),
                val_ref=va, val_fast=vb, abs_val_diff=abs(va - vb), eval_ref=ea, eval_fast=eb, abs_eval_diff=abs(ea - eb),
                same_plan=sorted(a) == sorted(b), feasible_fast=feasible(inst, b, K), t_ref_s=ta, t_fast_s=tb)


def dpcheck():
    vids, ids, _ = load_snapshot()
    rng = np.random.default_rng(1)
    pick = rng.choice(len(vids), 384, replace=False)
    with Pool(NPROC) as pool:
        rows = pool.map(_dpcheck, [(i, vids[j]) for i, j in enumerate(pick)])
    d = pd.DataFrame(rows); d.to_csv(RES / "dp_check.csv", index=False)
    log("dpcheck n", len(d), "max val diff", d.abs_val_diff.max(), "max eval diff", d.abs_eval_diff.max(),
        "same plan", d.same_plan.mean(), "K covered", sorted(d.K.unique()))
    assert d.abs_val_diff.max() < 1e-9 and d.abs_eval_diff.max() < 1e-9 and d.feasible_fast.all()


# ---------------------------------------------------------------- (C, D) benchmark
def bench():
    vids, ids, _ = load_snapshot()
    order = {k: i for i, k in enumerate(ids)}
    t0 = time.time()
    rows, cross = [], []
    with Pool(NPROC) as pool:
        for i, (r, c) in enumerate(pool.imap_unordered(bench_video, [(v, order[v["id"]]) for v in vids], chunksize=20)):
            rows += r; cross += c
            if i % 1000 == 0:
                log("bench", i, f"{time.time() - t0:.0f}s")
    d = pd.DataFrame(rows).sort_values(["setting", "video", "plan"])
    d.to_csv(RES / "bench_v3.csv", index=False, float_format="%.8g")
    pd.DataFrame(cross).sort_values(["video", "opt_under", "eval_under"]).to_csv(RES / "cross_eval_videos.csv", index=False, float_format="%.8g")
    log("bench done", len(d), f"{time.time() - t0:.0f}s")


def pareto():
    vids, _, _ = load_snapshot()
    with Pool(NPROC) as pool:
        rows = [r for rr in pool.map(pareto_video, vids, chunksize=50) for r in rr]
    pd.DataFrame(rows).to_csv(RES / "pareto_v3_videos.csv", index=False, float_format="%.8g")
    log("pareto", len(rows))


def disc():
    vids, _, _ = load_snapshot()
    df = pd.DataFrame([dict(i=i, genre=v.get("genre"), minutes=v["duration"] / 60) for i, v in enumerate(vids)])
    df["dbin"] = pd.cut(df.minutes, DBINS, labels=DLAB, right=False)
    rng = np.random.default_rng(2)
    n = 500; pick = []
    for _, g in df.groupby(["genre", "dbin"], observed=True):
        k = len(g) * n / len(df)
        k = int(np.floor(k) + (rng.random() < k - np.floor(k)))
        pick += list(rng.choice(g.i.values, min(k, len(g)), replace=False))
    sub = [vids[i] for i in sorted(pick)]
    with Pool(NPROC) as pool:
        rows = [r for rr in pool.map(discretisation_video, sub, chunksize=10) for r in rr]
    pd.DataFrame(rows).to_csv(RES / "discretisation_videos.csv", index=False, float_format="%.8g")
    log("disc", len(sub), "videos")


# ---------------------------------------------------------------- channel-cluster bootstrap
class Boot:
    """Resample channels with replacement (B draws, fixed seed); statistics are ratios of channel sums."""

    def __init__(self, channels, B=B, seed=0):
        self.ch = np.array(sorted(set(channels)))
        rng = np.random.default_rng(seed)
        self.W = rng.multinomial(len(self.ch), np.ones(len(self.ch)) / len(self.ch), size=B).astype(float)
        self.idx = {c: i for i, c in enumerate(self.ch)}

    def sums(self, d, col):
        s = np.zeros(len(self.ch)); ci = d.channel.map(self.idx).values
        np.add.at(s, ci, d[col].values.astype(float))
        return s

    def counts(self, d):
        s = np.zeros(len(self.ch)); np.add.at(s, d.channel.map(self.idx).values, 1.0)
        return s

    def ratio(self, num, den):
        """point, lo, hi of sum(num)/sum(den); channels absent from the subset get zero weight (den 0)."""
        pt = num.sum() / den.sum()
        dd = self.W @ den
        bs = (self.W @ num)[dd > 0] / dd[dd > 0]
        return pt, np.percentile(bs, 2.5), np.percentile(bs, 97.5)

    def mean(self, d, col):
        d = d[np.isfinite(d[col].astype(float))]
        return self.ratio(self.sums(d, col), self.counts(d))


def subsets(d, orig):
    yield "all", "all", d
    for g, x in d.groupby("genre"):
        yield "genre", g, x
    for b, x in d.groupby("dbin", observed=True):
        yield "duration", str(b), x
    for h, x in d.groupby("has_chapters"):
        yield "has_chapters", str(bool(h)), x
    yield "sample", "original 168", d[d.video.isin(orig)]
    yield "sample", "new (not in original 168)", d[~d.video.isin(orig)]


def ci_row(pt, lo, hi, **kw):
    return dict(kw, mean=pt, ci_lo=lo, ci_hi=hi)


def summary():
    orig = {json.loads(l)["id"] for l in open(ROOT / "data" / "videos.jsonl")}
    d = pd.read_csv(RES / "bench_v3.csv")
    d["dbin"] = pd.cut(d.minutes, DBINS, labels=DLAB, right=False)
    bt = Boot(d.channel)
    nV, nC = d.video.nunique(), d.channel.nunique()
    log("summary on", nV, "videos", nC, "channels")
    # bench_summary
    out = []
    for setting, ds in d.groupby("setting"):
        for st, sv, x in subsets(ds, orig):
            for plan, xp in x.groupby("plan"):
                for m in ("gain_share", "obj", "impressions", "watch_loss_pct", "n_ads"):
                    out.append(ci_row(*bt.mean(xp, m), setting=setting, subset_type=st, subset=sv, plan=plan, metric=m,
                                      n_videos=xp.video.nunique(), n_channels=xp.channel.nunique()))
    pd.DataFrame(out).to_csv(RES / "bench_summary.csv", index=False, float_format="%.6g")
    # uplift decomposition over every 4 minutes (impressions; ratio of sums)
    up = []
    for setting, ds in d.groupby("setting"):
        for st, sv, x in subsets(ds, orig):
            w = x.pivot_table(index=["video", "channel"], columns="plan", values="impressions").reset_index()
            wo = x.pivot_table(index=["video", "channel"], columns="plan", values="obj").reset_index()
            e4 = bt.sums(w, "Every 4 minutes")
            comps = {"total: optimal vs every 4 min": ("Optimal", "Every 4 minutes"),
                     "ad-count effect: even at optimal count vs every 4 min": ("Even spacing", "Every 4 minutes"),
                     "position effect: optimal vs even, same count": ("Optimal", "Even spacing"),
                     "matched count: optimal at every-4-min count vs every 4 min": ("Optimal at every-4-min count", "Every 4 minutes"),
                     "check: even at every-4-min count vs every 4 min": ("Even at every-4-min count", "Every 4 minutes")}
            for name, (a, b) in comps.items():
                for met, ww in (("impressions", w), ("obj", wo)):
                    num = bt.sums(ww, a) - bt.sums(ww, b); den = bt.sums(ww, "Every 4 minutes")
                    pt, lo, hi = bt.ratio(num, den)
                    up.append(ci_row(100 * pt, 100 * lo, 100 * hi, setting=setting, subset_type=st, subset=sv, component=name,
                                     metric=f"{met} change, % of every-4-min {met}", n_videos=len(w), n_channels=w.channel.nunique()))
            na = x[x.plan.isin(["Optimal", "Every 4 minutes"])].pivot_table(index=["video", "channel"], columns="plan", values="n_ads").reset_index()
            for p in ("Optimal", "Every 4 minutes"):
                up.append(ci_row(*bt.mean(na, p), setting=setting, subset_type=st, subset=sv, component=f"mean ads: {p}",
                                 metric="n_ads", n_videos=len(na), n_channels=na.channel.nunique()))
    pd.DataFrame(up).to_csv(RES / "uplift_decomposition.csv", index=False, float_format="%.6g")
    # sensitivity: ranking of simple rules + paired claims, on videos with chapters
    sens = []
    for setting, ds in d.groupby("setting"):
        x = ds[ds.has_chapters & ds.plan.isin(SIMPLE + ["Greedy", "Local search (1-swap)", "Every 4 minutes"])]
        w = x.pivot_table(index=["video", "channel"], columns="plan", values="gain_share").reset_index().dropna()
        means = {p: bt.mean(w, p) for p in SIMPLE + ["Greedy", "Local search (1-swap)", "Every 4 minutes"]}
        rank = {p: r + 1 for r, p in enumerate(sorted(SIMPLE, key=lambda p: -means[p][0]))}
        for p, (pt, lo, hi) in means.items():
            sens.append(ci_row(pt, lo, hi, setting=setting, kind="gain share (videos with chapters)", plan=p,
                               rank_among_simple=rank.get(p, np.nan), n_videos=len(w), n_channels=w.channel.nunique()))
        for a in ("Chapter breaks", "Lowest-interest moments", "Even, snapped to chapter"):
            for b in SIMPLE:
                if a == b:
                    continue
                w["_d"] = w[a] - w[b]
                sens.append(ci_row(*bt.mean(w, "_d"), setting=setting, kind="paired diff in gain share", plan=f"{a} minus {b}",
                                   rank_among_simple=np.nan, n_videos=len(w), n_channels=w.channel.nunique()))
        # chapter rule can place fewer ads than the optimum: repeat its comparisons where it places the full count
        na = ds[ds.plan.isin(["Chapter breaks", "Optimal"])].pivot_table(index="video", columns="plan", values="n_ads")
        full = set(na.index[na["Chapter breaks"] == na["Optimal"]])
        wf = w[w.video.isin(full)].copy()
        for b in SIMPLE:
            if b == "Chapter breaks":
                continue
            wf["_d"] = wf["Chapter breaks"] - wf[b]
            sens.append(ci_row(*bt.mean(wf, "_d"), setting=setting, kind="paired diff, chapter plan at full count",
                               plan=f"Chapter breaks minus {b}", rank_among_simple=np.nan, n_videos=len(wf), n_channels=wf.channel.nunique()))
        # all videos, rules defined everywhere
        x = ds[ds.plan.isin([p for p in SIMPLE if p != "Chapter breaks"])]
        w2 = x.pivot_table(index=["video", "channel"], columns="plan", values="gain_share").reset_index().dropna()
        for p in [p for p in SIMPLE if p != "Chapter breaks"]:
            sens.append(ci_row(*bt.mean(w2, p), setting=setting, kind="gain share (all videos)", plan=p,
                               rank_among_simple=np.nan, n_videos=len(w2), n_channels=w2.channel.nunique()))
    pd.DataFrame(sens).to_csv(RES / "sensitivity_alpha.csv", index=False, float_format="%.6g")
    # paired checks added by the round-2 verifier: watch-loss difference optimal minus every-4-min (same videos),
    # and chapter-minus-even gain share by duration bin (videos with chapters)
    pc = []
    for setting, ds in d.groupby("setting"):
        w = ds.pivot_table(index=["video", "channel"], columns="plan", values="watch_loss_pct").reset_index()
        for a in ("Optimal", "Optimal at every-4-min count"):
            w["_d"] = w[a] - w["Every 4 minutes"]
            pc.append(ci_row(*bt.mean(w, "_d"), setting=setting, check=f"watch loss pct-points: {a} minus Every 4 minutes",
                             subset="all", n_videos=len(w), n_channels=w.channel.nunique()))
        g = ds.pivot_table(index=["video", "channel", "minutes"], columns="plan", values="gain_share").reset_index()
        g = g.dropna(subset=["Chapter breaks"])
        g["dbin"] = pd.cut(g.minutes, DBINS, labels=DLAB, right=False)
        g["_d"] = g["Chapter breaks"] - g["Even spacing"]
        for b, y in g.groupby("dbin", observed=True):
            pc.append(ci_row(*bt.mean(y, "_d"), setting=setting, check="gain share: Chapter breaks minus Even spacing",
                             subset=str(b), n_videos=len(y), n_channels=y.channel.nunique()))
    pd.DataFrame(pc).to_csv(RES / "paired_checks.csv", index=False, float_format="%.6g")
    # cross evaluation
    c = pd.read_csv(RES / "cross_eval_videos.csv")
    cr = []
    for (a, b), x in c.groupby(["opt_under", "eval_under"]):
        for m in ("gain_share", "even_gain_share", "pct_of_opt"):
            cr.append(ci_row(*bt.mean(x, m), opt_under=a, eval_under=b, metric=m, n_videos=len(x), n_channels=x.channel.nunique()))
    pd.DataFrame(cr).to_csv(RES / "cross_eval.csv", index=False, float_format="%.6g")
    # discretisation
    dz = pd.read_csv(RES / "discretisation_videos.csv")
    bz = Boot(dz.channel, seed=3); dr = []
    for s, x in dz.groupby("setting"):
        for m in ("gain_share_mapped", "loss_pct_obj", "mean_abs_shift_s", "mapped_shifted", "n_ads_coarse", "n_ads_fine", "T_fine"):
            x = x.assign(**{m: x[m].astype(float)})
            dr.append(ci_row(*bz.mean(x, m), setting=s, metric=m, n_videos=len(x), n_channels=x.channel.nunique(),
                             p95=float(np.nanpercentile(x[m], 95)), max=float(np.nanmax(x[m]))))
    pd.DataFrame(dr).to_csv(RES / "discretisation.csv", index=False, float_format="%.6g")
    # pareto
    pv = pd.read_csv(RES / "pareto_v3_videos.csv"); bp = Boot(pv.channel, seed=4); pr = []
    for lam, x in pv.groupby("lam"):
        for gname, y in [("all", x)] + list(x.groupby("genre")):
            for m in ("ads_per_10min", "impressions", "watch_loss_pct", "n_ads"):
                pr.append(ci_row(*bp.mean(y, m), lam=lam, genre=gname, metric=m, n_videos=len(y), n_channels=y.channel.nunique()))
    pd.DataFrame(pr).to_csv(RES / "pareto_v3.csv", index=False, float_format="%.6g")
    log("summary written")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    steps = dict(snapshot=snapshot, audit=audit, dpcheck=dpcheck, bench=bench, pareto=pareto, disc=disc, summary=summary)
    if what == "figs":
        import ext_scale_figs; ext_scale_figs.main()
    elif what == "all":
        t0 = time.time()
        for f in steps.values():
            f()
        import ext_scale_figs; ext_scale_figs.main()
        log(f"all done in {time.time() - t0:.0f}s")
    else:
        steps[what]()
