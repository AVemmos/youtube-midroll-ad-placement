"""ext_calib round 2, task B: viewer avoidance of sponsor reads, measured in the replay heatmap, against placebos.

Unit: every sponsor read at least max(20 s, 2 heatmap bins) long (v3 snapshot).
  baseline  b = mean replay level over [s-120, s) and [e+45, e+165), using only "clean" seconds
            (not inside any SponsorBlock segment, not in the 45 s landing zone after one, not heatmap bin 0)
  dip       log((inside + c) / (b + c)),  c = 0.05            (negative = viewers skip the read)
  spike     mean level over [e, e+30) - b                      (skip-landing spike)
Placebos: (i) 5 pseudo-segments of the same length at random positions in the same video, at least 60 s from
any SponsorBlock segment; (ii) one position- and length-matched pseudo-segment in a video of the same genre
with no SponsorBlock segment. Identical window rules for real and placebo segments.
Regressions: own OLS with fixed effects removed by demeaning and channel-clustered (CR1) standard errors.

Writes results/ext_calib/v3/{avoidance_segments.csv, placebo.csv, avoidance_fits.csv, avoidance_profile.csv}.
"""
import sys, pathlib
import numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import ext_calib_v3data as D
from ext_calib_v3desc import cboot

C_OFF = 0.05
N_PLACEBO = 5
SEED = 11


class Video:
    def __init__(self, v):
        self.v = v
        self.val, self.bw = D.per_second(v)
        self.D = float(v["duration"])
        self.n = len(self.val)
        self.sb = D.sb_segments(v)
        sec = np.arange(self.n) + 0.5
        dirty = ~np.isfinite(self.val)
        for s, e in self.sb:
            dirty |= (sec >= s) & (sec < e + 45)
        self.dirty = dirty
        self.ch_c = np.array(D.chapter_starts(v, titled=False))
        self.ch_s = np.array(D.chapter_starts(v, titled=True))

    def mean(self, a, b, clean=True, exclude=None):
        a, b = int(max(0, np.floor(a))), int(min(self.n, np.ceil(b)))
        if b <= a:
            return np.nan, 0
        x = self.val[a:b]
        ok = np.isfinite(x)
        if clean:
            ok &= ~self.dirty[a:b]
        if exclude is not None:
            ok &= ~exclude[a:b]
        return (x[ok].mean() if ok.any() else np.nan), int(ok.sum())

    def window(self, s, e, own=None, side="both"):
        """Outcomes and covariates for a (real or pseudo) segment [s, e). own: index of the real SB segment.
        side: which baseline windows are required and used: "both" (the primary definition), "pre" or "post"
        (one-sided baseline, used only in the extended sample for reads without both windows)."""
        if s < self.bw or e > self.D:
            return "opening bin or past end"
        ins = self.val[int(np.floor(s)):int(np.ceil(e))]
        if not len(ins) or not np.isfinite(ins).all():
            return "opening bin or past end"
        pre, npre = self.mean(s - 120, s)
        post, npost = self.mean(e + 45, e + 165)
        if side in ("both", "pre") and npre < 30:
            return "< 30 clean s in the pre window"
        if side in ("both", "post") and npost < 30:
            return "< 30 clean s in the post window"
        if side == "both":
            base = (pre * npre + post * npost) / (npre + npost)
        else:
            base = pre if side == "pre" else post
        # landing window: exclude other SB segments (and their landing zones) but not this read's own landing
        other = np.zeros(self.n, bool)
        sec = np.arange(self.n) + 0.5
        for j, (a, b) in enumerate(self.sb):
            if own is not None and j == own:
                continue
            other |= (sec >= a) & (sec < b + 45)
        land, nland = self.mean(e, e + 30, clean=False, exclude=other | ~np.isfinite(self.val))
        if nland < 15:
            return "< 15 clean s in the landing window"
        # bins lying fully inside the segment (no smear from the neighbouring content or the landing spike)
        b0, b1 = int(np.ceil(s / self.bw)), int(np.floor(e / self.bw))
        core = self.val[int(b0 * self.bw):int(b1 * self.bw)] if b1 > b0 else np.array([])
        core = core[np.isfinite(core)]
        inside_core = float(core.mean()) if len(core) else np.nan
        p1, n1 = self.mean(s - 60, s)
        p2, n2 = self.mean(s - 120, s - 60)
        inside = float(ins.mean())
        prev = [b for (a, b) in self.sb if b <= s + 1e-6]
        gap = s - max(prev) if prev else np.nan
        v = self.v
        return dict(inside=inside, inside_core=inside_core, base=base, baseline_sides=side,
                    video_level=float(np.nanmean(np.where(self.dirty, np.nan, self.val))),
                    pre_level=pre if npre >= 30 else np.nan, post_level=post if npost >= 30 else np.nan, landing=land,
                    pre_slope=(p1 - p2) if (n1 >= 15 and n2 >= 15) else np.nan,
                    dip=np.log((inside + C_OFF) / (base + C_OFF)), spike=land - base,
                    dip_c02=np.log((inside + 0.02) / (base + 0.02)), dip_c10=np.log((inside + 0.1) / (base + 0.1)),
                    pos_frac=s / self.D, minutes=s / 60, len_s=e - s, log_len=np.log(e - s),
                    chap5=bool(len(self.ch_c) and np.min(np.abs(self.ch_c - s)) <= 5),
                    stchap5=bool(len(self.ch_s) and np.min(np.abs(self.ch_s - s)) <= 5),
                    gap_prev_s=gap, no_prev=float(not prev), recent=float(bool(prev) and gap < 240),
                    n_prev=len(prev), duration_s=self.D, log_dur=np.log(self.D),
                    log_views=np.log10(max(1, v.get("views") or 1)), log_subs=(np.log10(float(v["subscribers"])) if v.get("subscribers") and np.isfinite(float(v["subscribers"]))
                              and float(v["subscribers"]) > 0 else np.nan),
                    video=v["id"], channel=v["channel"], genre=v.get("genre"))

    def free_for_placebo(self, s, e):
        return all(e + 60 <= a or s - 60 >= b for a, b in self.sb)


def profile(V, s, e, base):
    """Replay level relative to the baseline on an event-time grid: 24 points over the 2 min before, 20 points
    inside (fraction of the read), 33 points over the 165 s after."""
    g = np.r_[s - 120 + 5 * np.arange(24), s + (e - s) * np.arange(20) / 20, e + 5 * np.arange(33)]
    idx = np.clip(g.astype(int), 0, V.n - 1)
    x = V.val[idx]
    return np.log((x + C_OFF) / (base + C_OFF))


def build(vids):
    rng = np.random.default_rng(SEED)
    noseg = [v for v in vids if not v.get("sponsor")]
    by_genre = {}
    for v in noseg:
        by_genre.setdefault(v.get("genre"), []).append(v)
    ns_cache = {}
    rows, prof = [], {"real": [], "placebo_within": [], "placebo_noseg": []}
    n_total, n_short, reasons = 0, 0, {}
    for v in vids:
        rd = D.reads(v)
        if not rd:
            continue
        V = Video(v)
        for k, (s, e) in enumerate(rd):
            n_total += 1
            if e - s < max(20.0, 2 * V.bw):
                n_short += 1
                continue
            own = next((j for j, (a, b) in enumerate(V.sb) if a <= s + 1e-6 and b >= e - 1e-6), None)
            w = V.window(s, e, own)
            if isinstance(w, str):
                # extended sample: one-sided baseline (pre-roll reads lack a pre window, end-roll reads a post window)
                w1 = next((x for x in (V.window(s, e, own, "post"), V.window(s, e, own, "pre")) if not isinstance(x, str)), None)
                reasons[w] = reasons.get(w, 0) + 1
                if w1 is None:
                    continue
                reasons["  ... kept in the extended sample with a one-sided baseline"] = \
                    reasons.get("  ... kept in the extended sample with a one-sided baseline", 0) + 1
                w = w1
            side = w["baseline_sides"]
            rid = f"{v['id']}#{k}"
            w.update(kind="real", real_id=rid, ordinal=k + 1)
            rows.append(w); prof["real"].append((side, profile(V, s, e, w["base"])))
            L = e - s
            got, tries = 0, 0
            while got < N_PLACEBO and tries < 300:
                tries += 1
                ps = rng.uniform(V.bw, V.D - L)
                if not V.free_for_placebo(ps, ps + L):
                    continue
                wp = V.window(ps, ps + L, side=side)
                if isinstance(wp, str):
                    continue
                wp.update(kind="placebo_within", real_id=rid, ordinal=np.nan)
                rows.append(wp); prof["placebo_within"].append((side, profile(V, ps, ps + L, wp["base"])))
                got += 1
            pool = by_genre.get(v.get("genre")) or noseg
            for _ in range(30):
                u = pool[rng.integers(len(pool))]
                if u["id"] not in ns_cache:
                    ns_cache[u["id"]] = Video(u)
                U = ns_cache[u["id"]]
                ps = (s / V.D) * U.D
                if ps + L > U.D:
                    continue
                wp = U.window(ps, ps + L, side=side)
                if isinstance(wp, str):
                    continue
                wp.update(kind="placebo_noseg", real_id=rid, ordinal=np.nan)
                rows.append(wp); prof["placebo_noseg"].append((side, profile(U, ps, ps + L, wp["base"])))
                break
    df = pd.DataFrame(rows)
    pr = []
    grid = np.r_[np.linspace(-120, -5, 24), np.arange(20) / 20, 1 + 5 * np.arange(33) / 165]
    for k, P in prof.items():
        P = np.array([x for sd, x in P if sd == "both"])          # primary sample (two-sided baseline) only
        pr.append(pd.DataFrame(dict(kind=k, x=grid, x_part=["before"] * 24 + ["inside"] * 20 + ["after"] * 33,
                                    mean=np.nanmean(P, 0), median=np.nanmedian(P, 0), n=len(P))))
    return df, pd.concat(pr), dict(n_total=n_total, n_short=n_short, **{f"excluded: {k}": v for k, v in reasons.items()})


# ---------------------------------------------------------------- OLS with absorbed fixed effects, CR1 cluster SEs
def ols_fe(y, X, fe, cluster, names):
    y = np.asarray(y, float); X = np.asarray(X, float)
    if fe is not None:
        f = pd.Series(fe).astype("category").cat.codes.to_numpy()
        def dm(a):
            a = np.atleast_2d(a.T).T
            s = np.zeros((f.max() + 1, a.shape[1])); np.add.at(s, f, a)
            cnt = np.bincount(f)[:, None]
            return a - (s / cnt)[f]
        y, X = dm(y)[:, 0], dm(X)
        kfe = f.max() + 1
    else:
        X = np.column_stack([np.ones(len(y)), X]); names = ["const"] + list(names); kfe = 0
    keep = X.std(0) > 1e-12
    X, names = X[:, keep], [n for n, k in zip(names, keep) if k]
    XtX = X.T @ X
    Bi = np.linalg.pinv(XtX)
    b = Bi @ X.T @ y
    u = y - X @ b
    g = pd.Series(cluster).astype("category").cat.codes.to_numpy(); G = g.max() + 1
    S = np.zeros((G, X.shape[1])); np.add.at(S, g, X * u[:, None])
    N, K = X.shape
    adj = G / (G - 1) * (N - 1) / max(1, N - K - kfe)
    V = adj * Bi @ (S.T @ S) @ Bi
    se = np.sqrt(np.clip(np.diag(V), 0, None))
    return pd.DataFrame(dict(term=names, coef=b, se_cluster=se, ci_lo=b - 1.96 * se, ci_hi=b + 1.96 * se,
                             t=b / se, n_obs=N, n_clusters=G))


COV = ["pos_frac", "minutes", "log_len", "chap5", "stchap5", "pre_level", "pre_slope", "post_level", "recent",
       "no_prev", "n_prev", "log_dur", "log_views", "log_subs"]
MECH = {"pos_frac": "rho (avoidance falls with position -> dip coef > 0)",
        "recent": "phi (avoidance rises after a recent read -> dip coef < 0)",
        "chap5": "eta (avoidance lower at a chapter boundary -> dip coef > 0)",
        "post_level": "alpha (cliffhanger -> dip coef > 0) [MECHANICAL: post_level is part of the dip baseline]",
        "log_post": "alpha (cliffhanger: strong content next -> less skipping -> coef > 0)",
        "real_x_log_post": "alpha, placebo-controlled (real minus placebo post-level elasticity; > 0 = cliffhanger)"}


def fits(df):
    out = []
    df = df.copy()
    df["subs_missing"] = df.log_subs.isna().astype(float)          # channel not matched in channels.csv
    df["log_subs"] = df.log_subs.fillna(df.log_subs.median())
    real = df[(df.kind == "real") & (df.baseline_sides == "both")].dropna(subset=COV + ["dip"]).copy()
    for c in ("chap5", "stchap5"):
        real[c] = real[c].astype(float)
    for y in ("dip", "spike"):
        # (1) real reads, channel fixed effects (channel-level covariates drop out)
        r = ols_fe(real[y], real[COV], real.channel, real.channel, COV)
        out.append(r.assign(outcome=y, spec="real reads; channel FE", n_videos=real.video.nunique(),
                            n_channels=real.channel.nunique()))
        # (2) real reads, no FE: genre dummies + channel-level covariates, clustered by channel
        G = pd.get_dummies(real.genre, prefix="genre", drop_first=True, dtype=float)
        Xg = pd.concat([real[COV + ["subs_missing"]], G], axis=1)
        r = ols_fe(real[y], Xg, None, real.channel, list(Xg.columns))
        out.append(r.assign(outcome=y, spec="real reads; genre dummies, no FE", n_videos=real.video.nunique(),
                            n_channels=real.channel.nunique()))
        # (3) stacked real + within-video placebos, video FE; real x covariate interactions = placebo-controlled effects
        st = df[df.kind.isin(["real", "placebo_within"])].dropna(subset=COV + [y]).copy()
        st = st[st.real_id.isin(real.real_id)]
        for c in ("chap5", "stchap5"):
            st[c] = st[c].astype(float)
        within = [c for c in COV if c not in ("log_dur", "log_views", "log_subs")]
        isr = (st.kind == "real").to_numpy(float)
        X = np.column_stack([st[within].to_numpy(float), isr] + [isr * st[c].to_numpy(float) for c in within])
        names = within + ["real"] + [f"real_x_{c}" for c in within]
        r = ols_fe(st[y], X, st.video, st.channel, names)
        out.append(r.assign(outcome=y, spec="real + within-video placebos; video FE; real x covariate",
                            n_videos=st.video.nunique(), n_channels=st.channel.nunique()))
    # (4) alpha without shared terms: the dip's baseline contains post_level, so (1)-(3) relate post_level to the
    # outcome mechanically. Here y = log(core level inside the read + c) (only bins fully inside the read), with
    # log(pre + c), log(post + c) and log(video level + c) as separate regressors; real reads only, channel FE.
    rc = real.dropna(subset=["inside_core"]).copy()
    lg = lambda x: np.log(x + C_OFF)
    rc["y_core"] = lg(rc.inside_core); rc["log_pre"] = lg(rc.pre_level); rc["log_post"] = lg(rc.post_level)
    rc["log_video_level"] = lg(rc.video_level)
    cov4 = ["log_post", "log_pre", "log_video_level", "pos_frac", "minutes", "log_len", "chap5", "stchap5", "recent",
            "no_prev", "n_prev", "log_dur", "log_views"]
    r = ols_fe(rc.y_core, rc[cov4], rc.channel, rc.channel, cov4)
    out.append(r.assign(outcome="log core level inside read", spec="real reads; channel FE; separate pre/post levels",
                        n_videos=rc.video.nunique(), n_channels=rc.channel.nunique()))
    # (5) placebo control for (4) (round-2 verification): the inside level of ANY window co-moves with the level
    # after it (autocorrelation of the replay curve), so (4) alone is not placebo-controlled. (5a) the same
    # regression on the within-video placebos of the reads in (4); (5b) stacked real + placebos, video FE,
    # real x covariate: real_x_log_post is the real-minus-placebo difference in the post-level elasticity.
    pc = df[(df.kind == "placebo_within") & df.real_id.isin(rc.real_id)].copy()
    pc = pc.dropna(subset=["inside_core", "pre_level", "post_level", "video_level"])
    for c in ("chap5", "stchap5"):
        pc[c] = pc[c].astype(float)
    pc["y_core"] = lg(pc.inside_core); pc["log_pre"] = lg(pc.pre_level); pc["log_post"] = lg(pc.post_level)
    pc["log_video_level"] = lg(pc.video_level)
    pc = pc.dropna(subset=cov4)
    r = ols_fe(pc.y_core, pc[cov4], pc.channel, pc.channel, cov4)
    out.append(r.assign(outcome="log core level inside read", spec="within-video placebos of (4); channel FE; separate pre/post levels",
                        n_videos=pc.video.nunique(), n_channels=pc.channel.nunique()))
    st = pd.concat([rc, pc], ignore_index=True)
    w5 = ["log_post", "log_pre", "pos_frac", "minutes", "log_len", "chap5", "stchap5", "recent", "no_prev", "n_prev"]
    isr = (st.kind == "real").to_numpy(float)
    X = np.column_stack([st[w5].to_numpy(float), isr] + [isr * st[c].to_numpy(float) for c in w5])
    r = ols_fe(st.y_core, X, st.video, st.channel, w5 + ["real"] + [f"real_x_{c}" for c in w5])
    out.append(r.assign(outcome="log core level inside read",
                        spec="real + within-video placebos; video FE; real x covariate; separate pre/post levels",
                        n_videos=st.video.nunique(), n_channels=st.channel.nunique()))
    res = pd.concat(out, ignore_index=True)
    res["mechanism"] = res.term.str.replace("real_x_", "").map(MECH).fillna("")
    return res


SAMPLES = (("primary: two-sided baseline", ("both",)),
           ("extended: one- or two-sided baseline", ("both", "pre", "post")),
           ("one-sided baseline only", ("pre", "post")))


def placebo_summary(df):
    rows = []
    for samp, sides in SAMPLES:
        rows += _placebo_rows(df[df.baseline_sides.isin(sides)], samp)
    return pd.DataFrame(rows)


def _placebo_rows(df, samp):
    rows = []
    real = df[df.kind == "real"].set_index("real_id")
    for y in ("dip", "spike", "dip_c02", "dip_c10"):
        pw = df[df.kind == "placebo_within"].groupby("real_id")[y].mean()
        pn = df[df.kind == "placebo_noseg"].groupby("real_id")[y].mean()
        for name, ref in (("within-video placebo (5 per read)", pw), ("matched placebo in no-segment videos", pn)):
            j = real.index.intersection(ref.index.intersection(real.index[real[y].notna()]))
            d = pd.DataFrame(dict(channel=real.loc[j, "channel"], r=real.loc[j, y], p=ref.loc[j]))
            d["diff"] = d.r - d.p
            er, lr, hr = cboot(d, "r"); ep, lp, hp = cboot(d, "p"); ed, ld, hd = cboot(d, "diff")
            med = d.groupby("channel")["diff"].median()
            from scipy.stats import binomtest
            k, n = int((med < 0).sum()), int((med != 0).sum())
            rows.append(dict(sample=samp, outcome=y, reference=name, n_reads=len(d), n_videos=real.loc[j].video.nunique(),
                             n_channels=d.channel.nunique(), real_mean=er, real_lo=lr, real_hi=hr,
                             placebo_mean=ep, placebo_lo=lp, placebo_hi=hp, diff_mean=ed, diff_lo=ld, diff_hi=hd,
                             share_reads_real_below_placebo=(d["diff"] < 0).mean(),
                             channels_median_diff_negative=k, channels_nonzero=n,
                             sign_test_p=binomtest(k, n).pvalue))
    return rows


def main():
    vids, meta = D.load_snapshot()
    df, prof, cnt = build(vids)
    df.to_csv(D.OUT / "avoidance_segments.csv", index=False)
    prof.to_csv(D.OUT / "avoidance_profile.csv", index=False)
    ps = placebo_summary(df)
    ps["n_reads_total"] = cnt["n_total"]; ps["n_reads_too_short"] = cnt["n_short"]
    ps.to_csv(D.OUT / "placebo.csv", index=False)
    pd.DataFrame([dict(item=k, n=v) for k, v in cnt.items()]).to_csv(D.OUT / "avoidance_counts.csv", index=False)
    f = fits(df)
    f.to_csv(D.OUT / "avoidance_fits.csv", index=False)
    pd.set_option("display.width", 250)
    print(cnt, df.kind.value_counts().to_dict())
    print(ps.round(4).to_string())
    print(f[f.term.isin(list(MECH) + [f"real_x_{m}" for m in MECH] + ["real"])].round(4).to_string())


if __name__ == "__main__":
    main()
