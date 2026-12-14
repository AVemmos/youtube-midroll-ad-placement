"""ext_calib round 2, task A: descriptive facts about where creators start sponsor reads (v3 snapshot, no model).

Writes results/ext_calib/v3/{snapshot_ids.txt, data_counts.csv, placements_v3.csv, regimes.csv,
placements_summary.csv, chapter_alignment.csv}.
"""
import sys, pathlib
import numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import ext_calib_v3data as D

B_BOOT = 1000


def cboot(df, num, den=None, B=B_BOOT, seed=0):
    """Channel-cluster bootstrap of sum(num)/sum(den) (den=None: a mean). Returns (estimate, lo, hi)."""
    g = df.groupby("channel")
    n = g[num].sum().to_numpy(float)
    d = g[den].sum().to_numpy(float) if den else g.size().to_numpy(float)
    rng = np.random.default_rng(seed)
    W = rng.multinomial(len(n), np.full(len(n), 1 / len(n)), size=B)
    bs = (W @ n) / np.maximum(W @ d, 1e-12)
    return n.sum() / d.sum(), np.quantile(bs, 0.025), np.quantile(bs, 0.975)


def build_placements(vids):
    rows = []
    for v in vids:
        rd = D.reads(v)
        if not rd:
            continue
        Dur = float(v["duration"])
        sb = D.sb_segments(v)
        cmap = D.cmap_factory(sb)
        Dc = cmap(Dur)
        ch_c = D.chapter_starts(v, titled=False)
        ch_s = D.chapter_starts(v, titled=True)
        segs_all = sorted([(s["start"], s["end"], s["category"]) for s in v.get("sponsor") or []
                           if s.get("category") in D.SB_CATS])
        yr = str(v.get("upload_date") or "")[:4]
        for k, (s, e) in enumerate(rd):
            prev = [x for x in segs_all if x[1] <= s + 1e-6 and not (abs(x[0] - s) < 1e-6 and abs(x[1] - e) < 1e-6)]
            pv = max(prev, key=lambda x: x[1]) if prev else None
            cb = cmap(s)
            rows.append(dict(
                video=v["id"], channel=v["channel"], genre=v.get("genre"), source=v.get("source"),
                duration_s=Dur, views=v.get("views"), subs=v.get("subscribers"),
                upload_year=int(yr) if yr.isdigit() else np.nan,
                has_chapters=bool(ch_c), sponsor_titled_chapter=bool(ch_s), n_reads=len(rd), n_sb=len(sb),
                ordinal=k + 1, start_s=s, end_s=e, len_s=e - s, frac_raw=s / Dur, content_dur_s=Dc,
                content_before_s=cb, content_after_s=Dc - cb, frac_content=cb / Dc,
                regime="pre" if cb < D.REGIME_S else ("end" if Dc - cb < D.REGIME_S else "mid"),
                chap_start5=any(abs(c - s) <= 5 for c in ch_c), chap_end5=any(abs(c - e) <= 5 for c in ch_c),
                stchap_start5=any(abs(c - s) <= 5 for c in ch_s),
                gap_prev_s=(s - pv[1]) if pv else np.nan, prev_cat=pv[2] if pv else ""))
    df = pd.DataFrame(rows)
    df["chap_either5"] = df.chap_start5 | df.chap_end5
    return df


def regime_table(df):
    rows = []
    first = df[df.ordinal == 1].copy()

    def add(group, level, sub, unit, thr=D.REGIME_S):
        if thr != D.REGIME_S:
            reg = np.where(sub.content_before_s < thr, "pre", np.where(sub.content_after_s < thr, "end", "mid"))
        else:
            reg = sub.regime.to_numpy()
        s2 = sub.assign(**{f"is_{r}": (reg == r).astype(float) for r in ("pre", "mid", "end")})
        r = dict(group=group, level=level, unit=unit, threshold_s=thr, n_reads=len(sub),
                 n_videos=sub.video.nunique(), n_channels=sub.channel.nunique())
        for k in ("pre", "mid", "end"):
            est, lo, hi = cboot(s2, f"is_{k}")
            r.update({f"share_{k}": est, f"share_{k}_lo": lo, f"share_{k}_hi": hi})
        rows.append(r)
    for unit, sub in (("first read per video", first), ("all reads", df)):
        add("all", "all", sub, unit)
    for thr in (30.0, 120.0):
        add("all", "all", first, "first read per video", thr)
    first = first.assign(subs_tercile=pd.qcut(np.log10(first.subs.astype(float)), 3, labels=["low", "mid", "high"]),
                         dur_bin=pd.cut(first.duration_s / 60, [0, 15, 25, 61], labels=["8-15 min", "15-25 min", "25-60 min"]))
    for col in ("genre", "subs_tercile", "dur_bin"):
        for lev, sub in first.groupby(col, observed=True):
            add(col, str(lev), sub, "first read per video")
    return pd.DataFrame(rows), first


def position_table(df, first):
    rows = []
    vid = df.groupby("video").agg(channel=("channel", "first"), n_reads=("n_reads", "first")).reset_index()
    mid = first[first.regime == "mid"]

    def add(group, level, f, m, vv):
        r = dict(group=group, level=level, n_videos=len(f), n_channels=f.channel.nunique(), n_mid=len(m))
        for col, name in (("frac_content", "mean_frac_mid"), ("content_before_s", "mean_min_mid")):
            est, lo, hi = cboot(m.assign(x=m[col] / (60 if "min" in name else 1)), "x") if len(m) else (np.nan,) * 3
            r.update({name: est, f"{name}_lo": lo, f"{name}_hi": hi})
        r["median_frac_mid"] = m.frac_content.median() if len(m) else np.nan
        r["median_min_mid"] = (m.content_before_s / 60).median() if len(m) else np.nan
        r["median_frac_all_first"] = f.frac_content.median()
        est, lo, hi = cboot(vv, "n_reads")
        r.update(mean_reads_per_video=est, mean_reads_lo=lo, mean_reads_hi=hi, share_multi_read=(vv.n_reads > 1).mean())
        rows.append(r)
    add("all", "all", first, mid, vid)
    for col in ("genre", "subs_tercile", "dur_bin"):
        for lev, f in first.groupby(col, observed=True):
            add(col, str(lev), f, f[f.regime == "mid"], vid[vid.video.isin(f.video)])
    out = pd.DataFrame(rows)
    # gaps between consecutive sponsor reads (fatigue rule of the model: g_min 2 min, fatigue window 4 min)
    gaps = []
    for vid_id, sub in df[df.n_reads > 1].groupby("video"):
        sub = sub.sort_values("start_s")
        gaps += [dict(channel=sub.channel.iloc[0], gap=b - a) for a, b in zip(sub.end_s.iloc[:-1], sub.start_s.iloc[1:])]
    gp = pd.DataFrame(gaps)
    extra = []
    for name, cond in (("gap<30s (back-to-back)", gp.gap < 30), ("gap<2min", gp.gap < 120), ("gap<4min", gp.gap < 240)):
        est, lo, hi = cboot(gp.assign(x=cond.astype(float)), "x")
        extra.append(dict(group="consecutive sponsor reads", level=name, n_videos=df[df.n_reads > 1].video.nunique(),
                          n_channels=gp.channel.nunique(), share=est, share_lo=lo, share_hi=hi, n_gaps=len(gp),
                          median_gap_s=gp.gap.median()))
    return pd.concat([out, pd.DataFrame(extra)], ignore_index=True)


def chapter_alignment(df, vids, n_perm=1000, seed=1):
    """Observed share of reads with a (non-sponsor-titled) chapter start within 5 s of the read start / end,
    versus a permutation benchmark: read positions (fraction of duration, with their length) are shuffled across
    reads of the same sample, so the position distribution and every video's chapter set are kept."""
    vmap = {v["id"]: v for v in vids}
    sub = df[df.has_chapters].reset_index(drop=True)
    chaps = [np.array(D.chapter_starts(vmap[x])) for x in sub.video]
    rng = np.random.default_rng(seed)
    rows = []
    for samp, mask in (("all reads in videos with chapters", np.ones(len(sub), bool)),
                       ("videos without a sponsor-titled chapter", ~sub.sponsor_titled_chapter.to_numpy())):
        idx = np.where(mask)[0]
        s2 = sub.iloc[idx]
        ch2 = [chaps[i] for i in idx]
        dur, fr, ln = s2.duration_s.to_numpy(), s2.frac_raw.to_numpy(), s2.len_s.to_numpy()
        pm = {"start": [], "end": [], "either": []}
        for _ in range(n_perm):
            p = rng.permutation(len(idx))
            s = fr[p] * dur; e = np.minimum(s + ln[p], dur)
            a = np.array([np.any(np.abs(c - x) <= 5) for c, x in zip(ch2, s)])
            b = np.array([np.any(np.abs(c - x) <= 5) for c, x in zip(ch2, e)])
            pm["start"].append(a.mean()); pm["end"].append(b.mean()); pm["either"].append((a | b).mean())
        for k, col in (("start", "chap_start5"), ("end", "chap_end5"), ("either", "chap_either5")):
            est, lo, hi = cboot(s2.assign(x=s2[col].astype(float)), "x")
            q = np.array(pm[k])
            rows.append(dict(sample=samp, boundary=f"chapter within 5 s of read {k}", n_reads=len(s2),
                             n_videos=s2.video.nunique(), n_channels=s2.channel.nunique(), observed=est,
                             obs_lo=lo, obs_hi=hi, chance=q.mean(), chance_lo=np.quantile(q, 0.025),
                             chance_hi=np.quantile(q, 0.975), ratio_obs_to_chance=est / q.mean(), n_perm=n_perm))
    return pd.DataFrame(rows)


def main():
    D.OUT.mkdir(parents=True, exist_ok=True)
    vids, meta = D.load_snapshot()
    open(D.OUT / "snapshot_ids.txt", "w").write("\n".join(sorted(v["id"] for v in vids)) + "\n")
    df = build_placements(vids)
    df.to_csv(D.OUT / "placements_v3.csv", index=False)
    nseg = sum(1 for v in vids if v.get("sponsor"))
    counts = [dict(item="snapshot videos", n=meta["n_videos"]), dict(item="snapshot channels", n=meta["n_channels"]),
              dict(item="snapshot genres", n=meta["n_genres"]), dict(item="snapshot id sha256", n=meta["id_sha256"]),
              dict(item="videos with >=1 SponsorBlock segment (sponsor or selfpromo)", n=nseg),
              dict(item="videos with no SponsorBlock segment", n=len(vids) - nseg),
              dict(item="videos with >=1 sponsor read", n=df.video.nunique()),
              dict(item="channels with >=1 sponsor read", n=df.channel.nunique()),
              dict(item="genres with >=1 sponsor read", n=df.genre.nunique()),
              dict(item="sponsor reads", n=len(df)),
              dict(item="videos with a missing subscriber count", n=int(sum(1 for v in vids if not (v.get("subscribers") and np.isfinite(float(v["subscribers"]))))))]
    reg, first = regime_table(df)
    reg.to_csv(D.OUT / "regimes.csv", index=False)
    pos = position_table(df, first)
    pos.to_csv(D.OUT / "placements_summary.csv", index=False)
    ca = chapter_alignment(df, vids)
    ca.to_csv(D.OUT / "chapter_alignment.csv", index=False)
    pd.DataFrame(counts).to_csv(D.OUT / "data_counts.csv", index=False)
    pd.set_option("display.width", 250)
    print(pd.DataFrame(counts).to_string())
    print(reg.round(3).to_string())
    print(pos.round(3).to_string())
    print(ca.round(4).to_string())


if __name__ == "__main__":
    main()
