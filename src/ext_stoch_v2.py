"""ext_stoch round 2: realistic uncertainty sets, gain-share metrics, channel-clustered CIs, 1,000+ v3 videos.

    python src/ext_stoch_v2.py sample          # stratified sample of the frozen v3 snapshot -> results/ext_stoch/v2/sample_ids.txt
    python src/ext_stoch_v2.py gainshare       # task B: round-1 OOS table in gain-share units -> oos_gainshare*.csv
    python src/ext_stoch_v2.py run [v3|r1]     # task C/D: U1..U4 on the sample (v3) or the 168 round-1 videos (r1)
    python src/ext_stoch_v2.py bnbtime         # task A: serial B&B re-timing, 168 videos, T=100, S=50 -> bnb_timing_quiet.csv
    python src/ext_stoch_v2.py summary         # -> uncertainty_summary.csv, solver_stats_v2.csv, key tables (stdout)

Data: data/v3/snapshot_r2.jsonl only (never videos_v3.jsonl, which is still being appended to).
Gain share of plan x on draw s: (F_s(x) - F_s(no ads)) / (F_s(oracle_s) - F_s(no ads)); per video we use the ratio of
means over the 200 held-out draws. Regret in gain-share units on a draw: 1 - gain share.
"""
import sys, os, json, time, hashlib, pathlib, zlib
import numpy as np, pandas as pd
from multiprocessing import Pool

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from ext_stoch import (Scen, scenario_dp, dp_plans, eval_plan, solve, draw_params, budget, MEAN_PARAMS, LAM)  # noqa
from model import Params, build, solve_dp, even_spacing, load_videos, ROOT

OUT = ROOT / "results" / "ext_stoch" / "v2"
SNAP = ROOT / "data" / "v3" / "snapshot_r2.jsonl"
import snapshot_util; snapshot_util.ensure(SNAP)  # unpack the shipped .gz on first use
SNAP_META = ROOT / "data" / "v3" / "snapshot_r2.meta.json"
N_OOS, S_TR = 200, 50
NPROC = int(os.environ.get("STOCH_NPROC", 4))
BNB_KW = dict(node_limit=300_000, time_limit=30.0)
SETS_ALL = ("U1", "U2", "U3", "U4")
CALIB_FILES = [ROOT / "results" / "ext_calib" / "v3" / "bootstrap_params.csv", ROOT / "results" / "ext_calib" / "bootstrap.csv"]
GP_SD, GP_LEN = 0.3, 5.0
N_TARGET = 1200
PLANS = ("Nominal DP", "Mean-parameter DP", "SAA S=50", "Min-max regret S=50", "Even spacing")


# ---------------------------------------------------------------- data
def load_snapshot():
    vids = [json.loads(l) for l in open(SNAP)]
    meta = json.load(open(SNAP_META))
    h = hashlib.sha256("\n".join(sorted(v["id"] for v in vids)).encode()).hexdigest()
    assert len(vids) == meta["n_videos"] and h == meta["id_sha256"], "snapshot does not match its meta file"
    return vids


def dur_bin(sec):
    return "8-15 min" if sec < 900 else ("15-30 min" if sec < 1800 else "30-60 min")


def sample():
    OUT.mkdir(parents=True, exist_ok=True)
    vids = load_snapshot()
    df = pd.DataFrame([dict(id=v["id"], channel=v["channel"], genre=v.get("genre"), duration=v["duration"]) for v in vids])
    df["dbin"] = df.duration.map(dur_bin)
    rng = np.random.default_rng(2026)
    # proportional allocation by genre x duration bin (largest remainder), random within stratum
    sz = df.groupby(["genre", "dbin"]).size()
    raw = sz / sz.sum() * N_TARGET
    alloc = np.floor(raw).astype(int)
    rem = N_TARGET - alloc.sum()
    alloc[(raw - alloc).sort_values(ascending=False).index[:rem]] += 1
    pick = []
    for (g, b), n in alloc.items():
        ids = df[(df.genre == g) & (df.dbin == b)].id.values
        pick += list(rng.choice(ids, min(n, len(ids)), replace=False))
    s = df.set_index("id").loc[sorted(pick)].reset_index()
    h = hashlib.sha256("\n".join(sorted(s.id)).encode()).hexdigest()
    with open(OUT / "sample_ids.txt", "w") as f:
        f.write(f"# stratified sample of data/v3/snapshot_r2.jsonl (snapshot id_sha256 {json.load(open(SNAP_META))['id_sha256']})\n")
        f.write(f"# strata genre x duration bin, proportional allocation, seed 2026; n={len(s)} videos, "
                f"{s.channel.nunique()} channels, {s.genre.nunique()} genres; sha256(sorted ids joined by newline)={h}\n")
        f.write("\n".join(s.id) + "\n")
    s.to_csv(OUT / "sample_meta.csv", index=False)
    print(f"sample: {len(s)} videos, {s.channel.nunique()} channels, {s.genre.nunique()} genres, sha256 {h}")
    print(s.groupby("dbin").size().to_string())


def read_sample():
    ids = [l.strip() for l in open(OUT / "sample_ids.txt") if l.strip() and not l.startswith("#")]
    by = {v["id"]: v for v in load_snapshot()}
    return [by[i] for i in ids]


# ---------------------------------------------------------------- uncertainty sets
_CHOL = {}


def gp_noise(rng, n):
    """Smooth multiplicative noise: exp(GP), squared-exponential kernel, sd GP_SD, length GP_LEN bins."""
    if n not in _CHOL:
        i = np.arange(n)
        Kc = GP_SD ** 2 * np.exp(-0.5 * ((i[:, None] - i[None, :]) / GP_LEN) ** 2) + 1e-8 * np.eye(n)
        _CHOL[n] = np.linalg.cholesky(Kc)
    return np.exp(_CHOL[n] @ rng.standard_normal(n))


def calib_draws():
    for f in CALIB_FILES:
        if f.exists():
            d = pd.read_csv(f)
            if {"alpha", "eta", "rho", "beta"} <= set(d.columns):
                return d, f
    return None, None


def draw_set(name, rng, n, video, calib=None):
    """n scenarios from set `name`: list of (video_variant, Params)."""
    out = []
    if name == "U4":
        rows = calib.iloc[rng.integers(0, len(calib), n)]
        # creator-revealed draws of (alpha, eta, rho). beta is kept at nominal: ext_calib's beta is negative in every draw
        # and is documented there as a creator-choice artefact with no viewer meaning. q0 (only lam*q0 is identified), phi,
        # steady and early_drop (the calib fit conditions on 0.9 / 0.16) also stay at nominal.
        for r in rows.itertuples():
            out.append((video, Params(alpha=float(r.alpha), eta=float(np.clip(r.eta, 0, 0.99)),
                                      rho=float(np.clip(r.rho, 0, 0.99)))))
        return out
    for p in draw_params(rng, n):                      # U1 box, same draw order as round 1
        v = video
        if name in ("U2", "U3"):
            p.eta, p.steady, p.early_drop = rng.uniform(0, .6), rng.uniform(.5, 1.5), rng.uniform(.08, .3)
        if name == "U3":
            hm = np.array(video["heatmap"], float)
            hm[:, 2] = hm[:, 2] * gp_noise(rng, len(hm))
            v = dict(video, heatmap=hm.tolist())
        out.append((v, p))
    return out


def mean_params(name, calib=None):
    if name == "U1":
        return Params(**MEAN_PARAMS)
    if name in ("U2", "U3"):
        return Params(**MEAN_PARAMS, eta=0.3, steady=1.0, early_drop=0.19)
    m = calib[["alpha", "eta", "rho"]].mean()
    return Params(alpha=float(m.alpha), eta=float(np.clip(m.eta, 0, .99)), rho=float(np.clip(m.rho, 0, .99)))


def make_scen(video, pairs):
    return Scen(video, [p for _, p in pairs], videos=[v for v, _ in pairs])


def seed_of(vid):
    return zlib.crc32(vid.encode())


# ---------------------------------------------------------------- per-video experiment
def chapter_share(inst, plan):
    if not plan or not inst.chapters:
        return np.nan
    return float(np.mean([any(abs(a - c) <= 1 for c in inst.chapters) for a in plan]))


def video_task(args):
    video, sample_name, sets = args
    t0 = time.perf_counter()
    calib, _ = calib_draws() if "U4" in sets else (None, None)
    nom = build(video, Params()); K = budget(nom)
    base_plans = {"Nominal DP": solve_dp(nom, K, LAM)[0], "Even spacing": even_spacing(nom, K)}
    rows, stats = [], []
    meta = dict(video=video["id"], channel=video["channel"], genre=video.get("genre", video.get("category")),
                dbin=dur_bin(video["duration"]), minutes=video["duration"] / 60, sample=sample_name, K=K,
                has_chapters=bool(nom.chapters), n_chapters=len(nom.chapters))
    for si, name in enumerate(sets):
        ts = time.perf_counter()
        sd = seed_of(video["id"])
        tr = make_scen(video, draw_set(name, np.random.default_rng([21, sd, si]), S_TR, video, calib))
        oos = make_scen(video, draw_set(name, np.random.default_rng([27, sd, si]), N_OOS, video, calib))
        if name == "U3":     # heatmap noise must not change the slot grid, gaps or the allowed mask
            assert tr.g == nom.g and tr.G == nom.G and (tr.allowed == nom.allowed).all()
            assert oos.g == nom.g and oos.G == nom.G and (oos.allowed == nom.allowed).all()
        plans = dict(base_plans)
        plans["Mean-parameter DP"] = solve_dp(build(video, mean_params(name, calib)), K, LAM)[0]
        td = time.perf_counter()
        scen_plans = dp_plans(tr, K)                        # also fills the per-scenario DP cache used by the B&B
        dp_s = time.perf_counter() - td
        n_distinct = len({tuple(p) for p in scen_plans})
        for kind, pname in (("exp", "SAA S=50"), ("regret", "Min-max regret S=50")):
            r = solve(tr, K, kind, ls=False, **BNB_KW)
            plans[pname] = r["plan"]
            stats.append(dict(meta, set=name, kind=kind, nodes=r["nodes"], time_s=r["time_total"] + dp_s, bnb_s=r["time_total"],
                              dp_s=dp_s, optimal=r["optimal"],
                              gap=r["gap"], n_distinct_scen_plans=n_distinct, S=S_TR))
        Fo = scenario_dp(oos, K)[2]
        F0 = eval_plan(oos, [])
        den = Fo - F0
        ok = den > 1e-9
        rows.append(dict(meta, set=name, plan="Oracle (per draw)", E_F=Fo.mean(), E_oracle=Fo.mean(), E_noads=F0.mean(),
                         pct_oracle=100.0, gain_share=1.0, n_ads=np.nan, n_draws_used=int(ok.sum())))
        for pname, p in plans.items():
            F = eval_plan(oos, p)
            assert (F <= Fo + 1e-9).all()
            reg_pct = 100 * (1 - F / Fo)
            reg_gs = (Fo[ok] - F[ok]) / den[ok]
            rows.append(dict(meta, set=name, plan=pname, E_F=F.mean(), E_oracle=Fo.mean(), E_noads=F0.mean(),
                             pct_oracle=100 * F.mean() / Fo.mean(), gain_share=(F.mean() - F0.mean()) / (Fo.mean() - F0.mean()),
                             gain_share_draw_mean=1 - reg_gs.mean(), regret_gs_p50=np.median(reg_gs), regret_gs_p95=np.percentile(reg_gs, 95),
                             regret_gs_max=reg_gs.max(), regret_pct_mean=reg_pct.mean(), regret_pct_p95=np.percentile(reg_pct, 95),
                             regret_pct_max=reg_pct.max(), n_ads=len(p), chapter_share=chapter_share(nom, p),
                             first_pos=p[0] / nom.T if p else np.nan, plan_str=" ".join(map(str, p)), n_draws_used=int(ok.sum()),
                             same_as_saa=None))
        sa = plans["SAA S=50"]
        for r in rows[-len(plans):]:
            r["same_as_saa"] = r["plan_str"] == " ".join(map(str, sa))
        stats[-1]["set_time_s"] = stats[-2]["set_time_s"] = time.perf_counter() - ts
    return rows, stats, time.perf_counter() - t0


def run(which="v3", sets=None):
    OUT.mkdir(parents=True, exist_ok=True)
    calib, cf = calib_draws()
    suffix = "" if sets is None else "_" + "".join(sets)
    # default = U1..U3 only. U4 is always run separately (`run v3 U4`) and summarise() concatenates the _U4 file;
    # including U4 here once the calib draws exist would duplicate it in the summary (verifier fix, round 2).
    sets = sets or ["U1", "U2", "U3"]
    print("sets:", sets, "| calibrated draws:", cf, flush=True)
    if cf is not None and "U4" in sets:
        h = hashlib.sha256(open(cf, "rb").read()).hexdigest()
        (OUT / "u4_source.txt").write_text(f"{cf.relative_to(ROOT)}\nrows {len(calib)}\nsha256 {h}\n"
                                           f"means alpha {calib.alpha.mean():.4f} eta {calib.eta.mean():.4f} rho {calib.rho.mean():.4f}\n")
        print("U4 source sha256", h, flush=True)
    if which == "v3":
        vids = read_sample()
    else:
        vids = load_videos()
    tasks = [(v, which, tuple(sets)) for v in vids]
    tasks.sort(key=lambda a: -a[0]["duration"])                 # long videos (K=8) first
    rows, stats = [], []
    t0 = time.time()
    with Pool(NPROC) as pool:
        for i, (r, s, el) in enumerate(pool.imap_unordered(video_task, tasks, chunksize=1)):
            rows += r; stats += s
            if i % 50 == 0 or i == len(tasks) - 1:
                print(f"[{time.time() - t0:6.0f}s] {i + 1}/{len(tasks)} videos (last {el:.1f}s)", flush=True)
    tag = ("" if which == "v3" else "_r1") + suffix
    pd.DataFrame(rows).to_csv(OUT / f"uncertainty_sets{tag}.csv", index=False)
    pd.DataFrame(stats).to_csv(OUT / f"solver_stats_v2{tag}.csv", index=False)


# ---------------------------------------------------------------- bootstrap
def cluster_boot(df, col, B=1000, seed=0, cluster="channel"):
    """Mean of df[col] over rows (videos), 95% CI by resampling channels with replacement."""
    d = df[[cluster, col]].dropna()
    g = d.groupby(cluster)[col].agg(["sum", "count"])
    W = np.random.default_rng(seed).multinomial(len(g), np.full(len(g), 1 / len(g)), size=B)
    est = (W @ g["sum"].values) / (W @ g["count"].values)
    return d[col].mean(), np.percentile(est, 2.5), np.percentile(est, 97.5), len(d), d[cluster].nunique()


# ---------------------------------------------------------------- task B: round-1 table in gain-share units
def gs_task(vi):
    v = load_videos()[vi]
    o = pd.read_csv(ROOT / "results" / "ext_stoch" / "oos.csv")
    o = o[(o.vidx == vi) & (o.method != "Oracle (per draw)")]
    nom = build(v, Params()); K = budget(nom)
    oos = Scen(v, draw_params(np.random.default_rng([7, vi]), N_OOS))          # same held-out draws as round 1
    Fo = scenario_dp(oos, K)[2]; F0 = eval_plan(oos, []); den = Fo - F0
    rows = []
    for r in o.itertuples():
        p = [int(a) for a in r.plan.strip("[]").split(",") if a.strip()]
        F = eval_plan(oos, p)
        assert abs(F.mean() - r.oos_mean) < 1e-9 * abs(r.oos_mean), (vi, r.method)   # reproduces round 1 exactly
        reg = (Fo - F) / den
        rows.append(dict(video=v["id"], channel=v["channel"], vidx=vi, K=K, method=r.method, oos_mean=F.mean(), oracle_mean=Fo.mean(),
                         noads_mean=F0.mean(), pct_oracle=100 * F.mean() / Fo.mean(),
                         gain_share=(F.mean() - F0.mean()) / (Fo.mean() - F0.mean()),
                         regret_gs_mean=reg.mean(), regret_gs_p95=np.percentile(reg, 95), regret_gs_max=reg.max(),
                         regret_pct_mean=r.regret_mean, regret_pct_p95=r.regret_p95, regret_pct_max=r.regret_max,
                         noads_share_of_oracle=F0.mean() / Fo.mean()))
    return rows


def gainshare():
    OUT.mkdir(parents=True, exist_ok=True)
    with Pool(NPROC) as pool:
        rows = sum(pool.map(gs_task, range(len(load_videos()))), [])
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "oos_gainshare.csv", index=False)
    tab = []
    for m, g in d.groupby("method"):
        gs = cluster_boot(g, "gain_share", seed=1)
        tab.append(dict(method=m, videos=len(g), channels=g.channel.nunique(), pct_oracle=g.pct_oracle.mean(),
                        gain_share=gs[0], gain_share_lo=gs[1], gain_share_hi=gs[2], regret_gs_mean=g.regret_gs_mean.mean(),
                        regret_gs_p95_mean=g.regret_gs_p95.mean(), regret_gs_max_mean=g.regret_gs_max.mean(),
                        regret_gs_max_worst=g.regret_gs_max.max(), regret_pct_mean=g.regret_pct_mean.mean(),
                        noads_share_of_oracle=g.noads_share_of_oracle.mean()))
    tab = pd.DataFrame(tab).sort_values("gain_share", ascending=False)
    w = d.pivot(index="video", columns="method", values="gain_share")
    wp = d.pivot(index="video", columns="method", values="pct_oracle")
    ch = d.groupby("video").channel.first()
    key = []
    for name, a, b in [("VSS (SAA50 - mean-param DP)", "SAA S=50", "Mean-parameter DP"),
                       ("SAA50 - nominal DP", "SAA S=50", "Nominal DP"),
                       ("EVPI (oracle - SAA50)", None, "SAA S=50"),
                       ("PoR min-max regret S=50 (SAA50 - robust)", "SAA S=50", "Min-max regret S=50"),
                       ("PoR max-min S=50 (SAA50 - robust)", "SAA S=50", "Max-min S=50"),
                       ("SAA50 - even spacing", "SAA S=50", "Even spacing (K ads)")]:
        for unit, W, one in (("gain share, pct points", w, 1.0), ("% of E[oracle]", wp, 100.0)):
            x = (W[a] if a else one) - W[b]
            x = (100 * x if unit.startswith("gain") else x).rename("x").to_frame().join(ch)
            m, lo, hi, n, nc = cluster_boot(x, "x", seed=2)
            key.append(dict(metric=name, unit=unit, mean=m, ci_lo=lo, ci_hi=hi, videos=n, channels=nc))
    key = pd.DataFrame(key)
    tab.to_csv(OUT / "oos_gainshare_summary.csv", index=False)
    key.to_csv(OUT / "oos_gainshare_key.csv", index=False)
    print(tab.round(4).to_string()); print(key.round(4).to_string())


# ---------------------------------------------------------------- task A: B&B re-timing, serial
def bnbtime():
    rows = []
    vids = load_videos()
    for vi, v in enumerate(vids):
        nom = build(v, Params()); K = budget(nom)
        for kind in ("exp", "regret", "maxmin"):
            pl = draw_params(np.random.default_rng([11, vi, S_TR, 0]), S_TR)     # round-1 training set (S=50, rep 0)
            l0 = os.getloadavg()[0]
            t0 = time.perf_counter(); c0 = time.clock_gettime(time.CLOCK_MONOTONIC_RAW)
            tr = Scen(v, pl)                                                      # build included
            t1 = time.perf_counter()
            r = solve(tr, K, kind, ls=False)
            t2 = time.perf_counter(); c2 = time.clock_gettime(time.CLOCK_MONOTONIC_RAW)
            rows.append(dict(video=v["id"], channel=v["channel"], vidx=vi, K=K, kind=kind, S=S_TR, build_s=t1 - t0,
                             solve_s=t2 - t1, dp_plus_bnb_s=r["time_total"], bnb_only_s=r["time"], nodes=r["nodes"],
                             optimal=r["optimal"], sleep_s=(c2 - c0) - (t2 - t0), load=l0))
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "bnb_timing_quiet.csv", index=False)
    s = d.groupby("kind").agg(n=("solve_s", "size"), median_s=("solve_s", "median"), p95_s=("solve_s", lambda x: np.percentile(x, 95)),
                              max_s=("solve_s", "max"), nodes_median=("nodes", "median"), nodes_p95=("nodes", lambda x: np.percentile(x, 95)),
                              nodes_max=("nodes", "max"), optimal=("optimal", "mean"), load_median=("load", "median"),
                              max_sleep_s=("sleep_s", "max"))
    s.to_csv(OUT / "bnb_timing_quiet_summary.csv")
    print(s.to_string())


# ---------------------------------------------------------------- summary
def summarise(tag=""):
    u = pd.read_csv(OUT / f"uncertainty_sets{tag}.csv")
    st = pd.read_csv(OUT / f"solver_stats_v2{tag}.csv")
    if (OUT / f"uncertainty_sets{tag}_U4.csv").exists():          # U4 run separately once calibrated draws exist
        u = pd.concat([u, pd.read_csv(OUT / f"uncertainty_sets{tag}_U4.csv")])
        st = pd.concat([st, pd.read_csv(OUT / f"solver_stats_v2{tag}_U4.csv")])
    out = []
    for name, g in u.groupby("set", sort=True):
        nv, nc = g.video.nunique(), g.channel.nunique()
        w = g.pivot(index="video", columns="plan", values="gain_share")
        wp = g.pivot(index="video", columns="plan", values="pct_oracle")
        ch = g.groupby("video").channel.first()
        def add(metric, ser, unit):
            m, lo, hi, n, ncl = cluster_boot(ser.rename("x").to_frame().join(ch), "x", seed=3)
            out.append(dict(set=name, metric=metric, unit=unit, mean=m, ci_lo=lo, ci_hi=hi, videos=n, channels=ncl,
                            share_videos_positive=float((ser > 1e-12).mean())))
        for a, b, nm in [("SAA S=50", "Mean-parameter DP", "VSS (SAA - mean-param DP)"), ("SAA S=50", "Nominal DP", "SAA - nominal DP"),
                         (None, "SAA S=50", "EVPI (oracle - SAA)"), ("SAA S=50", "Min-max regret S=50", "PoR (SAA - min-max regret)"),
                         ("SAA S=50", "Even spacing", "SAA - even spacing")]:
            add(nm, 100 * ((w[a] if a else 1.0) - w[b]), "gain share, pct points")
            add(nm, (wp[a] if a else 100.0) - wp[b], "% of E[oracle]")
        for p in PLANS:
            h = g[g.plan == p].set_index("video")
            add(f"gain share: {p}", 100 * h.gain_share, "% of achievable gain")
            add(f"p95 regret: {p}", 100 * h.regret_gs_p95, "gain-share pct points, per-video p95 over draws")
            add(f"max regret: {p}", 100 * h.regret_gs_max, "gain-share pct points, per-video max over draws")
            add(f"chapter share: {p}", 100 * h.chapter_share, "% of ads within 1 slot of a chapter start (videos with chapters)")
            add(f"identical to SAA plan: {p}", 100 * h.same_as_saa.astype(float), "% of videos")
        add("noads share of oracle", 100 * g[g.plan == "SAA S=50"].set_index("video").eval("E_noads / E_oracle"), "% of E[oracle]")
        for kind, h in st[st.set == name].groupby("kind"):
            for col, nm in (("nodes", "B&B nodes"), ("time_s", "B&B time incl. DPs, s"), ("n_distinct_scen_plans", "distinct per-scenario DP plans (of 50)")):
                hv = h.set_index("video")[col].astype(float)
                out.append(dict(set=name, metric=f"{nm} ({kind})", unit="median / p95 / max", mean=hv.median(),
                                ci_lo=np.percentile(hv, 95), ci_hi=hv.max(), videos=len(hv), channels=h.channel.nunique()))
            out.append(dict(set=name, metric=f"B&B limit hit ({kind})", unit="count / max certified gap %", mean=int((~h.optimal).sum()),
                            ci_lo=np.nan, ci_hi=100 * h.gap.max(), videos=len(h), channels=h.channel.nunique()))
    s = pd.DataFrame(out)
    s.to_csv(OUT / f"uncertainty_summary{tag}.csv", index=False)
    return s


def extras(tag=""):
    """Per-video distribution of VSS / EVPI (gain-share pct points) and pooled worst draws -> key_numbers_v2{tag}.csv."""
    u = pd.read_csv(OUT / f"uncertainty_sets{tag}.csv")
    if (OUT / f"uncertainty_sets{tag}_U4.csv").exists():
        u = pd.concat([u, pd.read_csv(OUT / f"uncertainty_sets{tag}_U4.csv")])
    rows = []
    for name, g in u.groupby("set"):
        w = g.pivot(index="video", columns="plan", values="gain_share")
        for nm, x in (("VSS", 100 * (w["SAA S=50"] - w["Mean-parameter DP"])), ("EVPI", 100 * (1 - w["SAA S=50"])),
                      ("SAA - nominal", 100 * (w["SAA S=50"] - w["Nominal DP"]))):
            rows.append(dict(set=name, metric=nm, videos=len(x), channels=g.channel.nunique(), mean=x.mean(), median=x.median(),
                             p05=x.quantile(.05), p95=x.quantile(.95), min=x.min(), max=x.max(), share_gt_1pt=(x > 1).mean(),
                             share_lt_minus_1pt=(x < -1).mean(), share_gt_0=(x > 1e-9).mean(), share_lt_0=(x < -1e-9).mean()))
        for p in PLANS:
            h = g[g.plan == p]
            rows.append(dict(set=name, metric=f"pooled worst draw regret (gain-share pts): {p}", videos=len(h), channels=h.channel.nunique(),
                             mean=100 * h.regret_gs_max.max(), median=np.nan))
            rows.append(dict(set=name, metric=f"pooled worst draw regret (% of oracle): {p}", videos=len(h), channels=h.channel.nunique(),
                             mean=h.regret_pct_max.max(), median=np.nan))
    d = pd.DataFrame(rows)
    d.to_csv(OUT / f"key_numbers_v2{tag}.csv", index=False)
    with pd.option_context("display.width", 250):
        print(d.round(3).to_string())


def summary():
    for tag in ("", "_r1"):
        if (OUT / f"uncertainty_sets{tag}.csv").exists():
            s = summarise(tag)
            extras(tag)
            print(f"==== uncertainty_summary{tag}.csv")
            with pd.option_context("display.width", 250, "display.max_colwidth", 60):
                print(s.round(4).to_string())


if __name__ == "__main__":
    what = sys.argv[1]
    t0 = time.time()
    if what == "sample":
        sample()
    elif what == "gainshare":
        gainshare()
    elif what == "run":
        run(sys.argv[2] if len(sys.argv) > 2 else "v3", sys.argv[3].split(",") if len(sys.argv) > 3 else None)
    elif what == "bnbtime":
        bnbtime()
    elif what == "summary":
        summary()
    print(f"== {what} done in {time.time() - t0:.0f}s", flush=True)
