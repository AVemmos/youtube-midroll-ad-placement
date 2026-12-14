"""ext_calib: learn the viewer model from real sponsor placements (discrete-choice MLE), validate it, re-optimize.

    python src/ext_calib.py [data|check|fits|lr|boot|cv|heatmap|placebo|reopt|figs|all]

Writes only to results/ext_calib/ and figs/ext_calib/. Does not modify any shared file.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")       # one BLAS thread per worker process
import sys, time, json, pathlib, pickle
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy import stats
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from model import build, Params, evaluate, solve_dp, load_videos, ROOT
from experiments import budget, LAM
import ext_calib_data as DATA
import ext_calib_models as M
import ext_calib_placebo as PLACEBO

OUT = ROOT / "results" / "ext_calib"; OUT.mkdir(parents=True, exist_ok=True)
FIG = ROOT / "figs" / "ext_calib"; FIG.mkdir(parents=True, exist_ok=True)
Q0 = M.Q0
PRIMARY = ("sponsor", "content", False)
SAMPLES = {"sponsor/content": PRIMARY, "sponsor/content/interior": ("sponsor", "content", True),
           "sponsor/raw": ("sponsor", "raw", False),
           "sponsor/content_nomask": ("sponsor", "content_nomask", False), "any/content": ("any", "content", False)}
ALL_MODELS = ["uniform", "pos", "pos_re", "reduced", "struct", "struct_genre", "struct_re", "hybrid"]
LABEL = {"uniform": "Uniform over allowed slots", "pos": "Position only (spline in t/T + minutes)",
         "pos_re": "Position + channel random slope", "reduced": "Position + chapter + interest (reduced form)",
         "struct": "Structural, pooled lambda", "struct_genre": "Structural, genre lambda",
         "struct_re": "Structural, channel random lambda", "hybrid": "Position spline + structural terms"}
_CACHE = {}


def get(sample_key):
    if sample_key not in _CACHE:
        s, tl, interior = SAMPLES[sample_key]
        df, X = DATA.load(s, tl, interior)
        genres = sorted(pd.read_csv(OUT / "placements.csv").genre.unique())
        df["ch"] = df.channel.astype("category").cat.codes
        df["gi"] = df.genre.map({g: i for i, g in enumerate(genres)})
        _CACHE[sample_key] = (df, X, genres)
    return _CACHE[sample_key]


def subset(X, idx):
    out = {k: (v[idx] if isinstance(v, np.ndarray) else v) for k, v in X.items()}
    return out


def make(kind, X, genres, gi):
    m = M.Model(kind, kind, X, genres=genres)
    return m, m.prepare(X, gi)


# ---------------------------------------------------------------- closed form vs simulator
def check():
    rng = np.random.default_rng(0)
    vids = {v["id"]: v for v in load_videos(ROOT / "data" / "videos_big.jsonl")}
    rows = []
    for key in ("sponsor/content", "sponsor/raw"):
        df, X, _ = get(key)
        for i in rng.choice(len(df), 40, replace=False):
            v = vids[df.video[i]]
            if key.endswith("content"):
                v = DATA.to_content(v)[0]
            pr = dict(alpha=rng.uniform(-3, 3), eta=rng.uniform(-1, 0.9), rho=rng.uniform(-5, 0.9), beta=rng.uniform(-1, 3))
            lam = float(np.exp(rng.uniform(-2, 5)))
            inst = build(v, Params(**pr))
            Xi = subset(X, np.array([i]))
            f = M.single_ad_objective(Xi, lam, **pr)[0]
            al = np.where(inst.allowed)[0]
            sim = np.array([evaluate(inst, [t], lam)["obj"] for t in al])
            rows.append(dict(timeline=key, video=v["id"], lam=lam, **pr, max_abs_err=float(np.max(np.abs(sim - f[al]))),
                             max_abs_err_q=float(np.max(np.abs(inst.q - M.struct_parts(Xi, **pr)[3][0]))),
                             allowed_match=bool((inst.allowed == Xi["allowed"][0]).all())))
    d = pd.DataFrame(rows); d.to_csv(OUT / "closed_form_check.csv", index=False)
    print("closed form vs evaluate(): max abs error", d.max_abs_err.max(), "allowed match", d.allowed_match.all())
    assert d.max_abs_err.max() < 1e-9


# ---------------------------------------------------------------- full-sample fits
def _fit_job(args):
    key, kind = args
    df, X, genres = get(key)
    m, C = make(kind, X, genres, df.gi.to_numpy())
    ng = df.ch.max() + 1
    t0 = time.time()
    r = M.fit(m, C, df.ch.to_numpy(), ng)
    if kind == "struct":
        # extra starts: each restricted optimum (one mechanism switched off) as a starting point for the full model.
        # Guards against the full fit stopping at a worse local optimum than a nested model (seen on the raw timeline).
        for p in ("alpha", "eta", "rho", "beta"):
            rr = M.fit(m, C, df.ch.to_numpy(), ng, fixed={p: 0.0})
            r2 = M.fit(m, C, df.ch.to_numpy(), ng, x0=rr["theta"])
            if r2["ll"] > r["ll"] + 1e-6:
                r = r2
    if kind != "uniform":
        se, se_cl, cov = M.std_errors(m, r, C, df.ch.to_numpy(), ng)
    else:
        se = se_cl = np.zeros(0); cov = np.zeros((0, 0))
    extra = {}
    if kind == "struct_re":                     # channel posterior of log lambda
        L = M.video_ll(m.util(r["theta"], C), C["allowed"], C["c"])
        G = np.zeros((len(M.GH_W), ng)); np.add.at(G.T, df.ch.to_numpy(), L.T)
        lp = G + M.LOGW[:, None]; post = np.exp(lp - M.logsumexp(lp, axis=0, keepdims=True))
        p = dict(zip(m.names, r["theta"]))
        nodes = p["mu_log_lam"] + np.exp(p["log_sigma_lam"]) * M.GH_X
        mean = nodes @ post; sd = np.sqrt(np.maximum((nodes ** 2) @ post - mean ** 2, 0))
        chans = df.channel.astype("category").cat.categories
        extra["channel_post"] = pd.DataFrame(dict(channel=chans, post_mean_log_lam=mean, post_sd_log_lam=sd))
    r.pop("nll_fun", None); r.pop("grad_fun", None)
    return key, kind, m.names, r, se, se_cl, cov, time.time() - t0, extra


def fits():
    jobs = [(s, k) for s in ("sponsor/content", "any/content") for k in ALL_MODELS]
    jobs += [(s, k) for s in ("sponsor/content/interior", "sponsor/raw", "sponsor/content_nomask") for k in ("uniform", "pos", "reduced", "struct", "struct_re")]
    cost = {"struct_re": 0, "pos_re": 1, "struct_genre": 2, "hybrid": 3, "struct": 4}
    jobs.sort(key=lambda j: cost.get(j[1], 9))
    with Pool(10) as pool:
        out = pool.map(_fit_job, jobs, chunksize=1)
    rows, keep = [], {}
    for key, kind, names, r, se, se_cl, cov, el, extra in out:
        df = get(key)[0]
        n, k = len(df), r["k"]
        base = dict(sample=key, model=kind, label=LABEL[kind], n=n, channels=df.ch.nunique(), loglik=r["ll"], k=k,
                    aic=2 * k - 2 * r["ll"], bic=k * np.log(n) - 2 * r["ll"], ll_per_video=r["ll"] / n,
                    converged=r["success"], at_bound=";".join(r.get("at_bound", [])), seconds=el)
        if not names:
            rows.append(dict(base, param="", estimate=np.nan))
        for i, nm in enumerate(names):
            rows.append(dict(base, param=nm, estimate=r["theta"][i], se_hessian=se[i], se_cluster=se_cl[i]))
        keep[(key, kind)] = dict(names=names, theta=r["theta"], cov=cov, ll=r["ll"], k=k, extra=extra)
    d = pd.DataFrame(rows); d.to_csv(OUT / "fits.csv", index=False)
    pickle.dump(keep, open(OUT / "fits.pkl", "wb"))
    print(d.drop_duplicates(["sample", "model"])[["sample", "model", "n", "loglik", "k", "aic", "bic"]].to_string())
    genre_lambda(keep)


def genre_lambda(keep):
    rows = []
    for key in ("sponsor/content",):
        df, X, genres = get(key)
        f = keep[(key, "struct_genre")]
        names, th, cov = f["names"], f["theta"], f["cov"]
        it = names.index("log_tau")
        for g in genres:
            j = names.index(f"log_lam[{g}]")
            se = np.sqrt(cov[j, j])
            sub = df[df.genre == g]
            rows.append(dict(sample=key, genre=g, n_videos=len(sub), n_channels=sub.channel.nunique(),
                             lam=np.exp(th[j]), lam_lo95=np.exp(th[j] - 1.96 * se), lam_hi95=np.exp(th[j] + 1.96 * se),
                             log_lam=th[j], se_log_lam_cluster=se, lam_times_q0=np.exp(th[j]) * Q0,
                             share_first15=float((sub.frac < 0.15).mean()), share_last15=float((sub.frac >= 0.85).mean()),
                             median_frac=float(sub.frac.median())))
        p = keep[(key, "struct")]
        j = p["names"].index("log_lam"); se = np.sqrt(p["cov"][j, j])
        rows.append(dict(sample=key, genre="ALL (pooled)", n_videos=len(df), n_channels=df.ch.nunique(), lam=np.exp(p["theta"][j]),
                         lam_lo95=np.exp(p["theta"][j] - 1.96 * se), lam_hi95=np.exp(p["theta"][j] + 1.96 * se),
                         log_lam=p["theta"][j], se_log_lam_cluster=se, lam_times_q0=np.exp(p["theta"][j]) * Q0,
                         share_first15=float((df.frac < 0.15).mean()), share_last15=float((df.frac >= 0.85).mean()),
                         median_frac=float(df.frac.median())))
    pd.DataFrame(rows).to_csv(OUT / "genre_lambda.csv", index=False)
    # channel posteriors (random-effect model) vs. the report's grid-search implied lambda (results/sponsor.csv)
    cp = keep[("sponsor/content", "struct_re")]["extra"]["channel_post"]
    df = get("sponsor/content")[0]
    cnt = df.groupby("channel").agg(n_videos=("video", "size"), genre=("genre", "first"), median_frac=("frac", "median")).reset_index()
    cp = cp.merge(cnt, on="channel")
    cp["post_mean_lam"] = np.exp(cp.post_mean_log_lam)
    rep = pd.read_csv(ROOT / "results" / "sponsor.csv").groupby("channel").implied_lam_lo.median().rename("report_grid_lam_median")
    cp = cp.merge(rep, left_on="channel", right_index=True, how="left")
    cp.to_csv(OUT / "channel_lambda.csv", index=False)
    m = cp.dropna(subset=["report_grid_lam_median"])
    if len(m) > 3:
        rs = stats.spearmanr(m.post_mean_log_lam, np.log(m.report_grid_lam_median))
        print("channel lambda vs report grid search: Spearman", rs.correlation, "n", len(m))


# ---------------------------------------------------------------- likelihood-ratio tests
def _lr_job(args):
    key, kind, fixed = args
    df, X, genres = get(key)
    m, C = make(kind, X, genres, df.gi.to_numpy())
    keep = pickle.load(open(OUT / "fits.pkl", "rb"))
    x0 = keep[(key, kind)]["theta"].copy()
    for p, v in fixed.items():
        x0[m.names.index(p)] = v
    r = M.fit(m, C, df.ch.to_numpy(), df.ch.max() + 1, fixed=fixed, x0=x0)
    if kind == "struct":                     # also try the default multi-start and keep the better optimum
        r2 = M.fit(m, C, df.ch.to_numpy(), df.ch.max() + 1, fixed=fixed)
        r = r2 if r2["ll"] > r["ll"] else r
    return args, r["ll"], r["k"]


def lr():
    keep = pickle.load(open(OUT / "fits.pkl", "rb"))
    tests = []
    for key in ("sponsor/content", "sponsor/raw", "sponsor/content_nomask", "any/content", "sponsor/content/interior"):
        for kind in ("struct", "struct_re"):
            for p in ("alpha", "eta", "rho", "beta"):
                if kind == "struct_re" and key not in ("sponsor/content", "any/content") and p != "alpha":
                    continue                 # keep the expensive random-effect refits to the main samples
                tests.append((key, kind, {p: 0.0}, p))
    tests.sort(key=lambda t: t[1] != "struct_re")
    jobs = [(k, m, f) for k, m, f, _ in tests]
    with Pool(10) as pool:
        out = pool.map(_lr_job, jobs, chunksize=1)
    rows = []
    for (key, kind, fixed, p), (_, llr, kr) in zip(tests, out):
        f = keep[(key, kind)]
        j = f["names"].index(p); est = f["theta"][j]; se = np.sqrt(f["cov"][j, j])
        LR = 2 * (f["ll"] - llr)
        rows.append(dict(sample=key, model=kind, test=f"{p}=0", estimate=est, se_cluster=se, ci95_lo=est - 1.96 * se,
                         ci95_hi=est + 1.96 * se, wald_z_cluster=est / se, ll_full=f["ll"], ll_restricted=llr, df=1,
                         LR=LR, p_value=stats.chi2.sf(max(LR, 0), 1),
                         full_fit_not_global=bool(LR < -1e-3)))     # restricted beat full: full fit is a local optimum
    # nested comparisons between model families (does structure / content add beyond position?)
    for key in ("sponsor/content", "sponsor/raw", "sponsor/content_nomask", "any/content", "sponsor/content/interior"):
        for full, rest, what in (("reduced", "pos", "chapter + interest features beyond position"),
                                 ("hybrid", "pos", "structural terms beyond position"),
                                 ("struct_re", "struct", "channel heterogeneity in lambda (boundary test)")):
            if (key, full) in keep and (key, rest) in keep:
                a, b = keep[(key, full)], keep[(key, rest)]
                LR = 2 * (a["ll"] - b["ll"]); dfree = a["k"] - b["k"]
                pv = stats.chi2.sf(max(LR, 0), dfree) if "boundary" not in what else 0.5 * stats.chi2.sf(max(LR, 0), 1)
                rows.append(dict(sample=key, model=f"{full} vs {rest}", test=what, ll_full=a["ll"], ll_restricted=b["ll"],
                                 df=dfree, LR=LR, p_value=pv))
    # reduced-form coefficients (chapter, interest ahead) with cluster CIs, from the reduced model
    for key in ("sponsor/content", "sponsor/raw", "sponsor/content_nomask", "any/content", "sponsor/content/interior"):
        f = keep.get((key, "reduced"))
        if f is None:
            continue
        for p in ("chapter", "ahead_interest", "interest_now"):
            j = f["names"].index(p); est = f["theta"][j]; se = np.sqrt(f["cov"][j, j])
            rows.append(dict(sample=key, model="reduced", test=f"coef {p}", estimate=est, se_cluster=se,
                             ci95_lo=est - 1.96 * se, ci95_hi=est + 1.96 * se, wald_z_cluster=est / se,
                             p_value=2 * stats.norm.sf(abs(est / se))))
    d = pd.DataFrame(rows); d.to_csv(OUT / "lr_tests.csv", index=False)
    print(d[["sample", "model", "test", "estimate", "ci95_lo", "ci95_hi", "LR", "p_value"]].to_string())


# ---------------------------------------------------------------- cluster bootstrap over channels
def _boot_job(args):
    key, kind, b, x0 = args
    df, X, genres = get(key)
    rng = np.random.default_rng(1000 + b)
    chans = np.arange(df.ch.max() + 1)
    draw = rng.choice(chans, len(chans), replace=True)
    idx = np.concatenate([np.where(df.ch.to_numpy() == c)[0] for c in draw])
    newg = np.concatenate([np.full((df.ch.to_numpy() == c).sum(), i) for i, c in enumerate(draw)])
    Xb = subset(X, idx)
    m, C = make(kind, Xb, genres, df.gi.to_numpy()[idx])
    r = M.fit(m, C, newg, len(draw), x0=x0)
    return dict(sample=key, model=kind, rep=b, ll=r["ll"], **dict(zip(m.names, r["theta"])))


def boot(B_struct=200, B_re=40):
    keep = pickle.load(open(OUT / "fits.pkl", "rb"))
    jobs = [("sponsor/content", "struct", b, keep[("sponsor/content", "struct")]["theta"]) for b in range(B_struct)]
    jobs += [("sponsor/content", "struct_re", b, keep[("sponsor/content", "struct_re")]["theta"]) for b in range(B_re)]
    with Pool(10) as pool:
        out = pool.map(_boot_job, jobs, chunksize=2)
    d = pd.DataFrame(out); d.to_csv(OUT / "bootstrap.csv", index=False)
    summ = []
    for (key, kind), g in d.groupby(["sample", "model"]):
        f = keep[(key, kind)]
        for p in ("alpha", "eta", "rho", "beta", "log_lam", "mu_log_lam", "log_tau", "log_sigma_lam"):
            if p in g:
                summ.append(dict(sample=key, model=kind, param=p, estimate=f["theta"][f["names"].index(p)], B=len(g),
                                 boot_sd=g[p].std(), ci95_lo=g[p].quantile(0.025), ci95_hi=g[p].quantile(0.975),
                                 share_positive=(g[p] > 0).mean()))
    s = pd.DataFrame(summ); s.to_csv(OUT / "bootstrap_summary.csv", index=False)
    print(s.to_string())


# ---------------------------------------------------------------- cross-validation
def metrics(P, c, dt, rng):
    N, T = P.shape
    pc = P[np.arange(N), c]
    mode = P.argmax(1)
    top5 = np.argsort(-P, axis=1)[:, :5]
    cdf_below = np.array([P[i, :c[i]].sum() for i in range(N)])
    pit = cdf_below + rng.uniform(size=N) * pc
    return dict(ll=np.log(np.maximum(pc, 1e-300)), top1=mode == c, top5=(top5 == c[:, None]).any(1),
                mae_min=np.abs(mode - c) * dt / 60, pit=pit)


def _cv_job(args):
    key, scheme, fold, nfold = args
    df, X, genres = get(key)
    rng = np.random.default_rng(0)
    if scheme == "channel":
        chans = rng.permutation(df.ch.max() + 1)
        test_ch = chans[fold::nfold]
        test = df.ch.isin(test_ch).to_numpy()
    else:
        perm = np.random.default_rng(1).permutation(len(df))
        test = np.zeros(len(df), bool); test[perm[fold::nfold]] = True
    tr, te = np.where(~test)[0], np.where(test)[0]
    Xtr, Xte = subset(X, tr), subset(X, te)
    gtr, gte = df.ch.to_numpy()[tr], df.ch.to_numpy()[te]
    ng = df.ch.max() + 1
    rows, preds = [], {}
    for kind in ALL_MODELS:
        m, Ctr = make(kind, Xtr, genres, df.gi.to_numpy()[tr])
        _, Cte = make(kind, Xte, genres, df.gi.to_numpy()[te])
        # round-2 fix: same multi-start as the full fit (no warm start at the full-sample estimate, which has seen the test fold)
        r = M.fit(m, Ctr, gtr, ng)
        if m.is_re and scheme == "video":
            P = M.predict(m, r["theta"], Cte, gte, Ctr, gtr, ng)
        else:
            P = M.predict(m, r["theta"], Cte)
        met = metrics(P, Xte["c"], Xte["dt"], np.random.default_rng(fold))
        rows.append(dict(sample=key, scheme=scheme, fold=fold, model=kind, label=LABEL[kind], n_train=len(tr), n_test=len(te),
                         train_ll_per_video=r["ll"] / len(tr), test_ll_per_video=met["ll"].mean(),
                         top1=met["top1"].mean(), top5=met["top5"].mean(), mae_mode_min=met["mae_min"].mean(),
                         median_ae_mode_min=np.median(met["mae_min"]),
                         pit_ks=stats.kstest(met["pit"], "uniform").statistic,
                         pit_hist=",".join(str(x) for x in np.histogram(met["pit"], bins=10, range=(0, 1))[0])))
        preds[kind] = (te, P.astype(np.float32), met["pit"])
    return rows, (key, scheme, fold, preds)


def cv(nfold=5):
    jobs = [(k, s, f, nfold) for k, s in (("sponsor/content", "channel"), ("sponsor/content", "video"), ("any/content", "channel"))
            for f in range(nfold)]
    with Pool(10) as pool:
        out = pool.map(_cv_job, jobs, chunksize=1)
    rows = [r for rs, _ in out for r in rs]
    d = pd.DataFrame(rows); d.to_csv(OUT / "cv.csv", index=False)
    # held-out predictions for the primary sample (for the calibration figure)
    store = {}
    for _, (key, scheme, fold, preds) in out:
        for kind, (te, P, pit) in preds.items():
            store.setdefault((key, scheme, kind), []).append((te, P, pit))
    agg = {}
    for (key, scheme, kind), lst in store.items():
        n = len(get(key)[0])
        P = np.zeros((n, 100), np.float32); pit = np.zeros(n)
        for te, Pp, pp in lst:
            P[te] = Pp; pit[te] = pp
        agg[f"{key}|{scheme}|{kind}|P"] = P; agg[f"{key}|{scheme}|{kind}|pit"] = pit
    np.savez_compressed(OUT / "cv_predictions.npz", **agg)
    s = (d.groupby(["sample", "scheme", "model"])[["test_ll_per_video", "top1", "top5", "mae_mode_min", "pit_ks"]]
         .agg(["mean", "std"]))
    s.columns = ["_".join(c) for c in s.columns]
    s = s.reset_index()
    # pooled PIT KS over all held-out videos
    s["pit_ks_pooled"] = [stats.kstest(agg[f"{r.sample}|{r.scheme}|{r.model}|pit"], "uniform").statistic for r in s.itertuples()]
    s.to_csv(OUT / "cv_summary.csv", index=False)
    print(s.to_string())


# ---------------------------------------------------------------- descriptive: replay heatmap around sponsor reads
def heatmap():
    vids = load_videos(ROOT / "data" / "videos_big.jsonl")
    rows, prof = [], []
    W = 120
    for v in vids:
        segs = sorted([s for s in v.get("sponsor") or [] if s.get("category") == "sponsor"], key=lambda s: s["start"])
        if not segs:
            continue
        s, e = segs[0]["start"], segs[0]["end"]
        D = float(v["duration"])
        if s < W + 30 or e > D - W or e - s < 10:        # need full 2-min windows (and skip the opening spike)
            continue
        hm = np.array(v["heatmap"], float)
        sec = np.arange(int(D)) + 0.5
        val = hm[np.clip(np.searchsorted(hm[:, 1], sec, side="right"), 0, len(hm) - 1), 2]
        mean = lambda a, b: float(val[(sec >= a) & (sec < b)].mean())
        others = [x for x in segs[1:] if x["start"] < e + W and x["end"] > s - W]
        rows.append(dict(video=v["id"], channel=v["channel"], genre=v.get("genre"), read_len_s=e - s,
                         before_2m=mean(s - W, s), before_1m=mean(s - 60, s), inside=mean(s, e), after_30s=mean(e, e + 30),
                         after_1m=mean(e, e + 60), after_2m=mean(e, e + W), video_mean=float(val.mean()),
                         other_read_nearby=bool(others)))
        rel_b = np.interp(np.linspace(s - W, s, 25, endpoint=False), sec, val)
        rel_i = np.interp(np.linspace(s, e, 20, endpoint=False), sec, val)
        rel_a = np.interp(np.linspace(e, e + W, 25), sec, val)
        prof.append(np.concatenate([rel_b, rel_i, rel_a]) - val.mean())
    d = pd.DataFrame(rows)
    d["dip_vs_before"] = d.before_2m - d.inside
    d["jump_after_vs_inside"] = d.after_30s - d.inside
    d.to_csv(OUT / "heatmap_sponsor_videos.csv", index=False)
    # Round-2 fix: no video-level Wilcoxon (videos are clustered in channels) and no Spearman of
    # (before_2m - inside) vs (after_1m - before_2m), which is mechanical (before_2m on both sides).
    # Channel-level tests: sign test on channel medians, and a channel-cluster bootstrap of the mean difference.
    def chan_tests(diff):
        med = diff.groupby(d.channel).median()
        k, n = int((med > 0).sum()), int((med != 0).sum())
        ch = d.channel.unique(); rng = np.random.default_rng(0)
        grp = {c: diff[d.channel == c].to_numpy() for c in ch}
        bs = [np.concatenate([grp[c] for c in rng.choice(ch, len(ch))]).mean() for _ in range(1000)]
        return k, n, stats.binomtest(k, n).pvalue, np.quantile(bs, 0.025), np.quantile(bs, 0.975)
    k1, n1, p1, lo1, hi1 = chan_tests(d.before_2m - d.inside)
    k2, n2, p2, lo2, hi2 = chan_tests(d.after_2m - d.inside)
    rho_ok = stats.spearmanr(d.before_2m - d.inside, d.after_1m)
    summ = [dict(stat="videos (first sponsor read with full 2-min windows; interior reads only, a selected subset)", value=len(d)),
            dict(stat="channels", value=d.channel.nunique()),
            dict(stat="median replay level 2 min before (0-1 scale)", value=d.before_2m.median()),
            dict(stat="median replay level inside read", value=d.inside.median()),
            dict(stat="median replay level first 30 s after read", value=d.after_30s.median()),
            dict(stat="median replay level 2 min after", value=d.after_2m.median()),
            dict(stat="median video mean level", value=d.video_mean.median()),
            dict(stat="share of videos inside < before_2m", value=(d.inside < d.before_2m).mean()),
            dict(stat="share of videos inside < after_2m", value=(d.inside < d.after_2m).mean()),
            dict(stat="share of videos after_30s > inside", value=(d.after_30s > d.inside).mean()),
            dict(stat="channels with median(before_2m - inside) > 0", value=k1),
            dict(stat="channels with nonzero median (before)", value=n1),
            dict(stat="sign test p on channel medians (before_2m - inside)", value=p1),
            dict(stat="cluster-bootstrap 95% CI lo, mean(before_2m - inside)", value=lo1),
            dict(stat="cluster-bootstrap 95% CI hi, mean(before_2m - inside)", value=hi1),
            dict(stat="channels with median(after_2m - inside) > 0", value=k2),
            dict(stat="channels with nonzero median (after)", value=n2),
            dict(stat="sign test p on channel medians (after_2m - inside)", value=p2),
            dict(stat="cluster-bootstrap 95% CI lo, mean(after_2m - inside)", value=lo2),
            dict(stat="cluster-bootstrap 95% CI hi, mean(after_2m - inside)", value=hi2),
            dict(stat="Spearman(dip vs before, level 1 min after) [descriptive, video-level]", value=rho_ok.correlation),
            dict(stat="Spearman p [assumes independent videos; descriptive only]", value=rho_ok.pvalue)]
    s = pd.DataFrame(summ); s.to_csv(OUT / "heatmap_sponsor.csv", index=False)
    P = np.array(prof)
    pd.DataFrame(dict(pos=np.r_[np.linspace(-1, 0, 25, endpoint=False), np.linspace(0, 1, 20, endpoint=False), 1 + np.linspace(0, 1, 25)],
                      mean=P.mean(0), q25=np.quantile(P, 0.25, 0), median=np.median(P, 0), q75=np.quantile(P, 0.75, 0))
                 ).to_csv(OUT / "heatmap_sponsor_profile.csv", index=False)
    print(s.to_string())


# ---------------------------------------------------------------- re-optimization on the 168 videos
def reopt():
    keep = pickle.load(open(OUT / "fits.pkl", "rb"))
    big = {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / "data" / "videos_big.jsonl")}
    pp = dict(zip(keep[("sponsor/content", "struct")]["names"], keep[("sponsor/content", "struct")]["theta"]))
    gp = dict(zip(keep[("sponsor/content", "struct_genre")]["names"], keep[("sponsor/content", "struct_genre")]["theta"]))
    rp = dict(zip(keep[("sponsor/content", "struct_re")]["names"], keep[("sponsor/content", "struct_re")]["theta"]))
    cpost = keep[("sponsor/content", "struct_re")]["extra"]["channel_post"].set_index("channel").post_mean_log_lam
    mech = lambda p: dict(alpha=p["alpha"], eta=p["eta"], rho=p["rho"], beta=p["beta"])
    rows = []
    for v in load_videos():
        genre = big[v["id"]].get("genre")
        nom = build(v, Params()); K = budget(nom)
        scen = {"pooled": (mech(pp), np.exp(pp["log_lam"])),
                "genre": (mech(gp), np.exp(gp[f"log_lam[{genre}]"])),
                "channel_RE": (mech(rp), np.exp(cpost.get(v["channel"], rp["mu_log_lam"])))}
        p_nom, _ = solve_dp(nom, K, LAM)
        e_nom_nom = evaluate(nom, p_nom, LAM)["obj"]
        ch = set(nom.chapters)
        at_ch = lambda ads: (np.mean([any(abs(a - c) <= 1 for c in ch) for a in ads]) if (ads and ch) else np.nan)
        base = dict(video=v["id"], channel=v["channel"], genre=genre, minutes=nom.duration / 60, K=K, has_chapters=bool(ch),
                    nominal_n_ads=len(p_nom), nominal_mean_frac=np.mean(p_nom) / nom.T if p_nom else np.nan,
                    nominal_first_frac=min(p_nom) / nom.T if p_nom else np.nan, nominal_at_chapter=at_ch(p_nom),
                    nominal_ads=" ".join(map(str, p_nom)))
        for name, (mp, lam) in scen.items():
            fi = build(v, Params(**mp))
            p_fit, _ = solve_dp(fi, K, lam)
            ff = evaluate(fi, p_fit, lam)["obj"]; fn = evaluate(fi, p_nom, lam)["obj"]
            none_f = evaluate(fi, [], lam)["obj"]
            nf = evaluate(nom, p_fit, LAM)["obj"]
            rows.append(dict(base, scenario=name, lam_fit=lam, fitted_n_ads=len(p_fit),
                             fitted_mean_frac=np.mean(p_fit) / nom.T if p_fit else np.nan,
                             fitted_first_frac=min(p_fit) / nom.T if p_fit else np.nan, fitted_at_chapter=at_ch(p_fit),
                             fitted_ads=" ".join(map(str, p_fit)), same_plan=p_fit == p_nom,
                             loss_pct_nominal_plan_under_fitted=100 * (1 - fn / ff),
                             gain_share_lost_nominal_plan_under_fitted=100 * (ff - fn) / max(1e-12, ff - none_f),
                             loss_pct_fitted_plan_under_nominal=100 * (1 - nf / e_nom_nom),
                             fitted_impressions=evaluate(fi, p_fit, lam)["impressions"],
                             fitted_watch=evaluate(fi, p_fit, lam)["watch"]))
    d = pd.DataFrame(rows); d.to_csv(OUT / "reopt.csv", index=False)
    s = d.groupby("scenario").agg(videos=("video", "size"), lam_median=("lam_fit", "median"), lam_min=("lam_fit", "min"),
                                  lam_max=("lam_fit", "max"), nominal_ads=("nominal_n_ads", "mean"), fitted_ads=("fitted_n_ads", "mean"),
                                  share_zero_ads=("fitted_n_ads", lambda x: (x == 0).mean()),
                                  nominal_mean_frac=("nominal_mean_frac", "mean"), fitted_mean_frac=("fitted_mean_frac", "mean"),
                                  nominal_first_frac=("nominal_first_frac", "median"), fitted_first_frac=("fitted_first_frac", "median"),
                                  nominal_at_chapter=("nominal_at_chapter", "mean"), fitted_at_chapter=("fitted_at_chapter", "mean"),
                                  same_plan=("same_plan", "mean"),
                                  loss_nominal_under_fitted_mean=("loss_pct_nominal_plan_under_fitted", "mean"),
                                  loss_nominal_under_fitted_median=("loss_pct_nominal_plan_under_fitted", "median"),
                                  gainshare_lost_nominal_under_fitted_median=("gain_share_lost_nominal_plan_under_fitted", "median"),
                                  loss_fitted_under_nominal_mean=("loss_pct_fitted_plan_under_nominal", "mean"),
                                  loss_fitted_under_nominal_median=("loss_pct_fitted_plan_under_nominal", "median")).reset_index()
    s.to_csv(OUT / "reopt_summary.csv", index=False)
    print(s.T.to_string())


# ---------------------------------------------------------------- figures
def figs():
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#888888",
                         "axes.labelcolor": "#191919", "xtick.color": "#666666", "ytick.color": "#666666"})
    C1, C2, C3, GRAY = "#257de0", "#f47230", "#00b894", "#b5b5b5"
    df = get("sponsor/content")[0]
    z = np.load(OUT / "cv_predictions.npz")
    # Fig 1: observed vs held-out predicted placement distribution (channel folds) + PIT
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw=dict(width_ratios=[1.7, 1]))
    bins = np.arange(0, 101, 4)
    obs = np.histogram(df.c, bins=bins)[0] / len(df)
    ax[0].bar(bins[:-1] / 100 + 0.02, obs, width=0.037, color=GRAY, label="Observed sponsor reads")
    for kind, col in (("pos", C1), ("struct", C2), ("struct_re", C3)):
        P = z[f"sponsor/content|channel|{kind}|P"]
        pr = np.add.reduceat(P.mean(0), bins[:-1])
        ax[0].plot(bins[:-1] / 100 + 0.02, pr, color=col, lw=2, marker="o", ms=4, label=LABEL[kind])
    ax[0].set_xlabel("Position of first sponsor read in content time (t/T)"); ax[0].set_ylabel("Share of videos")
    ax[0].set_title("Held-out (new channels) predicted vs observed", fontsize=10, loc="left")
    ax[0].legend(frameon=False, fontsize=8)
    for kind, col in (("pos", C1), ("struct", C2), ("struct_re", C3)):
        pit = z[f"sponsor/content|channel|{kind}|pit"]
        h = np.histogram(pit, bins=10, range=(0, 1))[0] / len(pit) * 10
        ax[1].step(np.r_[np.linspace(0, 1, 11)], np.r_[h, h[-1]], where="post", color=col, lw=2)
    ax[1].axhline(1, color="#666666", lw=1, ls="--")
    ax[1].set_xlabel("PIT value"); ax[1].set_ylabel("Density (1 = calibrated)")
    ax[1].set_title("Calibration (randomized PIT)", fontsize=10, loc="left")
    fig.tight_layout(); fig.savefig(FIG / "fig1_placement_fit.png", dpi=180); plt.close(fig)

    # Fig 2: implied lambda by genre
    g = pd.read_csv(OUT / "genre_lambda.csv")
    pooled = g[g.genre.str.startswith("ALL")].iloc[0]
    g = g[~g.genre.str.startswith("ALL")].sort_values("lam")
    fig, ax = plt.subplots(figsize=(7, 4.6))
    y = np.arange(len(g))
    ax.errorbar(g.lam, y, xerr=[g.lam - g.lam_lo95, g.lam_hi95 - g.lam], fmt="o", color=C1, ecolor=C1, ms=6, lw=1.5, capsize=0)
    ax.axvline(pooled.lam, color="#666666", ls="--", lw=1); ax.text(pooled.lam, len(g) - 0.4, f" pooled {pooled.lam:.1f}", color="#666666", fontsize=8)
    ax.axvline(LAM, color=C2, ls=":", lw=1.5); ax.text(LAM, -0.9, f" report default {LAM:g}", color="#191919", fontsize=8)
    ax.set_yticks(y); ax.set_yticklabels([f"{a} (n={n})" for a, n in zip(g.genre, g.n_videos)])
    ax.set_xscale("log"); ax.set_xlabel("Implied value of a full view, λ (ad impressions; q0 = 0.05) — 95% channel-clustered CI")
    ax.set_title(f"Implied λ by genre from {int(pooled.n_videos):,} sponsor placements (structural logit)", fontsize=10, loc="left")
    fig.tight_layout(); fig.savefig(FIG / "fig2_genre_lambda.png", dpi=180); plt.close(fig)

    # Fig 3: held-out log-likelihood by model
    cvd = pd.read_csv(OUT / "cv.csv")
    order = ["uniform", "pos", "struct", "struct_genre", "hybrid", "pos_re", "struct_re", "reduced"]
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
    for ax, smp in zip(axs, ("sponsor/content", "any/content")):
        for j, (scheme, col) in enumerate((("channel", C1), ("video", C2))):
            sub = cvd[(cvd["sample"] == smp) & (cvd.scheme == scheme)]
            if sub.empty:
                continue
            base = sub[sub.model == "uniform"].set_index("fold").test_ll_per_video
            for i, mdl in enumerate(order):
                vals = sub[sub.model == mdl].set_index("fold").test_ll_per_video - base
                yy = i + (j - 0.5) * 0.3
                ax.plot(vals.values, np.full(len(vals), yy), "o", color=col, ms=4, alpha=0.45)
                ax.plot([vals.mean()], [yy], "|", color=col, ms=14, mew=2.5, label=f"{scheme}-held-out (mean)" if i == 0 else None)
        ax.axvline(0, color="#888888", lw=1)
        n = len(get(smp)[0])
        ax.set_title(f"{'sponsor reads' if smp.startswith('sponsor') else 'sponsor + self-promo reads'} (n={n})", fontsize=10, loc="left")
        ax.set_xlabel("Held-out log-lik per video, minus uniform (nats)")
    axs[0].set_yticks(range(len(order))); axs[0].set_yticklabels([LABEL[m] for m in order], fontsize=8)
    axs[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(FIG / "fig3_cv_loglik.png", dpi=180); plt.close(fig)

    # Fig 4: replay heatmap around sponsor reads
    pr = pd.read_csv(OUT / "heatmap_sponsor_profile.csv")
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.fill_between(pr.pos, pr.q25, pr.q75, color=C1, alpha=0.18, lw=0, label="Interquartile range")
    ax.plot(pr.pos, pr["median"], color=C1, lw=2, label="Median")
    ax.axvspan(0, 1, color=GRAY, alpha=0.25, lw=0)
    ax.axhline(0, color="#888888", lw=1)
    ax.text(0.5, ax.get_ylim()[1] * 0.85, "sponsor read\n(rescaled to its length)", ha="center", fontsize=8, color="#191919")
    ax.set_xticks([-1, -0.5, 0, 1, 1.5, 2]); ax.set_xticklabels(["-2 min", "-1 min", "start", "end", "+1 min", "+2 min"])
    ax.set_ylabel("Replay level minus video mean")
    ax.set_title("YouTube 'most replayed' level around the first sponsor read", fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout(); fig.savefig(FIG / "fig4_heatmap_sponsor.png", dpi=180); plt.close(fig)
    print("figures written to", FIG)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    steps = [("data", DATA.build_dataset), ("check", check), ("fits", fits), ("lr", lr), ("boot", boot), ("cv", cv),
             ("heatmap", heatmap), ("placebo", PLACEBO.main), ("reopt", reopt), ("figs", figs)]
    for name, f in steps:
        if what in (name, "all"):
            t0 = time.time(); f(); print(f"== {name} done in {time.time() - t0:.0f}s", flush=True)
