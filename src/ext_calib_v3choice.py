"""ext_calib round 2, task C: two-stage model of where creators start their first sponsor read (v3 snapshot).

Stage 1  multinomial logit over regimes {pre-roll, mid-video, end-roll} (content timeline, 60-s thresholds) with
         video covariates and channel effects (Gaussian prior, i.e. ridge-penalised; MAP estimate).
Stage 2  conditional logit over the interior slots t (content time in [60 s, D_c - 60 s]) for mid-video reads only.
         No choice is clamped: the alternative set is exactly the region that defines the regime.
         Structural:   u(t) = [S_t - (lam q0 / T) qtilde_t R_t] / tau,
                       qtilde_t = exp(-alpha (ahead_t - Ibar)) (1 - eta chap_t) (1 - rho t/T)
         Reduced form: position splines (t/T and minutes) + chapter + ahead - Ibar + now - Ibar.
         Feature constructions: mask / nomask / sym (see ext_calib_v3data.content_features).
Negative control: the same pipeline at a pseudo-read in videos without any SponsorBlock segment.
Inference: channel-cluster bootstrap (B = 500) is primary; Hessian and cluster-robust Wald SEs are reported;
LR statistics are descriptive only.

    python src/ext_calib_v3choice.py [build|fits|boot|cv|stage1|all]
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys, pathlib, pickle, time
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy import stats
from scipy.optimize import minimize
from scipy.special import logsumexp
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import ext_calib_v3data as D
import ext_calib_models as M

OUT = D.OUT
CACHE = OUT / "choice_arrays.pkl"
CONS = ("mask", "nomask", "sym")
LOG_Q0 = np.log(M.Q0)
NPROC = 4
B_BOOT = 500
SEED = 5


# ---------------------------------------------------------------- data
def _chap_array(times, cut, cmap, dt):
    chap = np.zeros(D.T, bool)
    for c in times:
        if any(s - 2 <= c < e - 2 for s, e in cut if e > s):
            continue
        j = int(round(cmap(c) / dt))
        if 0 < j < D.T:
            chap[j] = True
    return chap


def build():
    vids, meta = D.load_snapshot()
    rng = np.random.default_rng(SEED)
    real, rows = [], []
    for v in vids:
        rd = D.reads(v)
        if not rd:
            continue
        s1 = rd[0][0]
        cut = D.sb_segments(v)
        ch_all = D.chapter_starts(v, titled=False)
        edges = [x for seg in cut for x in seg]
        ch_ex = [c for c in ch_all if all(abs(c - x) > 5 for x in edges)]
        f = D.content_features(v, cut, ch_all, choice_raw=s1)
        Dc, p = f["Dc"], f["p"]
        regime = "pre" if p < D.REGIME_S else ("end" if Dc - p < D.REGIME_S else "mid")
        f["chap_excl5"] = _chap_array(ch_ex, cut, f["cmap"], f["dt"])
        del f["cmap"]
        rows.append(dict(video=v["id"], channel=v["channel"], genre=v.get("genre"), regime=regime, p=p, Dc=Dc,
                         frac=p / Dc, duration_s=float(v["duration"]), views=v.get("views"), subs=v.get("subscribers"),
                         has_chapters=bool(ch_all), sponsor_titled_chapter=bool(D.chapter_starts(v, titled=True)),
                         n_reads=len(rd), c=f["c"] if regime == "mid" else -1,
                         chap_at_c=bool(f["chap"][f["c"]]) if regime == "mid" else False,
                         chap_excl5_at_c=bool(f["chap_excl5"][f["c"]]) if regime == "mid" else False))
        real.append(f if regime == "mid" else None)
    df = pd.DataFrame(rows)
    # negative control: pseudo-read (zero-length cut) in videos with no SponsorBlock segment, position drawn from the
    # empirical content-time fractions of the real mid-video reads
    fr = df.frac[df.regime == "mid"].to_numpy()
    neg, nrows = [], []
    for v in vids:
        if v.get("sponsor"):
            continue
        Dur = float(v["duration"])
        lo, hi = D.REGIME_S / Dur, 1 - D.REGIME_S / Dur
        cand = fr[(fr >= lo) & (fr <= hi)]
        p = float(rng.choice(cand)) * Dur
        ch_all = D.chapter_starts(v, titled=False)
        f = D.content_features(v, [(p, p)], ch_all, choice_raw=p)
        f["chap_excl5"] = _chap_array([c for c in ch_all if abs(c - p) > 5], [(p, p)], f["cmap"], f["dt"])
        del f["cmap"]
        nrows.append(dict(video=v["id"], channel=v["channel"], genre=v.get("genre"), regime="mid", p=p, Dc=Dur,
                          frac=p / Dur, c=f["c"], chap_at_c=bool(f["chap"][f["c"]])))
        neg.append(f)
    nd = pd.DataFrame(nrows)
    pickle.dump(dict(df=df, real=real, neg=neg, nd=nd), open(CACHE, "wb"))
    print(df.regime.value_counts().to_dict(), "neg", len(nd))
    return df


_DATA = {}


def data():
    if not _DATA:
        _DATA.update(pickle.load(open(CACHE, "rb")))
    return _DATA


def arrays(sample, cons, chapvar="all"):
    """X dict for the conditional logit. sample: real | real_nospchap | neg."""
    d = data()
    if sample == "neg":
        feats, df = d["neg"], d["nd"]
    else:
        df = d["df"]
        keep = (df.regime == "mid") & ((~df.sponsor_titled_chapter) if sample == "real_nospchap" else True)
        idx = np.where(keep)[0]
        feats, df = [d["real"][i] for i in idx], df.iloc[idx]
    df = df.reset_index(drop=True)
    X = dict(I=np.stack([f[f"I_{cons}"] for f in feats]), ahead=np.stack([f[f"ahead_{cons}"] for f in feats]),
             now=np.stack([f[f"now_{cons}"] for f in feats]),
             chap=np.stack([f["chap_excl5" if chapvar == "excl5" else "chap"] for f in feats]),
             allowed=np.stack([f["allowed"] for f in feats]), m=np.stack([f["m"] for f in feats]),
             D=np.array([f["Dc"] for f in feats]), dt=np.array([f["dt"] for f in feats]),
             c=np.array([f["c"] for f in feats]))
    g = df.channel.astype("category").cat.codes.to_numpy()
    return df, X, g


def subset(X, idx):
    return {k: v[idx] for k, v in X.items()}


# ---------------------------------------------------------------- fitting helpers
def run_fit(kind, X, g, x0=None, quad=9, ret=None):
    M.set_quadrature(quad)
    M.set_retention(**(ret or dict(early_drop=0.16, steady=0.9)))
    m = M.Model(kind, kind, X)
    C = m.prepare(X)
    ng = g.max() + 1
    t0 = time.time()
    r = M.fit(m, C, g, ng, x0=x0)
    r["secs"] = time.time() - t0
    return m, C, r


def _fit_job(spec):
    sample, cons, chapvar, kind, quad, ret = spec
    df, X, g = arrays(sample, cons, chapvar)
    m, C, r = run_fit(kind, X, g, quad=quad, ret=ret)
    se = se_cl = np.full(len(m.names), np.nan)
    if m.names:
        try:
            se, se_cl, _ = M.std_errors(m, r, C, g, g.max() + 1)
        except Exception:
            pass
    M.set_quadrature(9); M.set_retention(early_drop=0.16, steady=0.9)
    return dict(spec=spec, names=m.names, theta=r["theta"], ll=r["ll"], k=r["k"], at_bound=r.get("at_bound", []),
                se=se, se_cl=se_cl, n=len(df), nch=int(g.max() + 1), secs=r["secs"], start_funs=r.get("start_funs", []),
                bounds=m.bounds() if m.names else [])


RET0 = (("early_drop", 0.16), ("steady", 0.9))


def fit_specs():
    specs = []
    for cons in CONS:
        for kind in ("uniform", "pos", "reduced", "struct"):
            specs.append(("real", cons, "all", kind, 9, RET0))
            specs.append(("neg", cons, "all", kind, 9, RET0))
    for kind in ("reduced", "struct", "struct_re"):
        specs.append(("real", "sym", "excl5", kind, 9, RET0))
        specs.append(("real_nospchap", "sym", "all", kind, 9, RET0))
    # primary structural model: channel random effect on log(lam) (the pooled 'struct' fit stops at eta = 0.99)
    for cons in CONS:
        specs.append(("real", cons, "all", "struct_re", 9, RET0))
        specs.append(("neg", cons, "all", "struct_re", 9, RET0))
    specs.append(("real", "sym", "all", "struct_re", 21, RET0))
    specs.append(("real", "sym", "all", "pos_re", 9, RET0))
    specs.append(("real", "sym", "all", "pos_re", 21, RET0))
    # retention-shape sensitivity, on the primary model
    for ed in (0.08, 0.16, 0.3):
        for st in (0.5, 0.9, 1.5):
            if (ed, st) != (0.16, 0.9):
                specs.append(("real", "sym", "all", "struct_re", 9, (("early_drop", ed), ("steady", st))))
    return specs


def fits():
    specs = fit_specs()
    # longest first
    specs.sort(key=lambda s: -{"struct_re": 4, "struct": 3, "pos_re": 2}.get(s[3], 1))
    with Pool(NPROC) as pool:
        res = pool.map(_fit_job_wrap, specs, chunksize=1)
    pickle.dump(res, open(OUT / "choice_fit_objs.pkl", "wb"))
    return res


def _fit_job_wrap(spec):
    spec = spec[:5] + (dict(spec[5]),)
    out = _fit_job(spec)
    out["spec"] = spec[:5] + (tuple(sorted(spec[5].items())),)
    return out


# ---------------------------------------------------------------- bootstrap (channel clusters)
BOOT_SETS = [("real", "sym", "all", "struct_re"), ("real", "sym", "all", "reduced"),
             ("real", "mask", "all", "reduced"), ("real", "nomask", "all", "reduced"),
             ("real", "sym", "excl5", "reduced"), ("real_nospchap", "sym", "all", "reduced"),
             ("real", "mask", "all", "struct_re"), ("real", "nomask", "all", "struct_re")]
# replicates per set: B = 500 for the primary model and every reduced-form set; the two non-primary feature
# constructions of the structural model get B = 200 (wall-clock budget; stated in the notes)
B_SET = {("real", "mask", "all", "struct_re"): 200, ("real", "nomask", "all", "struct_re"): 200}
PRIMARY = ("real", "sym", "all", "struct_re")     # pooled 'struct' stops at eta = 0.99 and is 470 log-lik below it


def _boot_job(args):
    (sample, cons, chapvar, kind), b, x0 = args
    df, X, g = arrays(sample, cons, chapvar)
    rng = np.random.default_rng(1000 + b)
    ng = g.max() + 1
    draw = rng.integers(ng, size=ng)
    members = [np.where(g == k)[0] for k in range(ng)]
    idx = np.concatenate([members[k] for k in draw])
    gb = np.concatenate([np.full(len(members[k]), j) for j, k in enumerate(draw)])
    t0 = time.time()
    _, _, r = run_fit(kind, subset(X, idx), gb, x0=x0)
    return (sample, cons, chapvar, kind), b, r["theta"], r["ll"], time.time() - t0


def boot(B=B_BOOT, sets=None):
    fitted = {r["spec"][:4]: r for r in pickle.load(open(OUT / "choice_fit_objs.pkl", "rb"))
              if r["spec"][4] == 9 and r["spec"][5] == RET0}
    sets = sets or BOOT_SETS
    jobs = [(s, b, fitted[s]["theta"]) for s in sets for b in range(B_SET.get(s, B))]
    t0 = time.time()
    out = []
    with Pool(NPROC) as pool:
        for i, o in enumerate(pool.imap_unordered(_boot_job, jobs, chunksize=2)):
            out.append(o)
            if o[4] > 30 or (i + 1) % 100 == 0:
                print(f"{i + 1}/{len(jobs)} done, {time.time() - t0:.0f} s; last {o[0]} b={o[1]} took {o[4]:.1f} s", flush=True)
    print("bootstrap secs", time.time() - t0)
    rows = []
    for s, b, th, ll, secs in out:
        names = fitted[s]["names"]
        rows.append(dict(sample=s[0], construction=s[1], chapters=s[2], model=s[3], b=b, ll=ll, secs=secs, **dict(zip(names, th))))
    bd = pd.DataFrame(rows).sort_values(["sample", "construction", "chapters", "model", "b"])
    bd.to_csv(OUT / "bootstrap_all.csv", index=False)
    p = bd[(bd["sample"] == PRIMARY[0]) & (bd.construction == PRIMARY[1]) & (bd.chapters == PRIMARY[2]) & (bd.model == PRIMARY[3])]
    pd.DataFrame(dict(b=p.b, alpha=p.alpha, eta=p.eta, rho=p.rho, beta=p.beta, log_lam_q0=p.mu_log_lam + LOG_Q0,
                      log_tau=p.log_tau, log_sigma_lam=p.log_sigma_lam)).to_csv(OUT / "bootstrap_params.csv", index=False)
    return bd


# ---------------------------------------------------------------- channel-held-out CV
def metrics(P, c, dt):
    N = len(c)
    pc = P[np.arange(N), c]
    mode = P.argmax(1)
    top5 = np.argsort(-P, axis=1)[:, :5]
    return dict(ll=np.log(np.maximum(pc, 1e-300)), top5=(top5 == c[:, None]).any(1), mae_min=np.abs(mode - c) * dt / 60)


def _cv_job(args):
    fold, nfold, kinds = args
    df, X, g = arrays("real", "sym", "all")
    ng = g.max() + 1
    chans = np.random.default_rng(0).permutation(ng)
    test = np.isin(g, chans[fold::nfold])
    tr, te = np.where(~test)[0], np.where(test)[0]
    rows = []
    for kind in kinds:
        m, Ctr, r = run_fit(kind, subset(X, tr), g[tr])          # same multi-start as the full fit, no warm start
        Cte = m.prepare(subset(X, te))
        P = M.predict(m, r["theta"], Cte)
        met = metrics(P, X["c"][te], X["dt"][te])
        sf = np.array(r.get("start_funs") or [np.nan])
        rows.append(dict(fold=fold, model=kind, n_train=len(tr), n_test=len(te), test_channels=int(len(np.unique(g[te]))),
                         train_ll_per_video=r["ll"] / len(tr), test_ll_per_video=met["ll"].mean(),
                         top5=met["top5"].mean(), mae_mode_min=met["mae_min"].mean(), n_starts=len(sf),
                         starts_near_best=int(np.sum(sf - np.nanmin(sf) < 1e-3)),
                         start_nll_spread=float(np.nanmax(sf) - np.nanmin(sf)),
                         **{f"theta_{n}": v for n, v in zip(m.names, r["theta"]) if kind == "struct"}))
    return rows


def cv(nfold=5):
    kinds = ("uniform", "pos", "reduced", "struct", "struct_re")
    with Pool(NPROC) as pool:
        out = pool.map(_cv_job, [(f, nfold, kinds) for f in range(nfold)], chunksize=1)
    d = pd.DataFrame([r for rs in out for r in rs])
    uni = d[d.model == "uniform"].set_index("fold").test_ll_per_video
    d["test_ll_gain_vs_uniform"] = d.test_ll_per_video - d.fold.map(uni)
    s = d.groupby("model")[["test_ll_per_video", "test_ll_gain_vs_uniform", "top5", "mae_mode_min"]].agg(["mean", "std"])
    s.columns = ["_".join(c) for c in s.columns]
    s = s.reset_index().assign(fold="mean over folds")
    out = pd.concat([d, s], ignore_index=True)
    df, X, g = arrays("real", "sym", "all")
    out["n_videos"] = len(df); out["n_channels"] = int(g.max() + 1)
    out.to_csv(OUT / "cv.csv", index=False)
    print(s.to_string())


# ---------------------------------------------------------------- stage 1: regime choice
REG = ("pre", "mid", "end")


def _mnl_fit(Y, Xc, g, ng, sig2=1.0, x0=None):
    """Multinomial logit, base = mid. Utilities for pre/end: Xc @ b_r + u_{g,r}; u ~ N(0, sig2) (ridge, MAP)."""
    N, K = Xc.shape
    nb = 2 * K

    def f(z):
        Bm = z[:nb].reshape(2, K); U = z[nb:].reshape(ng, 2)
        V = np.column_stack([Xc @ Bm[0] + U[g, 0], np.zeros(N), Xc @ Bm[1] + U[g, 1]])
        lse = logsumexp(V, axis=1)
        ll = V[np.arange(N), Y] - lse
        P = np.exp(V - lse[:, None])
        R = np.zeros((N, 3)); R[np.arange(N), Y] = 1
        E = R - P                                                    # d ll / d V
        gB = np.stack([Xc.T @ E[:, 0], Xc.T @ E[:, 2]]).ravel()
        gU = np.zeros((ng, 2)); np.add.at(gU, g, E[:, [0, 2]])
        pen = 0.5 * np.sum(U ** 2) / sig2
        return -(ll.sum() - pen), -np.r_[gB, (gU - U / sig2).ravel()]
    z0 = np.zeros(nb + 2 * ng) if x0 is None else x0
    r = minimize(f, z0, jac=True, method="L-BFGS-B", options=dict(maxiter=3000))
    Bm = r.x[:nb].reshape(2, K); U = r.x[nb:].reshape(ng, 2)
    return Bm, U, r


def stage1(B=B_BOOT):
    df = data()["df"].copy()
    df["log_dur"] = np.log(df.Dc / 60)
    df["log_views_rel"] = np.log10(df.views.clip(lower=1)) - df.groupby("channel").views.transform(lambda x: np.log10(x.clip(lower=1)).mean())
    ls = np.log10(df.subs.astype(float))
    df["subs_missing"] = ls.isna().astype(float)                    # 55 videos: channel not matched in channels.csv
    df["log_subs"] = ls.fillna(ls.median())
    df["chapters"] = df.has_chapters.astype(float)
    cov = ["log_dur", "log_views_rel", "log_subs", "subs_missing", "chapters"]
    Z = df[cov].to_numpy(float)
    mu, sd = Z.mean(0), Z.std(0)
    Xc = np.column_stack([np.ones(len(df)), (Z - mu) / sd])
    names = ["const"] + [f"{c} (per SD)" for c in cov]
    Y = df.regime.map({r: i for i, r in enumerate(REG)}).to_numpy()
    g = df.channel.astype("category").cat.codes.to_numpy(); ng = g.max() + 1
    Bm, U, r = _mnl_fit(Y, Xc, g, ng)
    Bm0, _, r0 = _mnl_fit(Y, Xc, g, ng, sig2=1e-8)                  # no channel effects
    rng = np.random.default_rng(SEED)
    boots = []
    members = [np.where(g == k)[0] for k in range(ng)]
    for b in range(B):
        draw = rng.integers(ng, size=ng)
        idx = np.concatenate([members[k] for k in draw])
        gb = np.concatenate([np.full(len(members[k]), j) for j, k in enumerate(draw)])
        Bb, _, _ = _mnl_fit(Y[idx], Xc[idx], gb, ng)
        boots.append(Bb.ravel())
    boots = np.array(boots)
    rows = []
    for j, (alt, nm) in enumerate([(a, n) for a in ("pre", "end") for n in names]):
        est = Bm.ravel()[j]
        rows.append(dict(stage=1, sample="first sponsor read per video", construction="", chapters="", model="regime MNL",
                         param=f"{alt} vs mid: {nm}", estimate=est, boot_lo=np.quantile(boots[:, j], 0.025),
                         boot_hi=np.quantile(boots[:, j], 0.975), boot_se=boots[:, j].std(), n_boot=B,
                         n_videos=len(df), n_channels=ng))
    # channel habit: share of a channel's videos in its modal regime, versus regimes shuffled across all videos
    def modal_share(y):
        t = pd.crosstab(g, y)
        return (t.max(1).sum()) / len(y)
    obs = modal_share(Y)
    perm = [modal_share(rng.permutation(Y)) for _ in range(500)]
    extra = [dict(param="channel effect SD, pre vs mid (MAP)", estimate=U[:, 0].std()),
             dict(param="channel effect SD, end vs mid (MAP)", estimate=U[:, 1].std()),
             dict(param="log-likelihood with channel effects (penalised fit)", estimate=-r.fun),
             dict(param="log-likelihood without channel effects", estimate=-r0.fun),
             dict(param="share of videos in their channel's modal regime", estimate=obs,
                  boot_lo=np.quantile(perm, 0.025), boot_hi=np.quantile(perm, 0.975)),
             dict(param="same, regimes permuted across videos (mean of 500)", estimate=np.mean(perm))]
    for e in extra:
        rows.append(dict(stage=1, sample="first sponsor read per video", model="regime MNL", n_videos=len(df),
                         n_channels=ng, note="permutation interval in boot_lo/hi" if "modal" in e["param"] else "", **e))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- tables
def tables():
    res = pickle.load(open(OUT / "choice_fit_objs.pkl", "rb"))
    bd = pd.read_csv(OUT / "bootstrap_all.csv") if (OUT / "bootstrap_all.csv").exists() else None
    rows = []
    ll = {}
    for r in res:
        sample, cons, chapvar, kind, quad, ret = r["spec"]
        ret = dict(ret)
        ll[(sample, cons, chapvar, kind, quad, ret["early_drop"], ret["steady"])] = (r["ll"], r["k"])
        base = dict(stage=2, sample=sample, construction=cons, chapters=chapvar, model=kind, quad_nodes=quad,
                    early_drop=ret["early_drop"], steady=ret["steady"], ll=r["ll"], k=r["k"],
                    n_videos=r["n"], n_channels=r["nch"], fit_secs=r["secs"],
                    n_starts=len(r["start_funs"]), start_nll_spread=(max(r["start_funs"]) - min(r["start_funs"])) if r["start_funs"] else 0)
        bsub = None
        if bd is not None and ret == dict(RET0) and quad == 9:
            bsub = bd[(bd["sample"] == sample) & (bd.construction == cons) & (bd.chapters == chapvar) & (bd.model == kind)]
            if not len(bsub):
                bsub = None
        for j, nm in enumerate(r["names"]):
            if "hat" in nm:
                continue
            est = r["theta"][j]
            lo_b, hi_b = r["bounds"][j]
            row = dict(base, param=nm, estimate=est, se_hessian=r["se"][j], se_cluster_wald=r["se_cl"][j],
                       wald_lo=est - 1.96 * r["se_cl"][j], wald_hi=est + 1.96 * r["se_cl"][j],
                       at_bound=nm in r["at_bound"], bound=f"[{lo_b}, {hi_b}]")
            if bsub is not None and nm in bsub:
                x = bsub[nm].to_numpy()
                row.update(boot_lo=np.quantile(x, 0.025), boot_hi=np.quantile(x, 0.975), boot_se=x.std(), n_boot=len(x),
                           boot_share_at_bound=float(np.mean((np.abs(x - lo_b) < 1e-4) | (np.abs(x - hi_b) < 1e-4))))
            rows.append(row)
            if nm in ("log_lam", "mu_log_lam"):
                r2 = dict(row, param="log_lam_q0 (= log(lam*q0); only this product is identified)",
                          estimate=est + LOG_Q0, wald_lo=row["wald_lo"] + LOG_Q0, wald_hi=row["wald_hi"] + LOG_Q0)
                if "boot_lo" in row:
                    r2.update(boot_lo=row["boot_lo"] + LOG_Q0, boot_hi=row["boot_hi"] + LOG_Q0)
                rows.append(r2)
                rows.append(dict(base, param="lam*q0", estimate=np.exp(est + LOG_Q0),
                                 boot_lo=np.exp(r2.get("boot_lo", np.nan)), boot_hi=np.exp(r2.get("boot_hi", np.nan))))
    # descriptive LR statistics (assume independent videos; NOT used for inference)
    for (sample, cons, chapvar, kind, quad, ed, st), (l, k) in ll.items():
        if kind in ("reduced", "struct") and quad == 9 and (ed, st) == (0.16, 0.9):
            l0, k0 = ll.get((sample, cons, chapvar, "pos" if kind == "reduced" else "uniform", 9, 0.16, 0.9),
                            ll.get((sample, cons, "all", "pos" if kind == "reduced" else "uniform", 9, 0.16, 0.9), (np.nan, 0)))
            rows.append(dict(stage=2, sample=sample, construction=cons, chapters=chapvar, model=kind,
                             param=f"LR vs {'pos' if kind == 'reduced' else 'uniform'} (descriptive only)",
                             estimate=2 * (l - l0), k=k - k0))
    out = pd.DataFrame(rows)
    out = out[~(out.param.str.startswith("LR") & out.estimate.isna())]     # no reference model fitted for that sample
    s1 = stage1()
    out = pd.concat([s1, out], ignore_index=True)
    out.to_csv(OUT / "choice_fits.csv", index=False)
    neg = out[(out["sample"] == "neg")]
    neg.to_csv(OUT / "negative_control.csv", index=False)
    pd.set_option("display.width", 250)
    show = out[out.param.isin(["alpha", "eta", "rho", "beta", "chapter", "ahead_interest", "interest_now", "lam*q0",
                               "log_sigma_lam", "log_sigma_slope"])]
    print(show[["sample", "construction", "chapters", "model", "quad_nodes", "early_drop", "steady", "param", "estimate",
                "se_cluster_wald", "boot_lo", "boot_hi", "at_bound", "n_videos", "n_channels"]].round(4).to_string())
    return out


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("build", "all"):
        build()
    if what in ("fits", "all"):
        fits()
    if what in ("boot", "all"):
        boot()
    if what in ("cv", "all"):
        cv()
    if what in ("tables", "stage1", "all"):
        tables()
