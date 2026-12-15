"""Scale track (round 2): fast exact solver, plans and per-video benchmark on the frozen v3 snapshot.

Everything is scored with model.evaluate (the ground-truth simulator). The batch evaluator below is only
used inside search heuristics (greedy, local search) and reproduces evaluate() operation by operation.
"""
import sys, json, math, pathlib, hashlib
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import model
from model import Params, build, evaluate, even_spacing, chapter_breaks, interest_valleys, feasible, _fill

ROOT = model.ROOT
SNAP = ROOT / "data" / "v3" / "snapshot_r2.jsonl"
import snapshot_util; snapshot_util.ensure(SNAP)  # unpack the shipped .gz on first use
SNAP_META = ROOT / "data" / "v3" / "snapshot_r2.meta.json"
RES = ROOT / "results" / "ext_scale"
FIG = ROOT / "figs" / "ext_scale"
LAM = 10.0

SETTINGS = {  # name -> Params overrides
    "alpha=1.5": dict(alpha=1.5),
    "alpha=0": dict(alpha=0.0),
    "alpha=-1.5": dict(alpha=-1.5),
    "mean-params": dict(q0=0.06, alpha=0.0, beta=1.0, phi=0.06, rho=0.4),
    "eta=0, alpha=0": dict(alpha=0.0, eta=0.0),   # extra: no built-in chapter discount (not in the brief)
}
ALPHAS = {"alpha=1.5": 1.5, "alpha=0": 0.0, "alpha=-1.5": -1.5}


def budget(inst):
    """Copied from experiments.py: about one ad per 4 minutes, at most 8."""
    return int(min(8, max(1, inst.duration // 240)))


def load_snapshot():
    vids = [json.loads(l) for l in open(SNAP)]
    ids = sorted(v["id"] for v in vids)
    sha = hashlib.sha256("\n".join(ids).encode()).hexdigest()
    meta = json.load(open(SNAP_META))
    assert sha == meta["id_sha256"] and len(ids) == meta["n_videos"] == len(set(ids)), "snapshot mismatch"
    return vids, ids, sha


# ---------------------------------------------------------------- fast exact DP (numpy)
def _qmatrix(inst):
    """Q[j, l] = abandonment of an ad at l when the previous ad was at j (same as model.q_at)."""
    T = inst.T
    j = np.arange(T)[:, None]; l = np.arange(T)[None, :]
    d = l - j
    Q = np.broadcast_to(inst.q[None, :], (T, T)).copy()
    fat = (d >= inst.g) & (d < inst.G)
    if fat.any():
        Q[fat] = Q[fat] + inst.phi_d[(d - inst.g)[fat]]
    return np.minimum(Q, 0.95)


def dp_tables(inst, Kmax, lam):
    """Value tables for every k <= Kmax at once (V[k] only depends on V[k-1])."""
    T, w = inst.T, lam / inst.T
    S = np.concatenate([[1.0], np.cumprod(1 - inst.h)])
    cumS = np.concatenate([[0.0], np.cumsum(S[:T])])
    Sj = S[:T]
    base = w * (cumS[T] - cumS[:T]) / Sj                          # no more ads after j
    j = np.arange(T)[:, None]; l = np.arange(T)[None, :]
    valid = (l >= j + inst.g) & inst.allowed[None, :]
    Q = _qmatrix(inst)
    A = w * (cumS[None, :T] - cumS[:T, None]) / Sj[:, None]       # watch between j and l
    R = S[None, :T] / Sj[:, None]                                 # relative audience
    V = np.zeros((Kmax + 1, T)); C = -np.ones((Kmax + 1, T), int)
    V[0] = base
    for k in range(1, Kmax + 1):
        M = A + R * (1 + (1 - Q) * V[k - 1][None, :])
        M = np.where(valid, M, -np.inf)
        arg = M.argmax(1); best = M[np.arange(T), arg]
        take = best > base
        V[k] = np.where(take, best, base); C[k] = np.where(take, arg, -1)
    return V, C, S, cumS


def dp_extract(inst, V, C, S, cumS, K, lam):
    T, w = inst.T, lam / inst.T
    if K <= 0:
        return [], w * cumS[T]
    al = np.where(inst.allowed)[0]
    v = w * cumS[al] + S[al] * (1 + (1 - inst.q[al]) * V[K - 1, al])
    best, first = w * cumS[T], -1
    if len(al):
        i = int(np.argmax(v))
        if v[i] > best:
            best, first = v[i], int(al[i])
    ads, jj, k = [], first, K - 1
    while jj >= 0:
        ads.append(int(jj))
        nxt = C[k, jj] if k > 0 else -1
        jj, k = int(nxt), k - 1
    return ads, float(best)


def solve_fast(inst, K, lam):
    V, C, S, cumS = dp_tables(inst, max(K, 1), lam)
    return dp_extract(inst, V, C, S, cumS, K, lam)


# ---------------------------------------------------------------- batch evaluator (same op order as model.evaluate)
def eval_batch(inst, X, lam):
    """X: (P, T) bool. Returns obj, impressions, watch arrays; bit-identical arithmetic to evaluate()."""
    X = np.asarray(X, bool)
    P, T = X.shape
    y = np.ones(P); imp = np.zeros(P); watch = np.zeros(P); prev = np.full(P, -10 ** 6)
    for t in range(T):
        x = X[:, t]
        if x.any():
            q = np.full(P, inst.q[t])
            d = t - prev
            f = x & (d >= inst.g) & (d < inst.G)
            if f.any():
                q[f] = q[f] + inst.phi_d[d[f] - inst.g]
            q = np.minimum(q, 0.95)
            imp = np.where(x, imp + y, imp)
            y = np.where(x, y * (1 - q), y)
            prev = np.where(x, t, prev)
        watch = watch + y
        y = y * (1 - inst.h[t])
    watch = watch / T
    return imp + lam * watch, imp, watch


def _mask(T, plans):
    X = np.zeros((len(plans), T), bool)
    for i, p in enumerate(plans):
        X[i, list(p)] = True
    return X


def greedy_fast(inst, K, lam):
    """Same as model.greedy (first strictly best slot per step), with batch evaluation."""
    ads = []; cur = evaluate(inst, [], lam)["obj"]
    al = np.where(inst.allowed)[0]
    for _ in range(K):
        cands = [int(t) for t in al if t not in ads and all(abs(t - a) >= inst.g for a in ads)]
        if not cands:
            break
        obj = eval_batch(inst, _mask(inst.T, [ads + [t] for t in cands]), lam)[0]
        i = int(np.argmax(obj))
        if obj[i] <= cur:
            break
        ads.append(cands[i]); cur = obj[i]
    return sorted(ads)


def local_search(inst, start, lam, max_iter=200):
    """Best-improvement 1-swap (move one ad to any other feasible slot), count kept fixed."""
    cur = sorted(start)
    if not cur:
        return cur, 0
    al = np.where(inst.allowed)[0]
    val = eval_batch(inst, _mask(inst.T, [cur]), lam)[0][0]
    it = 0
    for it in range(1, max_iter + 1):
        nb = []
        for i in range(len(cur)):
            rest = cur[:i] + cur[i + 1:]
            for t in al:
                if t in cur:
                    continue
                if all(abs(t - a) >= inst.g for a in rest):
                    nb.append(sorted(rest + [int(t)]))
        if not nb:
            break
        obj = eval_batch(inst, _mask(inst.T, nb), lam)[0]
        i = int(np.argmax(obj))
        if obj[i] <= val + 1e-12:
            break
        cur, val = nb[i], obj[i]
    return cur, it


def random_feasible(inst, n, rng, tries=50):
    """Random fill: allowed slots in random order, keep those respecting the gap, until n ads."""
    al = np.where(inst.allowed)[0]
    best = []
    for _ in range(tries):
        p = _fill(inst, rng.permutation(al), n)
        if len(p) == n:
            return p
        if len(p) > len(best):
            best = p
    return best


def snapped_even(inst, n, window_s=30.0):
    """Even spacing, each ad moved to the nearest chapter start within window_s if feasible."""
    ads = even_spacing(inst, n)
    if not inst.chapters:
        return ads
    ch = np.array([c for c in inst.chapters if 0 <= c < inst.T and inst.allowed[c]])
    out = list(ads)
    for i, a in enumerate(ads):
        if not len(ch):
            break
        dist = np.abs(ch - a) * inst.dt
        k = int(np.argmin(dist))
        if dist[k] <= window_s:
            cand = sorted(out[:i] + [int(ch[k])] + out[i + 1:])
            if len(set(cand)) == len(cand) and feasible(inst, cand, len(cand)):
                out = cand
    return sorted(out)


def metrics(inst, ads, lam, none_obj, none_watch):
    e = evaluate(inst, ads, lam)
    return dict(n_ads=len(e["ads"]), obj=e["obj"], impressions=e["impressions"], watch=e["watch"],
                watch_loss_pct=100 * (1 - e["watch"] / none_watch))


# ---------------------------------------------------------------- per-video benchmark job
def plans_for(inst, K, lam, rng):
    V, C, S, cumS = dp_tables(inst, K, lam)
    opt, _ = dp_extract(inst, V, C, S, cumS, K, lam)
    n = len(opt)
    e4 = even_spacing(inst, K, every_min=4)
    opt_e4, _ = dp_extract(inst, V, C, S, cumS, len(e4), lam)
    even_n = even_spacing(inst, n) if n else []
    P = {"Optimal": opt, "Every 4 minutes": e4, "Optimal at every-4-min count": opt_e4,
         "Even spacing": even_n,
         "Chapter breaks": (chapter_breaks(inst, n) if n else []) if inst.chapters else None,
         "Lowest-interest moments": interest_valleys(inst, n) if n else [],
         "Greedy": greedy_fast(inst, n, lam) if n else [],
         "Even, snapped to chapter": snapped_even(inst, n) if n else [],
         "Local search (1-swap)": local_search(inst, even_n, lam)[0] if n else [],
         "Even at every-4-min count": even_spacing(inst, len(e4)) if e4 else []}
    rnd = [random_feasible(inst, n, rng) for _ in range(20)] if n else [[]]
    return P, rnd


def bench_video(args):
    """All four parameter settings for one video, plus the 3x3 alpha cross-evaluation."""
    v, seed = args
    rng = np.random.default_rng(seed)
    rows, cross = [], []
    insts, opts = {}, {}
    base = dict(video=v["id"], channel=v["channel"], genre=v.get("genre"), minutes=v["duration"] / 60,
                has_chapters=bool([c for c in v.get("chapters", []) if c[0] > 0]))
    for sname, kw in SETTINGS.items():
        inst = build(v, Params(**kw)); K = budget(inst)
        insts[sname] = inst
        none = evaluate(inst, [], LAM)
        P, rnd = plans_for(inst, K, LAM, rng)
        opts[sname] = P["Optimal"]
        mo = metrics(inst, P["Optimal"], LAM, none["obj"], none["watch"])
        den = mo["obj"] - none["obj"]
        for name, p in P.items():
            if p is None:
                continue
            m = metrics(inst, p, LAM, none["obj"], none["watch"])
            rows.append(dict(base, setting=sname, K=K, plan=name, **m, obj_none=none["obj"],
                             gain_share=(m["obj"] - none["obj"]) / den if den > 1e-12 else np.nan,
                             feasible=feasible(inst, p, K)))
        ms = [metrics(inst, p, LAM, none["obj"], none["watch"]) for p in rnd]
        avg = {k: float(np.mean([m[k] for m in ms])) for k in ms[0]}
        rows.append(dict(base, setting=sname, K=K, plan="Random feasible (mean of 20)", **avg, obj_none=none["obj"],
                         gain_share=(avg["obj"] - none["obj"]) / den if den > 1e-12 else np.nan,
                         feasible=all(feasible(inst, p, K) for p in rnd)))
    for a_opt in ALPHAS:
        for a_eval in ALPHAS:
            inst = insts[a_eval]
            none = evaluate(inst, [], LAM)["obj"]
            best = evaluate(inst, opts[a_eval], LAM)["obj"]
            got = evaluate(inst, opts[a_opt], LAM)["obj"]
            ev = evaluate(inst, even_spacing(inst, len(opts[a_opt])) if opts[a_opt] else [], LAM)["obj"]
            cross.append(dict(video=v["id"], channel=v["channel"], opt_under=a_opt, eval_under=a_eval,
                              gain_share=(got - none) / (best - none) if best - none > 1e-12 else np.nan,
                              even_gain_share=(ev - none) / (best - none) if best - none > 1e-12 else np.nan,
                              pct_of_opt=100 * got / best))
    return rows, cross


def pareto_video(v):
    inst = build(v, Params())
    none = evaluate(inst, [], 1)
    rows = []
    for lam in (0.5, 1, 2, 5, 10, 20, 50, 100, 200):
        ads, _ = solve_fast(inst, 8, lam); e = evaluate(inst, ads, lam)
        rows.append(dict(video=v["id"], channel=v["channel"], genre=v.get("genre"), minutes=inst.duration / 60, lam=lam,
                         n_ads=len(ads), ads_per_10min=len(ads) / (inst.duration / 600), impressions=e["impressions"],
                         watch_loss_pct=100 * (1 - e["watch"] / none["watch"])))
    return rows


def _map_plan(ads, dt_from, inst_to):
    """Map slot starts to the nearest slot of another grid; repair gap violations by pushing later ads forward."""
    out = []
    for a in sorted(ads):
        t = int(round(a * dt_from / inst_to.dt))
        if out and t - out[-1] < inst_to.g:
            t = out[-1] + inst_to.g
        while t < inst_to.T and not inst_to.allowed[t]:
            t += 1
        if t < inst_to.T:
            out.append(t)
    return out


def discretisation_video(v):
    rows = []
    for sname in ("alpha=1.5", "alpha=0"):
        kw = SETTINGS[sname]
        c = build(v, Params(**kw)); K = budget(c)
        Tf = int(round(v["duration"] / 10))
        f = build(v, Params(T=Tf, **kw))
        ads_c, _ = solve_fast(c, K, LAM)
        ads_f, _ = solve_fast(f, K, LAM)
        mapped = _map_plan(ads_c, c.dt, f)
        nf = evaluate(f, [], LAM)["obj"]; of = evaluate(f, ads_f, LAM)["obj"]; mf = evaluate(f, mapped, LAM)["obj"]
        rows.append(dict(video=v["id"], channel=v["channel"], genre=v.get("genre"), minutes=v["duration"] / 60,
                         setting=sname, K=K, T_fine=Tf, n_ads_coarse=len(ads_c), n_ads_fine=len(ads_f),
                         mapped_feasible=feasible(f, mapped, K), mapped_shifted=len(mapped) != len(ads_c),
                         obj_fine_opt=of, obj_mapped=mf, obj_none=nf,
                         loss_pct_obj=100 * (of - mf) / of,
                         gain_share_mapped=(mf - nf) / (of - nf) if of - nf > 1e-12 else np.nan,
                         coarse_obj=evaluate(c, ads_c, LAM)["obj"],
                         mean_abs_shift_s=float(np.mean([min(abs(a * c.dt - b * f.dt) for b in ads_f) for a in ads_c])) if ads_c and ads_f else np.nan))
    return rows
