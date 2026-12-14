"""Stochastic and robust mid-roll placement under uncertain viewer behaviour.

Core library for track ext_stoch (experiments live in ext_stoch_run.py).

Uncertainty is a finite set of scenarios s = 1..S: parameter vectors theta_s (Params) with weights p_s.
One placement x is fixed before the scenario is revealed. With F_s(x) = evaluate(build(video, theta_s), x).obj:

  stochastic (SAA)          max_x  sum_s p_s F_s(x)
  robust, absolute          max_x  min_s F_s(x)
  robust, relative regret   max_x  min_s F_s(x) / F_s*      (= min_x max_s relative regret)

Why solve_dp no longer works: in one scenario the value after an ad at j is a_j * V(j, k), a scalar
audience times a value-to-go. With S scenarios and a shared plan, the value-to-go of the remaining
plan is sum_s p_s a_j^s W_s(j, k, suffix): the best suffix depends on the whole audience vector
(a_j^1..a_j^S), not on (j, k) alone, so the DP state becomes continuous and S-dimensional.

Solvers here
  * scenario_dp     per-scenario DP batched over scenarios (identical to model.solve_dp, but returns
                    the value-to-go table V_s(k, j); used for oracles and as B&B bounds)
  * eval_plan       closed-form evaluation of one plan in all scenarios at once (= model.evaluate)
  * local_search    multi-start add/drop/move local search on any aggregator
  * bnb             exact depth-first branch and bound over placements in time order. Bound at a node
                    (prefix ending with an ad at j, k ads left): per-scenario value of the prefix plus the
                    surviving audience times the per-scenario optimal value-to-go V_s(k, j). This is the
                    "wait-and-see given the prefix" bound; at the root it equals sum_s p_s F_s*.
  * solve_milp_scen scenario McCormick MILP with shared binaries (B1, exact, small T only)
"""
import sys, math, time, pathlib
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from model import Params, Instance, build, evaluate, solve_dp, load_videos, even_spacing, ROOT  # noqa: F401

LAM = 10.0
# mean of the robust_draws distribution in experiments.robust (q0, alpha, beta, phi, rho); other params nominal
MEAN_PARAMS = dict(q0=0.06, alpha=0.0, beta=1.0, phi=0.06, rho=0.4)


def budget(inst):
    """Same rule as experiments.budget (copied to avoid importing experiments.py, which creates dirs)."""
    return int(min(8, max(1, inst.duration // 240)))


def draw_params(rng, n, T=100):
    """Same distribution (and draw order) as experiments.robust: q0, alpha, beta, phi, rho."""
    out = []
    for _ in range(n):
        out.append(Params(T=T, q0=rng.uniform(.02, .10), alpha=rng.uniform(-2, 2), beta=rng.uniform(0, 2),
                          phi=rng.uniform(0, .12), rho=rng.uniform(0, .8)))
    return out


class Scen:
    """S scenario instances of one video, stacked into arrays (shared T, allowed, g, G)."""

    def __init__(self, video, plist, probs=None, videos=None):
        # videos: optional per-scenario video dicts (round 2, U3: heatmap noise); default = the same video for all
        insts = [build(vv, p) for vv, p in zip(videos if videos is not None else [video] * len(plist), plist)]
        i0 = insts[0]
        for it in insts[1:]:
            assert it.g == i0.g and it.G == i0.G and (it.allowed == i0.allowed).all()
        self.insts = insts
        self.T, self.g, self.G, self.allowed = i0.T, i0.g, i0.G, i0.allowed
        self.S = len(insts)
        self.p = np.full(self.S, 1.0 / self.S) if probs is None else np.asarray(probs, float)
        self.h = np.stack([it.h for it in insts])
        self.q = np.stack([it.q for it in insts])
        T = self.T
        self.Sa = np.concatenate([np.ones((self.S, 1)), np.cumprod(1 - self.h, axis=1)], axis=1)       # (S, T+1)
        self.cumS = np.concatenate([np.zeros((self.S, 1)), np.cumsum(self.Sa[:, :T], axis=1)], axis=1)  # (S, T+1)
        # fatigue by gap d (0..T): phi_d for g <= d < G, else 0
        self.fat = np.zeros((self.S, T + 1))
        for s, it in enumerate(insts):
            for d in range(self.g, self.G):
                if d <= T:
                    self.fat[s, d] = it.phi_d[d - self.g]
        self.allowed_idx = np.where(self.allowed)[0]
        self._V = {}

    def subset(self, idx, probs=None):
        new = object.__new__(Scen)
        new.__dict__.update(self.__dict__)
        idx = np.asarray(idx)
        new.insts = [self.insts[i] for i in idx]
        new.S = len(idx)
        new.p = np.full(new.S, 1.0 / new.S) if probs is None else np.asarray(probs, float)
        for a in ("h", "q", "Sa", "cumS", "fat"):
            setattr(new, a, getattr(self, a)[idx])
        new._V = {k: (v[0][idx], v[1][idx], v[2][idx], v[3][idx]) for k, v in self._V.items()}
        return new


# ---------------------------------------------------------------- batched per-scenario DP
def scenario_dp(sc: Scen, K: int, lam: float = LAM):
    """Per-scenario exact DP (model.solve_dp) for all S scenarios at once.

    Returns V (S, K+1, T): value-to-go per unit post-ad audience after an ad at j with k ads left,
    choice (S, K+1, T), Fstar (S,), first (S,).
    """
    key = (K, lam)
    if key in sc._V:
        return sc._V[key]
    S, T, g = sc.S, sc.T, sc.g
    w = lam / T
    Sa, cumS = sc.Sa, sc.cumS
    al = sc.allowed_idx
    V = np.zeros((S, K + 1, T))
    choice = -np.ones((S, K + 1, T), int)
    stop = w * (cumS[:, T:T + 1] - cumS[:, :T]) / Sa[:, :T]          # (S, T)
    V[:, 0, :] = stop
    rows = np.arange(S)
    for k in range(1, K + 1):
        for j in range(T - 1, -1, -1):
            L = al[al >= j + g]
            best = stop[:, j].copy(); arg = -np.ones(S, int)
            if len(L):
                rel = Sa[:, L] / Sa[:, j:j + 1]
                qf = np.minimum(sc.q[:, L] + sc.fat[:, L - j], 0.95)
                v = w * (cumS[:, L] - cumS[:, j:j + 1]) / Sa[:, j:j + 1] + rel * (1 + (1 - qf) * V[:, k - 1, L])
                i = v.argmax(1); vb = v[rows, i]
                upd = vb > best
                best[upd] = vb[upd]; arg[upd] = L[i[upd]]
            V[:, k, j] = best; choice[:, k, j] = arg
    # first ad from slot 0, audience 1, no fatigue
    Fstar = w * cumS[:, T].copy(); first = -np.ones(S, int)
    if K > 0 and len(al):
        v = w * cumS[:, al] + Sa[:, al] * (1 + (1 - np.minimum(sc.q[:, al], 0.95)) * V[:, K - 1, al])
        i = v.argmax(1); vb = v[rows, i]
        upd = vb > Fstar
        Fstar[upd] = vb[upd]; first[upd] = al[i[upd]]
    sc._V[key] = (V, choice, Fstar, first)
    return sc._V[key]


def dp_plans(sc: Scen, K: int, lam: float = LAM):
    V, choice, Fstar, first = scenario_dp(sc, K, lam)
    plans = []
    for s in range(sc.S):
        ads, j, k = [], first[s], K - 1
        while j >= 0:
            ads.append(int(j))
            j = choice[s, k, j] if k > 0 else -1
            k -= 1
        plans.append(ads)
    return plans


# ---------------------------------------------------------------- evaluation
def eval_plan(sc: Scen, ads, lam: float = LAM):
    """F_s(ads) for every scenario s (vector of length S). Equal to model.evaluate(...)['obj']."""
    T, w = sc.T, lam / sc.T
    Sa, cumS = sc.Sa, sc.cumS
    P = np.zeros(sc.S); a = np.ones(sc.S); j = 0; prev = None
    for l in sorted(ads):
        r = Sa[:, l] / Sa[:, j]
        P += a * (w * (cumS[:, l] - cumS[:, j]) / Sa[:, j] + r)
        qf = sc.q[:, l] + (sc.fat[:, l - prev] if prev is not None else 0.0)
        a = a * r * (1 - np.minimum(qf, 0.95))
        j = prev = l
    P += a * w * (cumS[:, T] - cumS[:, j]) / Sa[:, j]
    return P


def make_agg(kind, sc: Scen, Fstar=None):
    """Aggregator mapping per-scenario values (..., S) to a scalar objective (to maximise)."""
    if kind == "exp":
        p = sc.p
        return lambda v: v @ p
    if kind == "maxmin":
        return lambda v: v.min(-1)
    if kind == "regret":            # min_s F_s/F_s*  (maximising it = minimising the worst relative regret)
        inv = 1.0 / Fstar
        return lambda v: (v * inv).min(-1)
    raise ValueError(kind)


def feasible_slots(sc, ads, K):
    """Slots where one more ad can be added."""
    if len(ads) >= K:
        return []
    ok = sc.allowed.copy()
    for a in ads:
        ok[max(0, a - sc.g + 1):a + sc.g] = False
    return list(np.where(ok)[0])


def local_search(sc, K, agg, starts, lam=LAM, max_iter=200):
    """Best-improvement local search with add / drop / move-one-ad moves, multi-start."""
    best_val, best_plan = -np.inf, []
    seen = set()
    for st in starts:
        cur = tuple(sorted(st))
        if cur in seen:
            continue
        seen.add(cur)
        cv = agg(eval_plan(sc, cur, lam))
        for _ in range(max_iter):
            cands = []
            for i in range(len(cur)):
                rest = cur[:i] + cur[i + 1:]
                cands.append(rest)
                for t in feasible_slots(sc, list(rest), K):
                    if t != cur[i]:
                        cands.append(tuple(sorted(rest + (int(t),))))
            for t in feasible_slots(sc, list(cur), K):
                cands.append(tuple(sorted(cur + (int(t),))))
            if not cands:
                break
            vals = np.array([agg(eval_plan(sc, c, lam)) for c in cands])
            i = int(vals.argmax())
            if vals[i] > cv + 1e-12:
                cur, cv = cands[i], vals[i]
                seen.add(cur)
            else:
                break
        if cv > best_val:
            best_val, best_plan = cv, list(cur)
    return best_plan, best_val


# ---------------------------------------------------------------- B2: exact branch and bound
def bnb(sc: Scen, K: int, kind="exp", lam=LAM, incumbent=None, tol=1e-9, node_limit=2_000_000, time_limit=600):
    """Exact DFS branch and bound over placements (ads chosen in time order).

    Node = (j, k, P, a): last ad at j, k ads still allowed, P_s = value collected so far (watch before j,
    impressions up to and including j), a_s = audience just after the ad at j.
    UB(node) = agg(P + a * V_s(k, j)),   V_s = per-scenario optimal value-to-go (scenario_dp).
    The bound is valid for every aggregator that is monotone in each scenario value (mean, min, min of ratios).
    Returns dict(plan, val, bound, gap, nodes, time, optimal).
    """
    t0 = time.perf_counter()
    V, _, Fstar, _ = scenario_dp(sc, K, lam)
    agg = make_agg(kind, sc, Fstar)
    T, g, w = sc.T, sc.g, lam / sc.T
    Sa, cumS, q, fat = sc.Sa, sc.cumS, sc.q, sc.fat
    al = sc.allowed_idx
    if incumbent is None:
        incumbent = []
    inc_plan = list(incumbent); inc = agg(eval_plan(sc, inc_plan, lam))
    root_bound = agg(Fstar)
    # stack entries: (bound, j, k, P, a, ads)
    stack = [(root_bound, -1, K, np.zeros(sc.S), np.ones(sc.S), ())]
    nodes = 0
    thr = lambda: inc + tol * abs(inc)
    limited = False
    while stack:
        ub, j, k, P, a, ads = stack.pop()
        if ub <= thr():
            continue
        nodes += 1
        if nodes > node_limit or time.perf_counter() - t0 > time_limit:
            stack.append((ub, j, k, P, a, ads)); limited = True
            break
        # leaf: stop here (no more ads)
        jj = max(j, 0)
        leafv = P + a * w * (cumS[:, T] - cumS[:, jj]) / Sa[:, jj]
        lv = agg(leafv)
        if lv > inc:
            inc, inc_plan = lv, list(ads)
        if k == 0:
            continue
        if j < 0:
            L = al
            if not len(L):
                continue
            rel = Sa[:, L]
            Pn = P[:, None] + a[:, None] * (w * cumS[:, L] + rel)
            qf = np.minimum(q[:, L], 0.95)
        else:
            L = al[al >= j + g]
            if not len(L):
                continue
            rel = Sa[:, L] / Sa[:, j:j + 1]
            Pn = P[:, None] + a[:, None] * (w * (cumS[:, L] - cumS[:, j:j + 1]) / Sa[:, j:j + 1] + rel)
            qf = np.minimum(q[:, L] + fat[:, L - j], 0.95)
        an = a[:, None] * rel * (1 - qf)
        ubs = agg((Pn + an * V[:, k - 1, L]).T)              # (len L,)
        keep = np.where(ubs > thr())[0]
        keep = keep[np.argsort(ubs[keep])]                    # ascending: best popped first
        for i in keep:
            stack.append((ubs[i], int(L[i]), k - 1, Pn[:, i], an[:, i], ads + (int(L[i]),)))
    open_bound = max([e[0] for e in stack], default=-np.inf) if limited else -np.inf
    bound = max(inc, open_bound)
    return dict(plan=sorted(inc_plan), val=inc, bound=bound, gap=(bound - inc) / abs(inc), nodes=nodes,
                time=time.perf_counter() - t0, optimal=not limited, root_bound=root_bound)


def solve(sc: Scen, K, kind="exp", lam=LAM, extra_starts=(), ls=True, **kw):
    """Local search incumbent (multi-start from every scenario's DP plan + extra starts) then exact B&B."""
    t0 = time.perf_counter()
    V, _, Fstar, _ = scenario_dp(sc, K, lam)
    agg = make_agg(kind, sc, Fstar)
    starts = [list(s) for s in extra_starts] + dp_plans(sc, K, lam)
    if ls:
        # rank starts by objective, keep the 8 best distinct ones for local search
        uniq = list({tuple(sorted(s)): None for s in starts})
        vals = [agg(eval_plan(sc, s, lam)) for s in uniq]
        order = np.argsort(vals)[::-1][:8]
        inc, incv = local_search(sc, K, agg, [list(uniq[i]) for i in order], lam)
    else:
        vals = [agg(eval_plan(sc, s, lam)) for s in starts]
        inc = starts[int(np.argmax(vals))]; incv = max(vals)
    t_ls = time.perf_counter() - t0
    r = bnb(sc, K, kind, lam, incumbent=inc, **kw)
    r["ls_val"] = incv; r["ls_time"] = t_ls; r["ls_plan"] = sorted(inc)
    r["time_total"] = time.perf_counter() - t0
    return r


# ---------------------------------------------------------------- B1: scenario McCormick MILP
def solve_milp_scen(sc: Scen, K, kind="exp", lam=LAM, time_limit=300):
    """Scenario MILP: shared binaries x_t, per-scenario y^s, z^s = y^s x, w^s_{t,d} = z^s_t x_{t-d}.

    kind='exp':    max sum_s p_s F_s(x)
    kind='regret': max tau  s.t. tau <= F_s(x)/F_s*  for all s
    kind='maxmin': max tau  s.t. tau <= F_s(x)       for all s
    F_s(x) = sum_t z^s_t + (lam/T) sum_t (y^s_t - q^s_t z^s_t - sum_d phi^s_d w^s_{t,d}).
    """
    from scipy.optimize import milp, LinearConstraint, Bounds
    from scipy.sparse import coo_matrix
    T, g, G, S = sc.T, sc.g, sc.G, sc.S
    w = lam / T
    D = list(range(g, G))
    pairs = [(t, d) for t in range(T) for d in D if t - d >= 0]
    nb = 2 * T + 1 + len(pairs)                       # per-scenario block: y(0..T), z(0..T-1), w(pairs)
    off = lambda s: T + s * nb
    iy = lambda s, t: off(s) + t
    iz = lambda s, t: off(s) + T + 1 + t
    pidx = {pd: i for i, pd in enumerate(pairs)}
    iw = lambda s, i: off(s) + 2 * T + 1 + i
    itau = T + S * nb
    n = itau + 1
    R, C, Vv, lo, hi = [], [], [], [], []
    r = [0]

    def add(coef, l, u):
        for j, v in coef.items():
            R.append(r[0]); C.append(j); Vv.append(v)
        lo.append(l); hi.append(u); r[0] += 1

    if kind != "exp":
        V_, _, Fstar, _ = scenario_dp(sc, K, lam)
    Fcoef = []                                        # linear objective F_s as dict
    for s in range(S):
        qs, fs = sc.q[s], sc.fat[s]
        f = {}
        for t in range(T):
            f[iz(s, t)] = f.get(iz(s, t), 0) + 1 - w * qs[t]
            f[iy(s, t)] = f.get(iy(s, t), 0) + w
        for (t, d), i in pidx.items():
            f[iw(s, i)] = -w * fs[d]
        Fcoef.append(f)
        add({iy(s, 0): 1}, 1, 1)
        for t in range(T):
            ft = 1 - sc.h[s, t]
            coef = {iy(s, t + 1): 1, iy(s, t): -ft, iz(s, t): ft * qs[t]}
            for d in D:
                if (t, d) in pidx:
                    coef[iw(s, pidx[(t, d)])] = ft * fs[d]
            add(coef, 0, 0)
            add({iz(s, t): 1, iy(s, t): -1}, -np.inf, 0)
            add({iz(s, t): 1, t: -1}, -np.inf, 0)
            add({iz(s, t): 1, iy(s, t): -1, t: -1}, -1, np.inf)
        for (t, d), i in pidx.items():
            add({iw(s, i): 1, iz(s, t): -1}, -np.inf, 0)
            add({iw(s, i): 1, t - d: -1}, -np.inf, 0)
            add({iw(s, i): 1, iz(s, t): -1, t - d: -1}, -1, np.inf)
    add({t: 1 for t in range(T)}, -np.inf, K)
    for t in range(T):
        add({u: 1 for u in range(t, min(T, t + g))}, -np.inf, 1)
    c = np.zeros(n)
    if kind == "exp":
        for s in range(S):
            for j, v in Fcoef[s].items():
                c[j] -= sc.p[s] * v
    else:
        c[itau] = -1
        for s in range(S):
            scale = 1.0 / Fstar[s] if kind == "regret" else 1.0
            coef = {j: -v * scale for j, v in Fcoef[s].items()}
            coef[itau] = 1
            add(coef, -np.inf, 0)
    A = coo_matrix((Vv, (R, C)), shape=(r[0], n)).tocsr()
    lb = np.zeros(n); ub = np.ones(n)
    ub[:T] = sc.allowed.astype(float)
    lb[itau], ub[itau] = (-np.inf, np.inf) if kind != "exp" else (0, 0)
    integ = np.zeros(n); integ[:T] = 1
    t0 = time.perf_counter()
    res = milp(c, constraints=LinearConstraint(A, lo, hi), bounds=Bounds(lb, ub), integrality=integ,
               options={"time_limit": time_limit, "disp": False})
    el = time.perf_counter() - t0
    if res.x is None:
        return dict(plan=None, val=np.nan, time=el, status=res.status, gap=np.nan, nvars=n, nrows=r[0])
    ads = [t for t in range(T) if res.x[t] > 0.5]
    return dict(plan=ads, val=-res.fun, time=el, status=res.status, gap=getattr(res, "mip_gap", np.nan),
                nvars=n, nrows=r[0])
