"""Extended (generalized-flow) formulation of the ad-placement DP, Lagrangian bounds and side constraints.

Track "ext_flow". Library only; experiments live in ext_flow_run.py, figures in ext_flow_figs.py.
Nothing in model.py is modified: we import from it.

Graph. Nodes are "an ad of a given type is placed at slot l, in layer L" (layer = number of mid-rolls used
so far, and for the joint sponsor problem whether the sponsor read has happened). A source (no ad yet, slot 0,
audience 1) and a sink (end of video). f_a = audience just after the ad at the tail of arc a (1 for the source).
For an arc j -> l with ad type multiplier m:
    imp_a   = S_l / S_j                          (impressions of the ad at l, per unit f_a)
    watch_a = (cumS_l - cumS_j) / (S_j T)        (watch time on slots j..l-1, per unit f_a)
    gain_a  = S_l / S_j * (1 - min(.95, m q_at(l, j)))
    c_a     = imp_a + lam * watch_a
Sink arc j -> end: watch_a = (cumS_T - cumS_j)/(S_j T), gain 0.
Constraints: outflow(source) = 1, outflow(v) = sum_{a into v} gain_a f_a, f >= 0.
"""
import sys, pathlib, time
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from model import *                                     # noqa: F401,F403
from scipy.optimize import linprog, milp, LinearConstraint, Bounds
from scipy import sparse
from scipy.sparse.csgraph import breadth_first_order

LAM = 10.0


def budget(inst):            # same rule as experiments.budget (copied so we never import experiments.py, which mkdirs/writes)
    return int(min(8, max(1, inst.duration // 240)))


def survival(inst):
    T = inst.T
    S = np.concatenate([[1.0], np.cumprod(1 - inst.h)])
    cumS = np.concatenate([[0.0], np.cumsum(S[:T])])
    return S, cumS


def qmatrix(inst):
    """Q[j, l] = q_at(inst, l, j) for all j < l (fatigue included); Q0[l] = q_at(inst, l, None)."""
    T = inst.T
    j = np.arange(T)[:, None]; l = np.arange(T)[None, :]
    d = l - j
    Q = np.repeat(inst.q[None, :], T, 0).copy()
    m = (d >= inst.g) & (d < inst.G)
    Q[m] += inst.phi_d[(d - inst.g)[m]]
    return np.minimum(Q, 0.95), np.minimum(inst.q, 0.95)


# ------------------------------------------------------------------ joint evaluator (mid-rolls + one sponsor read)
def evaluate_joint(inst, ads, spons, lam, mult=1.5):
    """Like model.evaluate, but `spons` (slot or None) is a sponsor read: an ad event whose abandonment is
    min(.95, mult * q_at). It counts as the previous ad for fatigue, and its reach counts in the objective."""
    ev = sorted([(int(a), 1.0) for a in ads] + ([(int(spons), mult)] if spons is not None else []))
    m_at = dict(ev)
    y, prev, imp, watch, reach_s = 1.0, None, 0.0, 0.0, 0.0
    for t in range(inst.T):
        if t in m_at:
            imp += y
            if spons is not None and t == spons:
                reach_s = y
            y *= 1 - min(0.95, m_at[t] * q_at(inst, t, prev))
            prev = t
        watch += y
        y *= 1 - inst.h[t]
    watch /= inst.T
    return {"obj": imp + lam * watch, "impressions": imp, "watch": watch, "sponsor_reach": reach_s}


def sponsor_window(inst, minutes=1.0):
    """Allowed slots within +-minutes of the creator's first sponsor read (clamped into the allowed range)."""
    if not inst.sponsor:
        return None
    s = inst.sponsor[0]
    r = int(round(minutes * 60 / inst.dt))
    allowed = np.where(inst.allowed)[0]
    c = min(max(s, allowed[0]), allowed[-1])
    win = np.zeros(inst.T, bool)
    win[max(0, c - r):min(inst.T, c + r + 1)] = True
    return win & inst.allowed


# ------------------------------------------------------------------ graph
class Graph:
    pass


def build_graph(inst, K, lam, window=None, mult=1.5, unbudgeted=False, ad_value=1.0):
    """Layered DAG.
    window=None: layers M_k (k = 1..K mid-rolls placed).
    window=mask: layers M_{k,0} (sponsor not yet read), P_k (sponsor read at this node, k mid-rolls before it),
                 M_{k,1}; only sponsor-done layers connect to the sink.
    unbudgeted=True: one mid-roll layer with self-transitions (K ignored) -> the O(T^2) graph.
    ad_value: multiplier on impression value (used by the audience-weighted Lagrangian, ad_value = 1 - mu)."""
    T, g = inst.T, inst.g
    S, cumS = survival(inst)
    Q, Q0 = qmatrix(inst)
    allowed = inst.allowed
    layers = []          # (name, mask, mult, terminal)
    trans = []           # (from, to)
    if window is None:
        if unbudgeted:
            layers.append(("M", allowed, 1.0, True)); trans += [("src", "M"), ("M", "M")]
        else:
            for k in range(1, K + 1):
                layers.append((("M", k), allowed, 1.0, True))
                trans.append(("src", ("M", 1)) if k == 1 else (("M", k - 1), ("M", k)))
        src_terminal = True
    else:
        for k in range(0, K + 1):
            if k >= 1:
                layers.append((("M", k, 0), allowed, 1.0, False))
                layers.append((("M", k, 1), allowed, 1.0, True))
            layers.append((("P", k), window, mult, True))
        trans.append(("src", ("M", 1, 0))); trans.append(("src", ("P", 0)))
        for k in range(1, K + 1):
            trans.append((("M", k, 0), ("P", k)))
            if k < K:
                trans.append((("M", k, 0), ("M", k + 1, 0)))
                trans.append((("M", k, 1), ("M", k + 1, 1)))
        for k in range(0, K):
            trans.append((("P", k), ("M", k + 1, 1)))
        src_terminal = False
    # nodes: 0 = source, 1 = sink, then (layer, position)
    node_pos, node_mult, node_layer = [-1, T], [1.0, 0.0], ["src", "sink"]
    lid = {}
    for name, mask, m, term in layers:
        pos = np.where(mask)[0]
        lid[name] = (len(node_pos), pos)
        node_pos += list(pos); node_mult += [m] * len(pos); node_layer += [name] * len(pos)
    node_pos = np.array(node_pos); node_mult = np.array(node_mult)
    lmult = {name: m for name, _, m, _ in layers}
    tails, heads, C, GN, IMP, WAT, U = [], [], [], [], [], [], []

    def arcs(tail_ids, tail_pos, head_ids, head_pos, m, from_src, tail_m):
        if from_src:
            J = np.zeros(len(head_pos), int); L = head_pos; ti = np.zeros(len(head_pos), int); hi = head_ids
            q = np.minimum(0.95, m * Q0[L]); u = np.ones(len(L))
        else:
            jj, ll = np.meshgrid(np.arange(len(tail_pos)), np.arange(len(head_pos)), indexing="ij")
            ok = head_pos[ll] - tail_pos[jj] >= g
            jj, ll = jj[ok], ll[ok]
            J, L, ti, hi = tail_pos[jj], head_pos[ll], tail_ids[jj], head_ids[ll]
            q = np.minimum(0.95, m * Q[J, L])
            u = S[J] * (1 - np.minimum(0.95, tail_m * Q0[J]))
        rel = S[L] / S[J]
        wat = (cumS[L] - cumS[J]) / (S[J] * T)
        tails.append(ti); heads.append(hi); IMP.append(rel); WAT.append(wat)
        GN.append(rel * (1 - q)); C.append(ad_value * rel + lam * wat); U.append(u)

    for a, b in trans:
        b0, bpos = lid[b]; bids = b0 + np.arange(len(bpos))
        if a == "src":
            arcs(None, None, bids, bpos, lmult[b], True, None)
        else:
            a0, apos = lid[a]; aids = a0 + np.arange(len(apos))
            arcs(aids, apos, bids, bpos, lmult[b], False, lmult[a])
    # sink arcs
    term_ids = [0] if src_terminal else []
    for name, mask, m, term in layers:
        if term:
            a0, apos = lid[name]; term_ids += list(a0 + np.arange(len(apos)))
    term_ids = np.array(term_ids, int)
    J = np.where(term_ids == 0, 0, node_pos[term_ids])
    wat = (cumS[T] - cumS[J]) / (S[J] * T)
    u = np.where(term_ids == 0, 1.0, S[J] * (1 - np.minimum(0.95, node_mult[term_ids] * Q0[np.clip(J, 0, T - 1)])))
    tails.append(term_ids); heads.append(np.ones(len(term_ids), int)); IMP.append(np.zeros(len(J)))
    WAT.append(wat); GN.append(np.zeros(len(J))); C.append(lam * wat); U.append(u)
    G = Graph()
    G.tail = np.concatenate(tails).astype(int); G.head = np.concatenate(heads).astype(int)
    G.c = np.concatenate(C); G.gain = np.concatenate(GN); G.imp = np.concatenate(IMP)
    G.watch = np.concatenate(WAT); G.U = np.concatenate(U)
    G.n = len(node_pos); G.pos = node_pos; G.mult = node_mult; G.layer = node_layer
    G.W0 = cumS[T] / T; G.T = T
    _prune(G)
    return G


def _prune(G):
    """Drop nodes not reachable from the source or not reaching the sink, then renumber."""
    A = sparse.csr_matrix((np.ones(len(G.tail)), (G.tail, G.head)), shape=(G.n, G.n))
    fwd = np.zeros(G.n, bool); fwd[breadth_first_order(A, 0, directed=True, return_predecessors=False)] = True
    bwd = np.zeros(G.n, bool); bwd[breadth_first_order(A.T.tocsr(), 1, directed=True, return_predecessors=False)] = True
    keep = fwd & bwd
    ka = keep[G.tail] & keep[G.head]
    new = -np.ones(G.n, int); new[keep] = np.arange(keep.sum())
    for f in ("tail", "head", "c", "gain", "imp", "watch", "U"):
        setattr(G, f, getattr(G, f)[ka])
    G.tail, G.head = new[G.tail], new[G.head]
    G.pos = G.pos[keep]; G.mult = G.mult[keep]; G.layer = [l for l, k in zip(G.layer, keep) if k]
    G.n = int(keep.sum())
    # sort arcs by tail position (topological: positions strictly increase along arcs)
    order = np.lexsort((G.tail, G.pos[G.tail]))
    for f in ("tail", "head", "c", "gain", "imp", "watch", "U"):
        setattr(G, f, getattr(G, f)[order])
    G.m = len(G.tail)


def flow_matrix(G):
    """Rows = non-sink nodes (sink is node 1): out(v) - sum gain*in(v) = b_v."""
    rows = np.arange(G.n) != 1
    ridx = -np.ones(G.n, int); ridx[rows] = np.arange(rows.sum())
    ar = np.arange(G.m)
    r1, c1, v1 = ridx[G.tail], ar, np.ones(G.m)
    hm = G.head != 1
    r2, c2, v2 = ridx[G.head[hm]], ar[hm], -G.gain[hm]
    A = sparse.csr_matrix((np.concatenate([v1, v2]), (np.concatenate([r1, r2]), np.concatenate([c1, c2]))),
                          shape=(rows.sum(), G.m))
    b = np.zeros(rows.sum()); b[ridx[0]] = 1.0
    return A, b, ridx


def path_from_arcs(G, used):
    """Follow arcs with used[a] > 0.5 (or argmax) from the source; return (midroll slots, sponsor slot)."""
    out = {}
    for a in np.where(used > 1e-9)[0]:
        if G.tail[a] not in out or used[a] > used[out[G.tail[a]]]:
            out[G.tail[a]] = a
    v, ads, sp = 0, [], None
    while v != 1:
        a = out[v]; v = G.head[a]
        if v != 1:
            if G.layer[v][0] == "P":
                sp = int(G.pos[v])
            else:
                ads.append(int(G.pos[v]))
    return ads, sp


def solve_flow_lp(G, extra_ub=None):
    """max c f  s.t. generalized flow conservation (+ optional extra <= rows). Returns value, f, seconds."""
    A, b, _ = flow_matrix(G)
    kw = {}
    if extra_ub is not None:
        kw = dict(A_ub=extra_ub[0], b_ub=extra_ub[1])
    t0 = time.perf_counter()
    res = linprog(-G.c, A_eq=A, b_eq=b, bounds=(0, None), method="highs-ds", **kw)
    el = time.perf_counter() - t0
    return -res.fun, res.x, el, res


def solve_flow_milp(G, watch_min=None, time_limit=60, relax=False):
    """Path-selecting MILP: f (continuous) and z (binary) per arc.
    generalized flow on f; unit flow on z; f_a <= U_a z_a; optional sum watch_a f_a >= watch_min."""
    A, b, ridx = flow_matrix(G)
    rows = A.shape[0]
    ar = np.arange(G.m)
    hm = G.head != 1
    B = sparse.csr_matrix((np.concatenate([np.ones(G.m), -np.ones(hm.sum())]),
                           (np.concatenate([ridx[G.tail], ridx[G.head[hm]]]), np.concatenate([ar, ar[hm]]))),
                          shape=(rows, G.m))
    Z = sparse.csr_matrix((rows, G.m))
    I = sparse.identity(G.m, format="csr")
    cons = [LinearConstraint(sparse.hstack([A, Z]).tocsr(), b, b),
            LinearConstraint(sparse.hstack([Z, B]).tocsr(), b, b),
            LinearConstraint(sparse.hstack([I, -sparse.diags(G.U)]).tocsr(), -np.inf, 0)]
    if watch_min is not None:
        cons.append(LinearConstraint(np.concatenate([G.watch, np.zeros(G.m)])[None, :], watch_min, np.inf))
    c = np.concatenate([-G.c, np.zeros(G.m)])
    integ = np.concatenate([np.zeros(G.m), np.zeros(G.m) if relax else np.ones(G.m)])
    t0 = time.perf_counter()
    res = milp(c, constraints=cons, bounds=Bounds(0, np.concatenate([np.full(G.m, np.inf), np.ones(G.m)])),
               integrality=integ, options={"time_limit": time_limit, "disp": False})
    el = time.perf_counter() - t0
    if res.x is None:
        return None, None, None, el, res
    ads, sp = path_from_arcs(G, res.x[G.m:] if not relax else res.x[:G.m])
    return -res.fun, ads, sp, el, res


def graph_dp(G, c=None):
    """Bellman recursion on the DAG: V(v) = max_a (c_a + gain_a V(head_a)); V(sink) = 0.
    This is exactly the dual (value-function) LP of the flow LP, solved by back-substitution."""
    c = G.c if c is None else c
    V = np.full(G.n, -np.inf); V[1] = 0.0
    best = -np.ones(G.n, int)
    tp = G.pos[G.tail]
    # arcs are sorted by tail position; process positions descending
    bounds = np.flatnonzero(np.diff(tp)) + 1
    starts = np.concatenate([[0], bounds]); ends = np.concatenate([bounds, [G.m]])
    for s, e in zip(starts[::-1], ends[::-1]):
        val = c[s:e] + G.gain[s:e] * np.where(G.head[s:e] == 1, 0.0, V[G.head[s:e]])
        tl = G.tail[s:e]
        o = np.lexsort((-val, tl))                       # per tail, best first
        first = np.concatenate([[True], tl[o][1:] != tl[o][:-1]])
        V[tl[o][first]] = val[o][first]; best[tl[o][first]] = s + o[first]
    used = np.zeros(G.m); v = 0
    while v != 1:
        a = best[v]; used[a] = 1; v = G.head[a]
    ads, sp = path_from_arcs(G, used)
    return V[0], ads, sp, used


# ------------------------------------------------------------------ DP for all budgets at once (vectorised solve_dp)
def dp_all_budgets(inst, Kmax, lam):
    """OPT(n) for n = 0..Kmax (at most n ads). Same recursion as model.solve_dp, vectorised over (j, l)."""
    T, w = inst.T, lam / inst.T
    S, cumS = survival(inst)
    Q, Q0 = qmatrix(inst)
    j = np.arange(T)[:, None]; l = np.arange(T)[None, :]
    ok = inst.allowed[None, :] & (l >= j + inst.g)
    base = w * (cumS[T] - cumS[:T]) / S[:T]
    A = w * (cumS[None, :T] - cumS[:T, None]) / S[:T, None]
    R = S[None, :T] / S[:T, None]
    V = base.copy()
    al = np.where(inst.allowed)[0]
    opt = [w * cumS[T]]
    for k in range(1, Kmax + 1):
        # first ad given k ads total uses V with k-1 left
        first = w * cumS[al] + S[al] * (1 + (1 - Q0[al]) * V[al])
        opt.append(max(w * cumS[T], first.max()))
        M = np.where(ok, A + R * (1 + (1 - Q) * V[None, :]), -np.inf)
        V = np.maximum(base, M.max(1))
    return np.array(opt)


def max_ads(inst):
    al = np.where(inst.allowed)[0]
    return int((al[-1] - al[0]) // inst.g + 1) if len(al) else 0


def concave_envelope_at(vals, K):
    """Upper concave envelope of points (n, vals[n]) evaluated at K  ==  min_mu>=0 max_n (vals[n] - mu n) + mu K
    for nondecreasing vals (LP duality). Also returns the minimising mu."""
    n = np.arange(len(vals))
    best, mu_best = vals[K], 0.0
    # envelope at K = max over a<=K<=b of the chord value
    env = vals[K]
    for a in range(0, K + 1):
        for b in range(K, len(vals)):
            if a == b:
                continue
            v = vals[a] + (vals[b] - vals[a]) * (K - a) / (b - a)
            env = max(env, v)
    return env


def dual_by_bisection(vals, K, iters=100):
    """min_mu [max_n (vals[n] - mu n) + mu K] by bisection on the subgradient K - n*(mu)."""
    n = np.arange(len(vals))
    L = lambda mu: (vals - mu * n).max() + mu * K
    lo, hi = 0.0, max(1.0, float(np.max(np.diff(vals))) + 1.0) if len(vals) > 1 else 1.0
    for _ in range(iters):
        mid = (lo + hi) / 2
        nstar = n[np.argmax(vals - mid * n - 1e-12 * n)]   # tie-break to fewest ads
        if nstar > K:
            lo = mid
        else:
            hi = mid
    cands = [L(lo), L(hi)]
    return min(cands), (lo if cands[0] <= cands[1] else hi)


def weighted_lagrangian(inst, K, lam, iters=60):
    """O(T^2)-per-mu bound: relax  sum_t y_t x_t <= K  (impressions <= K, implied by #ads <= K since y <= 1).
    L'(mu) = max over gap-feasible plans (no budget) of (1-mu) imp + lam watch; bound = min_mu L'(mu) + mu K.
    Penalty scales with audience, so the unbudgeted DP's scaling trick still holds. Golden-section on [0,1]."""
    def Lp(mu):
        G = build_graph(inst, K, lam, unbudgeted=True, ad_value=1 - mu)
        v, ads, _, _ = graph_dp(G)
        return v + mu * K, ads
    a, b = 0.0, 1.0
    gr = (np.sqrt(5) - 1) / 2
    x1, x2 = b - gr * (b - a), a + gr * (b - a)
    f1, f2 = Lp(x1)[0], Lp(x2)[0]
    for _ in range(iters):
        if f1 <= f2:
            b, x2, f2 = x2, x1, f1; x1 = b - gr * (b - a); f1 = Lp(x1)[0]
        else:
            a, x1, f1 = x1, x2, f2; x2 = a + gr * (b - a); f2 = Lp(x2)[0]
    vals = [Lp(0.0)[0], Lp(1.0)[0], f1, f2]
    return min(vals)


# ------------------------------------------------------------------ Lagrangian of the watch-time constraint (C1)
def lagrangian_watch(inst, K, lam, watch_min, iters=50):
    """D(nu) = max_p [obj(p) + nu (watch(p) - watch_min)] = DP with lam + nu, minus nu*watch_min.
    Bisection on nu; primal = best feasible DP plan seen (repair: nu -> large gives the no-ad plan, always feasible).
    Returns dual bound, best feasible plan, its evaluate() objective, nu*, #DP calls."""
    G0 = build_graph(inst, K, lam)

    def D(nu):
        v, ads, _, _ = graph_dp(G0, c=G0.c + nu * G0.watch)
        return v - nu * watch_min, ads
    best_plan, best_val, calls = [], evaluate(inst, [], lam)["obj"], 0
    dual = np.inf

    def consider(ads):
        nonlocal best_plan, best_val
        e = evaluate(inst, ads, lam)
        if e["watch"] >= watch_min - 1e-12 and feasible(inst, ads, K) and e["obj"] > best_val:
            best_plan, best_val = ads, e["obj"]
        return e["watch"]
    d0, a0 = D(0.0); calls += 1; dual = min(dual, d0)
    if consider(a0) >= watch_min - 1e-12:
        return d0, a0, evaluate(inst, a0, lam)["obj"], 0.0, calls
    lo, hi = 0.0, 1.0
    while True:                                   # find nu with a feasible maximiser
        d, a = D(hi); calls += 1; dual = min(dual, d)
        if consider(a) >= watch_min - 1e-12:
            break
        lo, hi = hi, hi * 2
    for _ in range(iters):
        mid = (lo + hi) / 2
        d, a = D(mid); calls += 1; dual = min(dual, d)
        if consider(a) >= watch_min - 1e-12:
            hi = mid
        else:
            lo = mid
    return dual, best_plan, best_val, hi, calls


# ------------------------------------------------------------------ McCormick MILP with side constraints (copy of model.solve_milp, extended)
def mccormick_side(inst, K, lam, watch_min=None, window=None, mult=1.5, time_limit=60, relax=False):
    """model.solve_milp's McCormick MILP plus (C1) sum_t a_t / T >= watch_min and/or (C2) a sponsor read s_t
    in `window` (sum s = 1, abandonment mult*q, counts as an event for gap and fatigue, reach counts in obj).
    With watch_min=None and window=None it is the same model as solve_milp (checked in the run script)."""
    T, g, G = inst.T, inst.g, inst.G
    D = list(range(g, G))
    w = lam / T
    has_s = window is not None
    wslots = np.where(window)[0] if has_s else np.array([], int)
    # variable indices
    n = 0
    def alloc(k):
        nonlocal n
        r = np.arange(n, n + k); n += k; return r
    X = alloc(T); Y = alloc(T + 1); ZX = alloc(T)
    SS = dict(zip(wslots, alloc(len(wslots)))); ZS = dict(zip(wslots, alloc(len(wslots))))
    pairs = [(t, d) for t in range(T) for d in D if t - d >= 0]
    WX = dict(zip(pairs, alloc(len(pairs))))
    spairs = [(t, d) for t in wslots for d in D if t - d >= 0]
    WS = dict(zip(spairs, alloc(len(spairs))))
    e_of = lambda t: [(X[t], 1.0)] + ([(SS[t], 1.0)] if t in SS else [])
    c = np.zeros(n)
    rows, lo, hi = [], [], []
    def add(coef, l, u):
        rows.append(coef); lo.append(l); hi.append(u)
    # a_t = y_t - q_t zx_t - m q_t zs_t - sum_d phi_d (wx_td + m ws_td)
    def a_coef(t):
        co = {Y[t]: 1.0, ZX[t]: -inst.q[t]}
        if t in ZS:
            co[ZS[t]] = -mult * inst.q[t]
        for d in D:
            if (t, d) in WX:
                co[WX[(t, d)]] = -inst.phi_d[d - g]
            if (t, d) in WS:
                co[WS[(t, d)]] = -mult * inst.phi_d[d - g]
        return co
    for t in range(T):
        c[ZX[t]] -= 1
        if t in ZS:
            c[ZS[t]] -= 1
        for k, v in a_coef(t).items():
            c[k] -= w * v
    add({Y[0]: 1}, 1, 1)
    for t in range(T):
        f = 1 - inst.h[t]
        co = {k: -f * v for k, v in a_coef(t).items()}; co[Y[t + 1]] = 1.0
        add(co, 0, 0)
        for zv, bv in [(ZX[t], X[t])] + ([(ZS[t], SS[t])] if t in ZS else []):
            add({zv: 1, Y[t]: -1}, -np.inf, 0)
            add({zv: 1, bv: -1}, -np.inf, 0)
            add({zv: 1, Y[t]: -1, bv: -1}, -1, np.inf)
    for dct, zsrc in ((WX, ZX), (WS, None)):
        for (t, d), i in dct.items():
            z = ZX[t] if zsrc is not None else ZS[t]
            add({i: 1, z: -1}, -np.inf, 0)
            co = {i: 1}
            for k, v in e_of(t - d):
                co[k] = -v
            add(co, -np.inf, 0)                           # w <= e_{t-d}
            co = {i: 1, z: -1}
            for k, v in e_of(t - d):
                co[k] = -v
            add(co, -1, np.inf)                           # w >= z - (1 - e_{t-d})
    add({X[t]: 1 for t in range(T)}, -np.inf, K)
    for t in range(T):
        co = {}
        for u in range(t, min(T, t + g)):
            for k, v in e_of(u):
                co[k] = v
        add(co, -np.inf, 1)
    if has_s:
        add({SS[t]: 1 for t in wslots}, 1, 1)
    if watch_min is not None:
        co = {}
        for t in range(T):
            for k, v in a_coef(t).items():
                co[k] = co.get(k, 0) + v / T
        add(co, watch_min, np.inf)
    ri, ci, vv = [], [], []
    for r, co in enumerate(rows):
        for k, v in co.items():
            ri.append(r); ci.append(k); vv.append(v)
    A = sparse.csr_matrix((vv, (ri, ci)), shape=(len(rows), n))
    lb = np.zeros(n); ub = np.ones(n)
    ub[X] = inst.allowed.astype(float)
    integ = np.zeros(n)
    if not relax:
        integ[X] = 1
        for i in SS.values():
            integ[i] = 1
    t0 = time.perf_counter()
    res = milp(c, constraints=LinearConstraint(A, lo, hi), bounds=Bounds(lb, ub), integrality=integ,
               options={"time_limit": time_limit, "disp": False})
    el = time.perf_counter() - t0
    if res.x is None:
        return None, None, None, el, res
    ads = [t for t in range(T) if res.x[X[t]] > 0.5]
    sp = next((int(t) for t in wslots if res.x[SS[t]] > 0.5), None)
    return -res.fun, ads, sp, el, res


# ------------------------------------------------------------------ exact C1 by Lagrangian path ranking (k best paths)
def kbest_values(G, c, k):
    """Top-k path values from every node (backward DP keeping k best; valid because gains are >= 0, so
    c_a + gain_a * v is monotone in the suffix value v). Returns per-node (values, arcs, ranks)."""
    out_idx = np.argsort(G.tail, kind="stable")
    starts = np.searchsorted(G.tail[out_idx], np.arange(G.n + 1))
    order = np.argsort(-G.pos, kind="stable")
    vals, arcs, ranks = [None] * G.n, [None] * G.n, [None] * G.n
    for v in order:
        if v == 1:
            continue
        A = out_idx[starts[v]:starts[v + 1]]
        cv, ca, cr = [], [], []
        for a in A:
            h = G.head[a]
            if h == 1:
                cv.append(np.array([c[a]])); ca.append(np.array([a])); cr.append(np.array([-1]))
            else:
                vh = vals[h]
                cv.append(c[a] + G.gain[a] * vh); ca.append(np.full(len(vh), a)); cr.append(np.arange(len(vh)))
        cv = np.concatenate(cv); ca = np.concatenate(ca); cr = np.concatenate(cr)
        if len(cv) > k:
            p = np.argpartition(-cv, k - 1)[:k]
            cv, ca, cr = cv[p], ca[p], cr[p]
        o = np.argsort(-cv, kind="stable")
        vals[v], arcs[v], ranks[v] = cv[o], ca[o], cr[o]
    return vals, arcs, ranks


def kbest_path(G, arcs, ranks, i):
    used = np.zeros(G.m); v, r = 0, i
    while v != 1:
        a = arcs[v][r]; used[a] = 1; r = ranks[v][r]; v = G.head[a]
    return path_from_arcs(G, used)


def ranked_watch(inst, K, lam, watch_min, k0=64, kmax=16384):
    """Exact resource-constrained path: Lagrangian multiplier nu* from bisection, then enumerate paths in
    decreasing Lagrangian value  obj + nu*(watch - watch_min)  until it drops below the best feasible objective.
    Every feasible path p satisfies obj(p) <= Lagrangian value(p), so stopping is a proof of optimality.
    Returns (value, plan, proven, paths enumerated, nu, dual bound)."""
    dual, plan, val, nu, _ = lagrangian_watch(inst, K, lam, watch_min)
    G = build_graph(inst, K, lam)
    c = G.c + nu * G.watch
    k = k0
    while True:
        vals, arcs, ranks = kbest_values(G, c, k)
        L = vals[0] - nu * watch_min
        for i in range(len(L)):
            if L[i] < val - 1e-10:
                return val, plan, True, i, nu, dual
            ads, _ = kbest_path(G, arcs, ranks, i)
            e = evaluate(inst, ads, lam)
            if e["watch"] >= watch_min - 1e-12 and feasible(inst, ads, K) and e["obj"] > val:
                val, plan = e["obj"], ads
        if len(L) < k or k >= kmax:
            return val, plan, len(L) < k, len(L), nu, dual
        k *= 4
