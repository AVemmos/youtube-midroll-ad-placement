"""Mid-roll ad placement model, exact solvers (DP and MILP) and baseline heuristics.

Time is split into T slots of equal length. An ad may start at the beginning of slot t (x_t = 1).

  y_t   audience at the start of slot t, before any ad      (y_0 = 1)
  a_t   audience that keeps watching after the ad decision:  a_t = y_t (1 - q_t x_t)
  y_t+1 = (1 - h_t) a_t                                       (natural drop-off during slot t)

  h_t  natural drop-off hazard; higher when the content is less interesting (heatmap)
  q_t  share of viewers who abandon the video when an ad starts at t. It is lower
       - when interesting content comes right after the ad ("cliffhanger" effect),
       - at a chapter boundary (natural break),
       - later in the video (viewers have sunk time into it),
       and higher if the previous ad was recent (ad fatigue).

  maximize   sum_t y_t x_t            (ad impressions; revenue up to a CPM factor)
           + lam * (1/T) sum_t a_t    (watch time, in "full views"; lam = value of a full view in ad impressions)
  subject to sum_t x_t <= K, at least g slots between ads, no ads in the first and last slots.
"""
from dataclasses import dataclass, field
import json, math, pathlib, time
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]


@dataclass
class Params:
    T: int = 100                # slots per video
    early_drop: float = 0.16    # share lost to the early "click-away" hazard (per minute, decays in ~1 min)
    steady: float = 0.9         # integrated steady hazard over the whole video -> about 35% finish, ~50% avg view duration
    beta: float = 1.0           # how strongly low interest raises natural drop-off
    q0: float = 0.05            # base abandonment when a mid-roll starts
    alpha: float = 1.5          # cliffhanger effect: interest of the next minute lowers abandonment (negative = "natural break" viewers)
    eta: float = 0.3            # discount on abandonment at a chapter boundary
    rho: float = 0.5            # sunk-cost discount: abandonment falls by up to rho by the end of the video
    phi: float = 0.06           # extra abandonment if the previous ad was exactly g_min minutes ago, fading to 0 at fatigue_min
    g_min: float = 2.0          # hard minimum minutes between ads
    fatigue_min: float = 4.0    # ads further apart than this cause no fatigue (must be <= 2 * g_min)
    lead_s: float = 60.0        # no ad in the first lead_s seconds
    tail_s: float = 30.0        # no ad in the last tail_s seconds


@dataclass
class Instance:
    vid: str
    title: str
    duration: float
    T: int
    dt: float                   # seconds per slot
    interest: np.ndarray        # I_t in [0, 1]
    h: np.ndarray               # natural hazard per slot
    q: np.ndarray               # base ad abandonment per slot (no fatigue)
    allowed: np.ndarray         # bool, ad may start at t
    g: int                      # min gap in slots
    G: int                      # fatigue window in slots (gap < G -> extra abandonment)
    phi_d: np.ndarray           # extra abandonment for gap d = g..G-1
    chapters: list = field(default_factory=list)   # chapter start slots
    sponsor: list = field(default_factory=list)    # creator sponsor segment start slots
    meta: dict = field(default_factory=dict)


def load_videos(path=None):
    path = path or ROOT / "data" / "videos.jsonl"
    return [json.loads(l) for l in open(path)]


def build(video, p: Params = Params()) -> Instance:
    T, D = p.T, float(video["duration"])
    dt = D / T
    mids = (np.arange(T) + 0.5) * dt
    # resample the heatmap onto our slot grid, smooth lightly, and drop the opening spike (everyone sees second 0)
    hm = np.array(video["heatmap"], dtype=float)
    hc = (hm[:, 0] + hm[:, 1]) / 2
    I = np.interp(mids, hc, hm[:, 2])
    I = np.convolve(np.pad(I, 2, mode="edge"), np.ones(5) / 5, mode="valid")
    I[mids < 0.03 * D] = np.median(I)
    I = (I - I.min()) / max(1e-9, I.max() - I.min())
    Ibar = I.mean()
    # natural hazard per slot
    m = mids / 60.0
    per_min = p.early_drop * np.exp(-m) + (p.steady / (D / 60.0)) * np.clip(1 + p.beta * (Ibar - I), 0.1, None)
    h = 1 - np.exp(-per_min * dt / 60.0)
    # ad abandonment
    k = max(1, int(round(60.0 / dt)))                       # "next minute"
    ahead = np.array([I[t:t + k].mean() for t in range(T)])
    chap = sorted({int(round(c[0] / dt)) for c in video.get("chapters", []) if c[0] > 0} - {T})   # a chapter at the very end rounds to slot T: drop it
    is_break = np.zeros(T, bool)
    for c in chap:
        if 0 <= c < T:
            is_break[c] = True
    prog = np.arange(T) / T
    q = p.q0 * np.exp(-p.alpha * (ahead - Ibar)) * np.where(is_break, 1 - p.eta, 1.0) * (1 - p.rho * prog)
    q = np.clip(q, 0, 0.5)
    allowed = (np.arange(T) * dt >= p.lead_s) & (np.arange(T) * dt <= D - p.tail_s)
    g = max(1, int(math.ceil(p.g_min * 60 / dt)))
    G = max(g, min(2 * g, int(math.ceil(p.fatigue_min * 60 / dt))))
    phi_d = np.array([p.phi * (G - d) / (G - g + 1) for d in range(g, G)])
    spons = sorted({int(s["start"] // dt) for s in video.get("sponsor", []) if s.get("category") == "sponsor"})
    return Instance(video["id"], video.get("title", ""), D, T, dt, I, h, q, allowed, g, G, phi_d, chap, spons,
                    {"channel": video.get("channel"), "views": video.get("views"), "category": video.get("category")})


# ---------------------------------------------------------------- evaluation (ground truth for every method)
def q_at(inst: Instance, t: int, prev):
    """Abandonment for an ad at t given the previous ad slot (or None)."""
    q = inst.q[t]
    if prev is not None:
        d = t - prev
        if inst.g <= d < inst.G:
            q += inst.phi_d[d - inst.g]
    return min(q, 0.95)


def evaluate(inst: Instance, ads, lam):
    ads = sorted(set(int(a) for a in ads))
    x = np.zeros(inst.T, bool); x[ads] = True
    y, prev, imp, watch = 1.0, None, 0.0, 0.0
    curve = np.empty(inst.T)
    for t in range(inst.T):
        if x[t]:
            imp += y
            y *= 1 - q_at(inst, t, prev)
            prev = t
        curve[t] = y
        watch += y
        y *= 1 - inst.h[t]
    watch /= inst.T
    return {"obj": imp + lam * watch, "impressions": imp, "watch": watch, "curve": curve, "ads": ads}


def feasible(inst: Instance, ads, K):
    ads = sorted(ads)
    return (len(ads) <= K and all(inst.allowed[a] for a in ads)
            and all(b - a >= inst.g for a, b in zip(ads, ads[1:])))


# ---------------------------------------------------------------- exact method 1: dynamic programming
def solve_dp(inst: Instance, K: int, lam: float):
    """Exact DP over (position of the last ad, ads used).

    Key fact: everything after an ad scales linearly with the audience that survives it, so the best
    future value from an ad at j only depends on j and on how many ads are left. O(T^2 K).
    """
    T, w = inst.T, lam / inst.T
    # S[t] = audience at start of slot t with no ads at all; future no-ad watch from j: W[j] = sum_{t>=j} S[t]/S[j]
    S = np.concatenate([[1.0], np.cumprod(1 - inst.h)])
    cumS = np.concatenate([[0.0], np.cumsum(S[:T])])            # cumS[t] = sum_{u<t} S[u]
    allowed = np.where(inst.allowed)[0]
    NEG = -1e18
    # V[k][j]: value from slot j onward (per unit audience just after an ad at j), with k ads still allowed
    V = np.zeros((K + 1, T))
    choice = -np.ones((K + 1, T), int)
    for j in range(T):
        V[0, j] = w * (cumS[T] - cumS[j]) / S[j]
    for k in range(1, K + 1):
        for j in range(T - 1, -1, -1):
            best, arg = w * (cumS[T] - cumS[j]) / S[j], -1
            for l in allowed[allowed >= j + inst.g]:
                rel = S[l] / S[j]
                v = w * (cumS[l] - cumS[j]) / S[j] + rel * (1 + (1 - q_at(inst, l, j)) * V[k - 1, l])
                if v > best:
                    best, arg = v, l
            V[k, j], choice[k, j] = best, arg
    # first ad: no previous ad (no fatigue), start from slot 0 with audience 1
    best, first = w * cumS[T], -1
    for l in allowed:
        v = w * cumS[l] + S[l] * (1 + (1 - inst.q[l]) * V[K - 1, l]) if K > 0 else -1
        if K > 0 and v > best:
            best, first = v, l
    ads, j, k = [], first, K - 1
    while j >= 0:
        ads.append(int(j))
        nxt = choice[k, j] if k > 0 else -1
        j, k = nxt, k - 1
    return ads, best


# ---------------------------------------------------------------- exact method 2: MILP with McCormick linearization
def solve_milp(inst: Instance, K: int, lam: float, time_limit=120, relax=False):
    """Mixed-integer program solved with HiGHS.

    The dynamics multiply a continuous audience y_t by a binary x_t, and fatigue multiplies that by an
    earlier binary x_{t-d}. Both products are replaced by exact McCormick linearizations:
        z_t   = y_t * x_t         z <= y, z <= x, z >= y - (1 - x)
        w_t,d = z_t * x_{t-d}     w <= z, w <= x_{t-d}, w >= z - (1 - x_{t-d})
    Because x is binary and 0 <= y <= 1, these are exact (not relaxations) at integer points.
    """
    from scipy.optimize import milp, LinearConstraint, Bounds
    from scipy.sparse import lil_matrix
    T, g, G = inst.T, inst.g, inst.G
    D = list(range(g, G))
    ix = lambda t: t
    iy = lambda t: T + t                        # y_0..y_T
    iz = lambda t: 2 * T + 1 + t
    pairs = [(t, d) for t in range(T) for d in D if t - d >= 0]
    pidx = {pd: 3 * T + 1 + i for i, pd in enumerate(pairs)}
    n = 3 * T + 1 + len(pairs)
    c = np.zeros(n)
    w = lam / T
    for t in range(T):
        c[iz(t)] -= 1 + 0.0                     # impressions: + z_t   (milp minimizes)
        # watch: + w * a_t, a_t = y_t - q_t z_t - sum_d phi_d w_td
        c[iy(t)] -= w
        c[iz(t)] += w * inst.q[t]
    for (t, d), i in pidx.items():
        c[i] += w * inst.phi_d[d - g]
    rows, lo, hi = [], [], []
    A = lil_matrix((0, n))
    def add(coef, l, u):
        rows.append(coef); lo.append(l); hi.append(u)
    add({iy(0): 1}, 1, 1)
    for t in range(T):
        f = 1 - inst.h[t]
        coef = {iy(t + 1): 1, iy(t): -f, iz(t): f * inst.q[t]}
        for d in D:
            if (t, d) in pidx:
                coef[pidx[(t, d)]] = f * inst.phi_d[d - g]
        add(coef, 0, 0)
        add({iz(t): 1, iy(t): -1}, -np.inf, 0)
        add({iz(t): 1, ix(t): -1}, -np.inf, 0)
        add({iz(t): 1, iy(t): -1, ix(t): -1}, -1, np.inf)
    for (t, d), i in pidx.items():
        add({i: 1, iz(t): -1}, -np.inf, 0)
        add({i: 1, ix(t - d): -1}, -np.inf, 0)
        add({i: 1, iz(t): -1, ix(t - d): -1}, -1, np.inf)
    add({ix(t): 1 for t in range(T)}, -np.inf, K)
    for t in range(T):                          # minimum gap, as a sliding window: at most one ad in any g slots
        add({ix(u): 1 for u in range(t, min(T, t + g))}, -np.inf, 1)
    A = lil_matrix((len(rows), n))
    for r, coef in enumerate(rows):
        for j, v in coef.items():
            A[r, j] = v
    lb = np.zeros(n); ub = np.ones(n)
    ub[:T] = inst.allowed.astype(float)
    integrality = np.zeros(n); integrality[:T] = 0 if relax else 1
    t0 = time.perf_counter()
    res = milp(c, constraints=LinearConstraint(A.tocsr(), lo, hi), bounds=Bounds(lb, ub),
               integrality=integrality, options={"time_limit": time_limit, "disp": False})
    el = time.perf_counter() - t0
    if res.x is None:
        return None, None, el, res
    ads = [t for t in range(T) if res.x[t] > 0.5]
    return ads, -res.fun, el, res


# ---------------------------------------------------------------- baselines
def _fill(inst, order, K):
    ads = []
    for t in order:
        if len(ads) >= K:
            break
        if 0 <= t < inst.T and inst.allowed[t] and all(abs(t - a) >= inst.g for a in ads):
            ads.append(int(t))
    return sorted(ads)


def even_spacing(inst, K, every_min=None):
    """Fixed-interval rule: one ad every few minutes (default: spread K evenly)."""
    if every_min is None:
        pos = [int(round((i + 1) * inst.T / (K + 1))) for i in range(K)]
    else:
        step = every_min * 60 / inst.dt
        pos = [int(round(step * (i + 1))) for i in range(K) if step * (i + 1) < inst.T]
    return _fill(inst, pos, K)


def chapter_breaks(inst, K):
    """Creator-style: put ads at chapter boundaries, spread out."""
    if not inst.chapters:
        return []
    ch = [c for c in inst.chapters if inst.allowed[c]]
    if len(ch) <= K:
        return _fill(inst, ch, K)
    idx = np.linspace(0, len(ch) - 1, K).round().astype(int)
    return _fill(inst, [ch[i] for i in idx], K)


def interest_valleys(inst, K):
    """Natural-break heuristic: lowest-interest moments first."""
    return _fill(inst, np.argsort(inst.interest), K)


def greedy(inst, K, lam):
    ads, cur = [], evaluate(inst, [], lam)["obj"]
    for _ in range(K):
        best, bt = cur, None
        for t in np.where(inst.allowed)[0]:
            cand = ads + [int(t)]
            if t in ads or not feasible(inst, cand, K):
                continue
            v = evaluate(inst, cand, lam)["obj"]
            if v > best:
                best, bt = v, int(t)
        if bt is None:
            break
        ads.append(bt); cur = best
    return sorted(ads)
