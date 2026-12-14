"""ext_calib (B): conditional-logit models of where creators place a sponsor read.

P(c | video) = exp(u(c)) / sum_{t allowed} exp(u(t)).

Structural model: u(t) = f_theta(t) / tau, with f_theta(t) the report's objective of a single ad at t:
    f(t) = S_t + (lam/T) [ sum_{u<t} S_u + (1 - q_t) sum_{u>=t} S_u ]
         = const + S_t - (lam/T) q_t R_t,          R_t = sum_{u>=t} S_u
so only (1/tau, lam*q0/tau) enter: lam and q0 are not separately identified (we fix q0 = 0.05), but tau is,
because S_t is in absolute units (share of viewers).

Reduced-form models are linear-in-parameters logits on position bases (+ chapter / interest features).
Random-effect variants integrate a channel-level N(0, sigma^2) effect with Gauss-Hermite quadrature.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from model import Params

P0 = Params()
Q0 = P0.q0
GH_X, GH_W = np.polynomial.hermite_e.hermegauss(9)       # probabilists' Hermite: E[f(Z)], Z ~ N(0,1)
GH_W = GH_W / GH_W.sum()
LOGW = np.log(GH_W)
RET = dict(early_drop=P0.early_drop, steady=P0.steady)  # guessed retention shape; varied in the sensitivity runs


def set_quadrature(n):
    """Use n Gauss-Hermite nodes for the random-effect models (round-2 check: 9 vs 21)."""
    global GH_X, GH_W, LOGW
    GH_X, GH_W = np.polynomial.hermite_e.hermegauss(n)
    GH_W = GH_W / GH_W.sum()
    LOGW = np.log(GH_W)


def set_retention(early_drop=None, steady=None):
    if early_drop is not None:
        RET["early_drop"] = early_drop
    if steady is not None:
        RET["steady"] = steady


# ---------------------------------------------------------------- structural pieces (vectorized over videos)
def struct_parts(X, alpha, eta, rho, beta, q0=Q0):
    I = X["I"]; N, T = I.shape
    Ibar = I.mean(1, keepdims=True)
    per_min = RET["early_drop"] * np.exp(-X["m"]) + (RET["steady"] / (X["D"][:, None] / 60.0)) * np.clip(1 + beta * (Ibar - I), 0.1, None)
    h = 1 - np.exp(-per_min * X["dt"][:, None] / 60.0)
    S = np.concatenate([np.ones((N, 1)), np.cumprod(1 - h, axis=1)[:, :-1]], axis=1)
    C = np.cumsum(S, axis=1) - S
    R = S.sum(1, keepdims=True) - C
    prog = np.arange(T) / T
    q = q0 * np.exp(-alpha * (X["ahead"] - Ibar)) * np.where(X["chap"], 1 - eta, 1.0) * (1 - rho * prog)
    q = np.clip(q, 0, 0.5)
    return S, C, R, q


def single_ad_objective(X, lam, alpha, eta, rho, beta, q0=Q0):
    """f(t) for every video and slot: objective of exactly one ad at t (closed form of evaluate())."""
    S, C, R, q = struct_parts(X, alpha, eta, rho, beta, q0)
    return S + (lam / S.shape[1]) * (C + (1 - q) * R)


# ---------------------------------------------------------------- position bases
def hats(x, knots):
    x = np.clip(x, knots[0], knots[-1])
    B = np.zeros(x.shape + (len(knots),))
    for j, k in enumerate(knots):
        if j > 0:
            l = knots[j - 1]; m = (x >= l) & (x <= k)
            B[..., j] = np.where(m, (x - l) / (k - l), B[..., j])
        if j < len(knots) - 1:
            r = knots[j + 1]; m = (x >= k) & (x < r)
            B[..., j] = np.where(m, (r - x) / (r - k), B[..., j])
    return B


def pos_basis(X, rich=True):
    N, T = X["I"].shape
    frac = np.broadcast_to(np.arange(T) / T, (N, T))
    B = [hats(frac, np.linspace(0, 1, 11))[..., 1:]]
    names = [f"frac_hat{j}" for j in range(1, 11)]
    if rich:
        mins = np.arange(T)[None, :] * X["dt"][:, None] / 60
        kn = np.array([0, 1, 2, 4, 8, 16, 32, 64.0])
        B.append(hats(mins, kn)[..., 1:]); names += [f"min_hat{k:g}" for k in kn[1:]]
    return np.concatenate(B, axis=-1), names


def feat_basis(X):
    Ibar = X["I"].mean(1, keepdims=True)
    now = X["now"] if "now" in X else X["I"]          # round 2: the symmetric construction has its own "now" window
    F = np.stack([X["chap"].astype(float), X["ahead"] - Ibar, now - Ibar], axis=-1)
    return F, ["chapter", "ahead_interest", "interest_now"]


# ---------------------------------------------------------------- model specification
class Model:
    """A conditional logit. util(theta, X) -> utilities of shape (Q, N, T); Q = 1 unless random effects."""

    def __init__(self, name, kind, X=None, genres=None, rich=True, ridge=1e-3):
        self.name, self.kind, self.ridge = name, kind, ridge
        self.rich = rich
        self.genres = genres            # list of genre labels (for struct_genre)
        self.names = self._names(X)

    def _names(self, X):
        k = self.kind
        st = ["log_tau", "log_lam", "alpha", "eta", "rho", "beta"]
        if k == "uniform":
            return []
        if k in ("pos", "pos_re", "reduced", "hybrid"):
            nm = pos_basis({"I": np.zeros((1, 100)), "dt": np.ones(1)}, self.rich)[1]
            if k == "pos_re":
                nm = nm + ["log_sigma_slope"]
            if k == "reduced":
                nm = nm + feat_basis({"I": np.zeros((1, 100)), "ahead": np.zeros((1, 100)), "chap": np.zeros((1, 100), bool)})[1]
            if k == "hybrid":
                nm = nm + st
            return nm
        if k == "struct":
            return st
        if k == "struct_genre":
            return ["log_tau", "alpha", "eta", "rho", "beta"] + [f"log_lam[{g}]" for g in self.genres]
        if k == "struct_re":
            return ["log_tau", "mu_log_lam", "alpha", "eta", "rho", "beta", "log_sigma_lam"]
        raise ValueError(k)

    def bounds(self):
        b = {"log_tau": (-12, 3), "log_lam": (-9, 12), "mu_log_lam": (-9, 12), "alpha": (-20, 20), "eta": (-8, 0.99),
             "rho": (-30, 0.99), "beta": (-5, 10), "log_sigma_lam": (-6, 2.5), "log_sigma_slope": (-6, 3)}
        return [b.get(n, (-9, 12) if n.startswith("log_lam[") else (-30, 30)) for n in self.names]

    def x0s(self, rng):
        """Multiple starting points."""
        n = len(self.names)
        if self.kind in ("pos", "reduced"):
            return [np.zeros(n)]
        if self.kind == "pos_re":
            z = np.zeros(n); z[-1] = -1; return [z]
        starts = []
        grid = [(-2.5, 3.0, 0.0, 0.0, 0.0, 1.0), (-1.5, 1.0, 1.5, 0.0, 0.0, 1.0), (-3.5, 4.5, -1.5, 0.0, 0.0, 1.0)]
        # round 2: the structural likelihood is multimodal (v3 data: the first three starts stopped at a local optimum
        # 470 log-lik points below the random-effects fit), so add starts with small tau and moderate eta/rho
        grid += [(-3.7, 2.9, 0.0, 0.2, 0.5, -0.4), (-3.0, 2.5, 0.5, 0.0, 0.5, 0.0), (-4.5, 3.5, 0.0, 0.3, 0.8, 0.0)]
        for lt, ll, a, e0, r0, b0 in (grid if self.kind in ("struct", "struct_genre") else grid[:2] + grid[3:4]):
            d = dict(log_tau=lt, log_lam=ll, mu_log_lam=ll, alpha=a, eta=e0, rho=r0, beta=b0, log_sigma_lam=0.0)
            z = np.array([d.get(nm, ll if nm.startswith("log_lam[") else 0.0) for nm in self.names])
            starts.append(z)
        return starts

    def prepare(self, X, genre_idx=None):
        """Cache video-only arrays."""
        C = {"allowed": X["allowed"], "c": X["c"]}
        if self.kind in ("pos", "pos_re", "reduced", "hybrid"):
            B, _ = pos_basis(X, self.rich)
            if self.kind == "reduced":
                B = np.concatenate([B, feat_basis(X)[0]], axis=-1)
            C["B"] = B
            C["frac"] = np.arange(X["I"].shape[1]) / X["I"].shape[1] - 0.5
        C["X"] = X
        C["genre_idx"] = genre_idx
        return C

    def util(self, th, C):
        k = self.kind
        p = dict(zip(self.names, th))
        X = C["X"]
        N, T = X["I"].shape
        if k == "uniform":
            return np.zeros((1, N, T))
        U = 0.0
        nb = 0
        if k in ("pos", "pos_re", "reduced", "hybrid"):
            nb = C["B"].shape[-1]
            U = C["B"] @ th[:nb]
        if k == "pos_re":
            s = np.exp(th[-1])
            return U[None] + (s * GH_X)[:, None, None] * C["frac"][None, None, :]
        if k in ("pos", "reduced"):
            return U[None]
        S, _, R, q = struct_parts(X, p["alpha"], p["eta"], p["rho"], p["beta"])
        tau = np.exp(p["log_tau"])
        if k in ("struct", "hybrid"):
            lam = np.exp(p["log_lam"])
            return (U + (S - (lam / T) * q * R) / tau)[None]
        if k == "struct_genre":
            ll = np.array([p[f"log_lam[{g}]"] for g in self.genres])[C["genre_idx"]]
            return ((S - (np.exp(ll)[:, None] / T) * q * R) / tau)[None]
        if k == "struct_re":
            lamk = np.exp(p["mu_log_lam"] + np.exp(p["log_sigma_lam"]) * GH_X)
            return (S[None] - (lamk[:, None, None] / T) * (q * R)[None]) / tau
        raise ValueError(k)

    @property
    def is_re(self):
        return self.kind in ("pos_re", "struct_re")


def video_ll(U, allowed, c):
    """Per-node per-video log-likelihood (Q, N)."""
    Um = np.where(allowed[None], U, -np.inf)
    lse = logsumexp(Um, axis=2)
    return np.take_along_axis(Um, c[None, :, None], axis=2)[..., 0] - lse


def probs(U, allowed):
    Um = np.where(allowed[None], U, -np.inf)
    return np.exp(Um - logsumexp(Um, axis=2, keepdims=True))


def group_ll(model, th, C, groups, ngroups):
    """Log-likelihood contribution of each cluster (channel). For RE models this is the marginal likelihood."""
    L = video_ll(model.util(th, C), C["allowed"], C["c"])           # (Q, N)
    G = np.zeros((L.shape[0], ngroups))
    np.add.at(G.T, groups, L.T)
    if model.is_re:
        return logsumexp(G + LOGW[:, None], axis=0)
    return G[0]


def struct_derivs(model, th, C, which, eps=1e-6):
    """Analytic utility derivatives for the structural parameters (beta by a central difference of S and R only)."""
    if model.kind not in ("struct", "hybrid", "struct_genre", "struct_re") or not which:
        return {}
    X = C["X"]; N, T = X["I"].shape
    p = dict(zip(model.names, th))
    tau = np.exp(p["log_tau"])
    S, _, R, q = struct_parts(X, p["alpha"], p["eta"], p["rho"], p["beta"])
    if model.kind == "struct_re":
        sig = np.exp(p["log_sigma_lam"])
        lam = np.exp(p["mu_log_lam"] + sig * GH_X)[:, None, None]           # (Q, 1, 1)
    elif model.kind == "struct_genre":
        ll = np.array([p[f"log_lam[{g}]"] for g in model.genres])[C["genre_idx"]]
        lam = np.exp(ll)[None, :, None]
    else:
        lam = np.exp(p["log_lam"])
    w = lam / T
    qR = q * R
    out = {}
    free = q < 0.5                                    # where the 0.5 cap is not binding
    Ibar = X["I"].mean(1, keepdims=True)
    for nm in which:
        if nm == "log_tau":
            out[nm] = -(S[None] - w * qR[None]) / tau
        elif nm in ("log_lam", "mu_log_lam"):
            out[nm] = -(w * qR[None]) / tau
        elif nm == "log_sigma_lam":
            out[nm] = -(w * qR[None]) * (sig * GH_X)[:, None, None] / tau
        elif nm.startswith("log_lam["):
            g = model.genres.index(nm[8:-1])
            out[nm] = -(w * qR[None]) * (C["genre_idx"] == g)[None, :, None] / tau
        elif nm in ("alpha", "eta", "rho"):
            if nm == "alpha":
                dq = -(X["ahead"] - Ibar) * q
            elif nm == "eta":
                b = X["chap"].astype(float)
                dq = -b * q / (1 - p["eta"] * b)
            else:
                pr = np.arange(T) / T
                dq = -pr * q / (1 - p["rho"] * pr)
            dq = np.where(free, dq, 0.0)
            out[nm] = -(w * (dq * R)[None]) / tau
        elif nm == "beta":
            Sp, _, Rp, qp = struct_parts(X, p["alpha"], p["eta"], p["rho"], p["beta"] + eps)
            Sm, _, Rm, qm = struct_parts(X, p["alpha"], p["eta"], p["rho"], p["beta"] - eps)
            out[nm] = ((Sp - Sm)[None] - w * ((qp * Rp - qm * Rm) / 1)[None]) / (2 * eps * tau)
    return out


def ll_and_grad(model, th, C, groups, ngroups, idx, eps=1e-6):
    """Total log-likelihood and its gradient w.r.t. th[idx]. Linear (basis) coefficients analytically,
    nonlinear parameters by central differences of the utility only (not of the likelihood)."""
    U = model.util(th, C)                                          # (Q, N, T)
    allowed, c = C["allowed"], C["c"]
    Um = np.where(allowed[None], U, -np.inf)
    lse = logsumexp(Um, axis=2, keepdims=True)
    P = np.exp(Um - lse)
    L = np.take_along_axis(Um, c[None, :, None], axis=2)[..., 0] - lse[..., 0]     # (Q, N)
    G = np.zeros((L.shape[0], ngroups)); np.add.at(G.T, groups, L.T)
    if model.is_re:
        lp = G + LOGW[:, None]
        gl = logsumexp(lp, axis=0)
        W = np.exp(lp - gl[None])[:, groups]                       # posterior node weight per video (Q, N)
        total = gl.sum()
    else:
        W = np.ones_like(L); total = G[0].sum()
    nlin = C["B"].shape[-1] if "B" in C else 0
    D = struct_derivs(model, th, C, [model.names[j] for j in idx if j >= nlin])
    Nn = np.arange(len(c))
    g = np.zeros(len(idx))
    for a, j in enumerate(idx):
        if j < nlin:
            dU = C["B"][..., j][None]                              # (1, N, T)
        elif model.names[j] in D:
            dU = D[model.names[j]]
        else:
            e = np.zeros(len(th)); e[j] = eps
            dU = (model.util(th + e, C) - model.util(th - e, C)) / (2 * eps)
            dU = np.where(allowed[None], dU, 0.0)
        dUc = dU[:, Nn, c]                                         # (Q or 1, N)
        g[a] = np.sum(W * (dUc - np.sum(P * dU, axis=2)))
    return total, g


def fit(model, C, groups, ngroups, fixed=None, x0=None, seed=0, maxiter=800):
    """MLE (penalized by a tiny ridge on position coefficients). fixed: {param: value}."""
    fixed = fixed or {}
    free = [i for i, n in enumerate(model.names) if n not in fixed]
    if not model.names:
        ll = group_ll(model, np.zeros(0), C, groups, ngroups).sum()
        return dict(theta=np.zeros(0), ll=ll, k=0, success=True)
    bnds = model.bounds()
    nb = sum(1 for n in model.names if "hat" in n)

    def full(z):
        th = np.zeros(len(model.names))
        for n, v in fixed.items():
            th[model.names.index(n)] = v
        th[free] = z
        return th

    def nll(z):
        th = full(z)
        v = -group_ll(model, th, C, groups, ngroups).sum() + model.ridge * np.sum(th[:nb] ** 2)
        return v if np.isfinite(v) else 1e12

    def nll_grad(z):
        th = full(z)
        v, g = ll_and_grad(model, th, C, groups, ngroups, free)
        pen = np.zeros(len(th)); pen[:nb] = 2 * model.ridge * th[:nb]
        v = -v + model.ridge * np.sum(th[:nb] ** 2)
        if not np.isfinite(v):
            return 1e12, np.zeros(len(z))
        return v, -g + pen[free]

    rng = np.random.default_rng(seed)
    starts = [x0] if x0 is not None else model.x0s(rng)
    best, start_funs = None, []
    for s in starts:
        z0 = np.asarray(s, float)
        if len(z0) == len(model.names):
            z0 = z0[free]
        r = minimize(nll_grad, z0, jac=True, method="L-BFGS-B", bounds=[bnds[i] for i in free],
                     options=dict(maxiter=maxiter, maxfun=3000, ftol=1e-10, gtol=1e-3))
        start_funs.append(float(r.fun))
        if best is None or r.fun < best.fun:
            best = r
    th = full(best.x)
    ll = group_ll(model, th, C, groups, ngroups).sum()
    at_bound = [model.names[i] for i, (lo, hi) in zip(free, [bnds[i] for i in free]) if min(abs(th[i] - lo), abs(th[i] - hi)) < 1e-4]
    return dict(theta=th, ll=ll, k=len(free), success=bool(best.success), free=free, at_bound=at_bound, nll_fun=nll,
                start_funs=start_funs,
                grad_fun=lambda zz: nll_grad(zz)[1], z=best.x)


def hessian(f, z, eps=1e-4):
    n = len(z); H = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            e_i = np.zeros(n); e_i[i] = eps; e_j = np.zeros(n); e_j[j] = eps
            H[i, j] = H[j, i] = (f(z + e_i + e_j) - f(z + e_i - e_j) - f(z - e_i + e_j) + f(z - e_i - e_j)) / (4 * eps * eps)
    return H


def hessian_from_grad(g, z, eps=1e-4):
    n = len(z); H = np.zeros((n, n))
    for i in range(n):
        e = np.zeros(n); e[i] = eps
        H[:, i] = (g(z + e) - g(z - e)) / (2 * eps)
    return (H + H.T) / 2


def std_errors(model, res, C, groups, ngroups, eps=1e-4):
    """Hessian-based SEs and cluster(channel)-robust sandwich SEs for the free parameters."""
    z, free = res["z"], res["free"]
    H = hessian_from_grad(res["grad_fun"], z, eps)
    try:
        Hi = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        Hi = np.linalg.pinv(H)

    def gll(zz):
        th = res["theta"].copy(); th[free] = zz
        return group_ll(model, th, C, groups, ngroups)
    Sc = np.zeros((ngroups, len(z)))
    for i in range(len(z)):
        e = np.zeros(len(z)); e[i] = eps
        Sc[:, i] = (gll(z + e) - gll(z - e)) / (2 * eps)
    V = Hi @ (Sc.T @ Sc) @ Hi
    se = np.full(len(model.names), np.nan); se_cl = se.copy()
    se[free] = np.sqrt(np.clip(np.diag(Hi), 0, None))
    se_cl[free] = np.sqrt(np.clip(np.diag(V), 0, None))
    cov = np.full((len(model.names),) * 2, np.nan)
    cov[np.ix_(free, free)] = V
    return se, se_cl, cov


def predict(model, th, C, groups=None, train_C=None, train_groups=None, ngroups=None):
    """Predicted choice distribution (N, T). RE models: prior mixture, or channel posterior from train videos."""
    P = probs(model.util(th, C), C["allowed"])          # (Q, N, T)
    if not model.is_re:
        return P[0]
    if train_C is None:
        return np.tensordot(GH_W, P, axes=1)
    Ltr = video_ll(model.util(th, train_C), train_C["allowed"], train_C["c"])
    G = np.zeros((len(GH_W), ngroups))
    np.add.at(G.T, train_groups, Ltr.T)
    lp = G + LOGW[:, None]
    post = np.exp(lp - logsumexp(lp, axis=0, keepdims=True))      # (Q, ngroups)
    w = post[:, groups]                                            # (Q, N)
    return np.einsum("qn,qnt->nt", w, P)
