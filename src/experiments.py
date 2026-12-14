"""All experiments for the report. Writes CSVs to results/ and figures to figs/.

    python src/experiments.py [scaling|bench|pareto|sponsor|robust|figs|all]
"""
import sys, time, json, pathlib, itertools
import numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from model import *

RES = ROOT / "results"; RES.mkdir(exist_ok=True)
FIG = ROOT / "figs"; FIG.mkdir(exist_ok=True)
LAM = 10.0          # nominal value of one full view, in ad impressions


def budget(inst):
    """Max mid-rolls: about one per 4 minutes, at most 8."""
    return int(min(8, max(1, inst.duration // 240)))


# ------------------------------------------------------------------ E1: exactness and runtime scaling
def scaling():
    vids = load_videos()
    pick = [vids[i] for i in np.linspace(0, len(vids) - 1, 6).round().astype(int)]
    rows = []
    for v in pick:
        for T in (25, 50, 100, 150):
            if T == 150 and v not in pick[:3]:
                continue
            inst = build(v, Params(T=T)); K = 3
            t0 = time.perf_counter(); dads, dval = solve_dp(inst, K, LAM); tdp = time.perf_counter() - t0
            _, lpval, tlp, _ = solve_milp(inst, K, LAM, relax=True)
            mads, mval, tm, res = solve_milp(inst, K, LAM, time_limit=60)
            rows.append(dict(video=v["id"], channel=v["channel"], T=T, K=K, dp_val=dval, dp_s=tdp,
                             milp_val=mval, milp_s=tm, milp_status=res.status, milp_gap=getattr(res, "mip_gap", np.nan),
                             lp_relax=lpval, root_gap=(lpval - dval) / dval, agree=abs((mval or 0) - dval) < 1e-6))
            print(rows[-1])
    for T in (200, 400, 800):           # DP only: the MILP is hopeless here
        inst = build(pick[0], Params(T=T))
        t0 = time.perf_counter(); _, dval = solve_dp(inst, 3, LAM); rows.append(dict(video=pick[0]["id"], channel=pick[0]["channel"], T=T, K=3, dp_val=dval, dp_s=time.perf_counter() - t0))
        print(rows[-1])
    pd.DataFrame(rows).to_csv(RES / "scaling.csv", index=False)


# ------------------------------------------------------------------ E2: optimal vs common placement rules, all videos
def bench():
    rows = []
    for v in load_videos():
        inst = build(v, Params()); K = budget(inst)
        none = evaluate(inst, [], LAM)
        ads, _ = solve_dp(inst, K, LAM)
        plans = {"Optimal (DP)": ads, "Same number, evenly spaced": even_spacing(inst, len(ads)) if ads else [],
                 "Every 4 minutes": even_spacing(inst, K, every_min=4), "Max ads, evenly spaced": even_spacing(inst, K),
                 "Chapter breaks": chapter_breaks(inst, len(ads)) if inst.chapters else None,
                 "Lowest-interest moments": interest_valleys(inst, len(ads)), "Greedy": greedy(inst, K, LAM)}
        opt = evaluate(inst, ads, LAM)
        for name, p in plans.items():
            if p is None:
                continue
            e = evaluate(inst, p, LAM)
            rows.append(dict(video=v["id"], channel=v["channel"], minutes=inst.duration / 60, K=K, method=name, n_ads=len(p),
                             obj=e["obj"], pct_opt=100 * e["obj"] / opt["obj"], impressions=e["impressions"],
                             watch_loss_pct=100 * (1 - e["watch"] / none["watch"]), finish=e["curve"][-1]))
        print(v["channel"], K, len(ads))
    pd.DataFrame(rows).to_csv(RES / "bench.csv", index=False)


# ------------------------------------------------------------------ E3: revenue vs watch time
def pareto():
    rows = []
    for v in load_videos():
        inst = build(v, Params())
        none = evaluate(inst, [], 1)
        for lam in (0.5, 1, 2, 5, 10, 20, 50, 100, 200):
            ads, _ = solve_dp(inst, 8, lam); e = evaluate(inst, ads, lam)
            rows.append(dict(video=v["id"], minutes=inst.duration / 60, lam=lam, n_ads=len(ads),
                             ads_per_10min=len(ads) / (inst.duration / 600), impressions=e["impressions"],
                             watch_loss_pct=100 * (1 - e["watch"] / none["watch"])))
    pd.DataFrame(rows).to_csv(RES / "pareto.csv", index=False)


# ------------------------------------------------------------------ E4: where creators put sponsor reads vs the model
def sponsor():
    rows = []
    for v in load_videos():
        inst = build(v, Params())
        if not inst.sponsor:
            continue
        first = inst.sponsor[0]
        allowed = np.where(inst.allowed)[0]
        vals = {int(t): evaluate(inst, [t], LAM)["obj"] for t in allowed}
        best_t = max(vals, key=vals.get)
        c = min(max(first, allowed[0]), allowed[-1])   # creator reads inside the first minute get clamped to the earliest legal slot
        rank = np.mean([vals[c] >= x for x in vals.values()])
        # inverse optimization: which value of a full view (lam) makes the creator's choice look best?
        grid = np.logspace(-1, 3.5, 46)
        reg = []
        for lam in grid:
            ev = np.array([evaluate(inst, [t], lam)["obj"] for t in allowed])
            base = evaluate(inst, [], lam)["obj"]
            reg.append((ev.max() - ev[list(allowed).index(c)]) / max(1e-12, ev.max() - min(ev.min(), base)))
        reg = np.array(reg); ok = grid[reg <= reg.min() + 1e-9]
        rows.append(dict(video=v["id"], channel=v["channel"], minutes=inst.duration / 60,
                         creator_min=first * inst.dt / 60, creator_frac=first / inst.T, optimal_min=best_t * inst.dt / 60, optimal_frac=best_t / inst.T,
                         creator_pct_of_best=100 * (vals[c] - evaluate(inst, [], LAM)["obj"]) / (vals[best_t] - evaluate(inst, [], LAM)["obj"]),
                         creator_percentile=100 * rank, creator_interest=inst.interest[first],
                         implied_lam_lo=ok.min(), implied_lam_hi=ok.max(), implied_regret=reg.min(), n_sponsor=len(inst.sponsor)))
    pd.DataFrame(rows).to_csv(RES / "sponsor.csv", index=False)


# ------------------------------------------------------------------ E5: robustness to the viewer model
def robust():
    vids = load_videos()
    rng = np.random.default_rng(0)
    models = {"Cliffhanger viewers": 1.5, "Neutral viewers": 0.0, "Natural-break viewers": -1.5}
    rows = []
    for v in vids:
        insts = {m: build(v, Params(alpha=a)) for m, a in models.items()}
        K = budget(insts["Neutral viewers"])
        plans = {m: solve_dp(insts[m], K, LAM)[0] for m in models}
        plans["Evenly spaced (max ads)"] = even_spacing(insts["Neutral viewers"], K)
        for truth, it in insts.items():
            best = evaluate(it, plans[truth], LAM)["obj"]
            for planned, p in plans.items():
                rows.append(dict(video=v["id"], truth=truth, planned=planned, regret_pct=100 * (1 - evaluate(it, p, LAM)["obj"] / best)))
    pd.DataFrame(rows).to_csv(RES / "robust_models.csv", index=False)
    # random parameter draws: plan with nominal parameters, evaluate under the true (random) ones
    rows = []
    for v in [vids[i] for i in rng.choice(len(vids), 40, replace=False)]:
        nom = build(v, Params()); K = budget(nom)
        p_nom, _ = solve_dp(nom, K, LAM); p_even = even_spacing(nom, K)
        for s in range(25):
            P = Params(q0=rng.uniform(.02, .10), alpha=rng.uniform(-2, 2), beta=rng.uniform(0, 2), phi=rng.uniform(0, .12), rho=rng.uniform(0, .8))
            it = build(v, P); best = evaluate(it, solve_dp(it, K, LAM)[0], LAM)["obj"]
            rows.append(dict(video=v["id"], draw=s, nominal_regret=100 * (1 - evaluate(it, p_nom, LAM)["obj"] / best),
                             even_regret=100 * (1 - evaluate(it, p_even, LAM)["obj"] / best)))
    pd.DataFrame(rows).to_csv(RES / "robust_draws.csv", index=False)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name, f in [("bench", bench), ("pareto", pareto), ("sponsor", sponsor), ("robust", robust), ("scaling", scaling)]:
        if what in (name, "all"):
            t0 = time.time(); f(); print(f"== {name} done in {time.time() - t0:.0f}s")
