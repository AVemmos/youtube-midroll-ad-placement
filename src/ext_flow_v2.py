"""ext_flow round-2 fixes (directive round_1.json, issues on ext_flow). Outputs: results/ext_flow/v2/, figs/ext_flow/.

    python src/ext_flow_v2.py milps     # flow-MILP / McCormick runs, one solve per fresh process, 2 at a time, caffeinated
    python src/ext_flow_v2.py fast      # same-run serial timings of DP, graph build, flow LP, Bellman DP (scaling videos)
    python src/ext_flow_v2.py lagr      # algorithmic cost (DP cell updates) + same-implementation timings, 168 videos
    python src/ext_flow_v2.py c2        # C2 formulation demo: sensitivity to multiplier {1,1.5,2} x window {+-1,+-3 min}
    python src/ext_flow_v2.py merge     # side_constraints_v2.csv with 'optimal' only where proven
    python src/ext_flow_v2.py summary   # summary_v2.md + figures

Data: the 168 videos of data/videos.jsonl (14 channels), as in round 1.
"""
import sys, os, json, time, pathlib, shutil
import numpy as np, pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ext_flow import *        # noqa: F401,F403  (model.* too)
import ext_flow as ef
import model

RES = ROOT / "results" / "ext_flow"
OUT = RES / "v2"
FIG = ROOT / "figs" / "ext_flow"
TL = 60.0
EPS = (0.03, 0.05, 0.08)
N_SUB = 8
MULT = 1.5
SCALE_T = (25, 50, 100, 150, 200)
MC_T = (25, 50, 100, 150)


def scale_videos():
    vids = load_videos()
    return [int(i) for i in np.linspace(0, len(vids) - 1, 6).round().astype(int)]       # same 6 as round 1 / results/scaling.csv


def subsamples():
    vids = load_videos(); n = len(vids)
    sub = [int(i) for i in np.linspace(0, n - 1, N_SUB).round().astype(int)]
    spons = [i for i in range(n) if build(vids[i], Params()).sponsor]
    sub2 = [int(spons[j]) for j in np.linspace(0, len(spons) - 1, N_SUB).round().astype(int)]
    return sub, sub2


# ---------------------------------------------------------------- child (runs inside a fresh process, see ext_stoch_milp.py)
def child(job):
    from ext_stoch_milp import patch_milp, res_fields
    store = []
    patch_milp(store)
    import scipy.optimize as so
    ef.milp = so.milp                      # ext_flow bound milp at import time: point it at the timed wrapper too
    v = load_videos()[job["vidx"]]
    kind, lim = job["kind"], job["limit"]
    r = dict(video=v["id"], channel=v["channel"], vidx=job["vidx"], kind=kind, limit=lim)
    if kind in ("scale_flow", "scale_mc"):
        inst = build(v, Params(T=job["T"])); K = 3
        dval = solve_dp(inst, K, LAM)[1]
        if kind == "scale_flow":
            G = build_graph(inst, K, LAM)
            val, ads, _, _, res = solve_flow_milp(G, time_limit=lim)
        else:
            ads, val, _, res = model.solve_milp(inst, K, LAM, time_limit=lim)
        clk, _ = store[0]
        r.update(T=job["T"], K=K, dp_val=dval, val=val, eval=evaluate(inst, ads, LAM)["obj"] if ads is not None else np.nan)
    elif kind in ("c1_flow", "c1_mc"):
        inst = build(v, Params()); K = budget(inst)
        wm = (1 - job["eps"]) * evaluate(inst, [], LAM)["watch"]
        if kind == "c1_flow":
            G = build_graph(inst, K, LAM)
            val, ads, _, _, res = solve_flow_milp(G, watch_min=wm, time_limit=lim)
            clk, _ = store[0]
            root = solve_flow_milp(G, watch_min=wm, relax=True)[0]
        else:
            val, ads, _, _, res = mccormick_side(inst, K, LAM, watch_min=wm, time_limit=lim)
            clk, _ = store[0]
            root = mccormick_side(inst, K, LAM, watch_min=wm, relax=True)[0]
        ok = ads is not None
        e = evaluate(inst, ads, LAM) if ok else None
        r.update(eps=job["eps"], K=K, val=val, eval=e["obj"] if ok else np.nan, root_lp=root, plan=" ".join(map(str, ads)) if ok else "",
                 feasible=bool(ok and feasible(inst, ads, K) and e["watch"] >= wm - 1e-9))
    else:   # c2_mc
        inst = build(v, Params()); K = budget(inst)
        win = sponsor_window(inst)
        val, ads, sp, _, res = mccormick_side(inst, K, LAM, window=win, mult=MULT, time_limit=lim)
        clk, _ = store[0]
        root = mccormick_side(inst, K, LAM, window=win, mult=MULT, relax=True)[0]
        ok = ads is not None and sp is not None
        e = evaluate_joint(inst, ads, sp, LAM, MULT) if ok else None
        r.update(K=K, val=val, eval=e["obj"] if ok else np.nan, root_lp=root, plan=" ".join(map(str, ads)) if ok else "", sponsor_slot=sp,
                 feasible=bool(ok and feasible(inst, sorted(ads + [sp]), K + 1) and len(ads) <= K and win[sp]))
    r.update({"milp_" + k: x for k, x in {**clk, **res_fields(res)}.items()})
    md = getattr(res, "mip_dual_bound", None)
    r["milp_bound"] = -md if md is not None else np.nan
    return r


def milps():
    from ext_stoch_milp import run_jobs
    OUT.mkdir(parents=True, exist_ok=True)
    sub, sub2 = subsamples()
    jobs = []
    for vi in scale_videos():
        for T in SCALE_T:
            jobs.append(dict(track="flow", kind="scale_flow", vidx=vi, T=T, limit=TL, name=f"scale_flow v{vi} T{T}"))
        for T in MC_T:
            jobs.append(dict(track="flow", kind="scale_mc", vidx=vi, T=T, limit=TL, name=f"scale_mc v{vi} T{T}"))
    for vi in sub:
        for e in EPS:
            for k in ("c1_mc", "c1_flow"):
                jobs.append(dict(track="flow", kind=k, vidx=vi, eps=e, limit=TL, name=f"{k} v{vi} eps{e}"))
    for vi in sub2:
        jobs.append(dict(track="flow", kind="c2_mc", vidx=vi, limit=TL, name=f"c2_mc v{vi}"))
    rows = run_jobs(jobs)
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "milp_runs_v2.csv", index=False)
    bad = d[(d.milp_status == 1) & (d.milp_wall_s < 0.98 * d.limit)]
    print(f"milp_runs_v2: {len(d)} jobs; status==1 with wall < 0.98*limit: {len(bad)}")
    assert len(bad) == 0


# ---------------------------------------------------------------- same-run serial timings of the fast methods
def tmed(f, *a, reps=5, **k):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); r = f(*a, **k); ts.append(time.perf_counter() - t0)
    return r, float(np.median(ts))


def fast():
    OUT.mkdir(parents=True, exist_ok=True)
    vids = load_videos(); rows = []
    for vi in scale_videos():
        v = vids[vi]
        for T in SCALE_T + (400,):
            inst = build(v, Params(T=T)); K = 3
            (dads, dval), tdp = tmed(solve_dp, inst, K, LAM)
            dva, tdpv = tmed(dp_all_budgets, inst, K, LAM)
            G, tb = tmed(build_graph, inst, K, LAM)
            (lv, f, _, _), tl = tmed(solve_flow_lp, G)
            (gv, _, _, _), tg = tmed(graph_dp, G)
            pads, _ = path_from_arcs(G, f)
            rows.append(dict(video=v["id"], channel=v["channel"], vidx=vi, T=T, K=K, n_nodes=G.n, n_arcs=G.m, dp_val=dval, lp_val=lv,
                             graph_dp_val=gv, dp_vec_val=dva[K], abs_err=max(abs(lv - dval), abs(lv - evaluate(inst, pads, LAM)["obj"]),
                                                                            abs(dva[K] - dval)),
                             dp_s=tdp, dp_vec_s=tdpv, build_s=tb, lp_s=tl, graph_dp_s=tg, load=os.getloadavg()[0]))
            print(T, vi, f"dp {tdp:.4f} vec {tdpv:.5f} lp {tl:.4f} gdp {tg:.5f}", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "scaling_fast_v2.csv", index=False)


# ---------------------------------------------------------------- Lagrangian: algorithmic cost
def cells_budgeted(inst, K):
    """DP cell updates (candidate transitions j -> l evaluated) of the layered DP with K ads: K * sum_j |{l allowed, l >= j+g}|
    plus |allowed| for the first ad."""
    al = np.where(inst.allowed)[0]
    per = sum(int((al >= j + inst.g).sum()) for j in range(inst.T))
    return K * per + len(al), per


def lagr():
    OUT.mkdir(parents=True, exist_ok=True)
    b = pd.read_csv(RES / "lagrangian_budget.csv")
    rows = []
    for v in load_videos():
        inst = build(v, Params()); K = budget(inst)
        r0 = b[b.video == v["id"]].iloc[0]
        nmax = max_ads(inst)
        cK, per = cells_budgeted(inst, K)
        call, _ = cells_budgeted(inst, max(nmax, 8))
        n_golden = 60 + 4 + 2                      # weighted_lagrangian: 2 initial + 60 golden-section + 4 final evaluations
        c_w = n_golden * (per + len(np.where(inst.allowed)[0]))
        # same implementation (numpy, vectorised over (j,l)) for both: layered DP for K vs one unbudgeted O(T^2) graph DP
        _, t_vecK = tmed(dp_all_budgets, inst, K, LAM)
        Gu = build_graph(inst, K, LAM, unbudgeted=True, ad_value=0.5)
        _, t_unb = tmed(graph_dp, Gu)
        G = build_graph(inst, K, LAM)
        _, t_layer = tmed(graph_dp, G)
        rows.append(dict(video=v["id"], channel=v["channel"], K=K, n_max=nmax, cells_layered_K=cK, cells_per_layer=per,
                         cells_all_budgets=call, cells_weighted_bound=c_w, ratio_weighted_over_layered=c_w / cK,
                         graph_arcs_layered=G.m, graph_arcs_unbudgeted=Gu.m,
                         t_vec_dp_K_s=t_vecK, t_graph_dp_layered_s=t_layer, t_graph_dp_unbudgeted_one_mu_s=t_unb,
                         t_weighted_bound_est_s=n_golden * t_unb, concave_0_8=r0.concave_0_8, concave_all=r0.concave_all,
                         gap_rel=r0.gap_rel, weighted_gap_rel=r0.weighted_gap_rel, binding=r0.n_unbudgeted_opt > K))
    d = pd.DataFrame(rows); d.to_csv(OUT / "lagr_cost.csv", index=False)
    print(d.describe().round(4).to_string())


# ---------------------------------------------------------------- C2 sensitivity (formulation demo)
def c2():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for v in load_videos():
        inst = build(v, Params()); K = budget(inst)
        if not inst.sponsor:
            continue
        dval = solve_dp(inst, K, LAM)[1]
        al = np.where(inst.allowed)[0]
        cslot = int(min(max(inst.sponsor[0], al[0]), al[-1]))
        for minutes in (1.0, 3.0):
            win = sponsor_window(inst, minutes)
            for mult in (1.0, 1.5, 2.0):
                G = build_graph(inst, K, LAM, window=win, mult=mult)
                gv, ads, sp, _ = graph_dp(G)
                lv, f, tl, _ = solve_flow_lp(G)
                e = evaluate_joint(inst, ads, sp, LAM, mult)
                wv = np.where(win)[0]
                c = int(wv[np.argmin(abs(wv - cslot))])
                w1 = np.zeros(inst.T, bool); w1[c] = True
                v1 = graph_dp(build_graph(inst, K, LAM, window=w1, mult=mult))[0]
                rows.append(dict(video=v["id"], channel=v["channel"], K=K, window_min=minutes, mult=mult, opt=gv, lp=lv, eval=e["obj"],
                                 abs_err=max(abs(gv - lv), abs(gv - e["obj"])), creator_fixed=v1, gain_vs_creator=(gv - v1) / gv,
                                 sponsor_slot=sp, creator_slot=c, shift_slots=sp - c, unconstrained_midroll_opt=dval,
                                 cost_of_read=(dval - gv) / dval, n_ads=len(ads)))
    d = pd.DataFrame(rows); d.to_csv(OUT / "c2_sensitivity.csv", index=False)
    s = d.groupby(["window_min", "mult"]).agg(videos=("video", "nunique"), channels=("channel", "nunique"),
                                              max_abs_err=("abs_err", "max"), gain_vs_creator_mean=("gain_vs_creator", "mean"),
                                              gain_vs_creator_max=("gain_vs_creator", "max"),
                                              moved=("shift_slots", lambda x: (x != 0).mean()), mean_abs_shift_slots=("shift_slots", lambda x: x.abs().mean()),
                                              cost_of_read_mean=("cost_of_read", "mean"))
    s.to_csv(OUT / "c2_sensitivity_summary.csv"); print(s.round(5).to_string())


# ---------------------------------------------------------------- side constraints with honest 'optimal'
def merge():
    fast_ = pd.read_csv(RES / "side_fast.csv")
    m = pd.read_csv(OUT / "milp_runs_v2.csv")
    rows = []
    for r in fast_[fast_.constraint == "C1_watch"].itertuples():
        mm = m[(m.kind.isin(["c1_mc", "c1_flow"])) & (m.video == r.video) & np.isclose(m.eps, r.eps)]
        done = mm[mm.milp_status == 0]
        if r.ranked_proven:
            opt, src = r.ranked_val, "ranked-path proof"
        elif len(done):
            opt, src = done["eval"].max(), "MILP status 0 (rel. gap <= 1e-4)"
        else:
            opt, src = np.nan, "none (no proof)"
        base = dict(video=r.video, channel=r.channel, K=r.K, constraint="C1_watch", eps=r.eps, binding=r.binding, ref_opt=opt, ref_source=src,
                    in_milp_subsample=len(mm) > 0)
        rows.append(dict(base, method="flow_lp_bound", value=np.nan, bound=r.flow_lp_bound, s=r.flow_lp_s,
                         root_gap=(r.flow_lp_bound - opt) / opt))
        rows.append(dict(base, method="lagrangian_dp_repair", value=r.lag_primal, bound=r.lag_dual, s=r.lag_s,
                         proven_optimal=bool(abs(r.lag_dual - r.lag_primal) <= 1e-9 * r.lag_primal),
                         matches_ref=abs(r.lag_primal - opt) <= 1e-7 * opt if opt == opt else np.nan,
                         gap_to_ref=(opt - r.lag_primal) / opt, bound_gap=(r.lag_dual - r.lag_primal) / r.lag_primal))
        rows.append(dict(base, method="lagrangian_ranked_paths", value=r.ranked_eval, s=r.ranked_s, proven_optimal=bool(r.ranked_proven),
                         matches_ref=abs(r.ranked_eval - opt) <= 1e-7 * opt if opt == opt else np.nan, gap_to_ref=(opt - r.ranked_eval) / opt,
                         paths=r.ranked_paths, feasible=bool(r.ranked_feasible)))
        for x in mm.itertuples():
            rows.append(dict(base, method="flow_milp" if x.kind == "c1_flow" else "mccormick", value=x.eval, bound=x.milp_bound,
                             s=x.milp_wall_s, status=x.milp_status, mip_gap=x.milp_mip_gap, root_gap=(x.root_lp - opt) / opt,
                             proven_optimal=bool(x.milp_status == 0),
                             matches_ref=abs(x.eval - opt) <= 1e-6 * opt if (opt == opt and x.eval == x.eval) else False,
                             gap_to_ref=(opt - x.eval) / opt, feasible=x.feasible))
    for r in fast_[fast_.constraint == "C2_sponsor"].itertuples():
        base = dict(video=r.video, channel=r.channel, K=r.K, constraint="C2_sponsor", eps=np.nan, ref_opt=r.flow_lp_val,
                    ref_source="flow LP integral vertex = augmented DP")
        rows.append(dict(base, method="flow_lp", value=r.joint_eval, bound=r.flow_lp_val, s=r.flow_lp_s, proven_optimal=bool(r.abs_err_lp_eval < 1e-7)))
        rows.append(dict(base, method="augmented_dp", value=r.graph_dp_val, s=r.graph_dp_s, proven_optimal=bool(r.abs_err_lp_dp < 1e-7)))
        for x in m[(m.kind == "c2_mc") & (m.video == r.video)].itertuples():
            rows.append(dict(base, method="mccormick", value=x.eval, bound=x.milp_bound, s=x.milp_wall_s, status=x.milp_status,
                             mip_gap=x.milp_mip_gap, root_gap=(x.root_lp - r.flow_lp_val) / r.flow_lp_val, proven_optimal=bool(x.milp_status == 0),
                             matches_ref=abs(x.eval - r.flow_lp_val) <= 1e-6 * r.flow_lp_val, gap_to_ref=(r.flow_lp_val - x.eval) / r.flow_lp_val,
                             feasible=x.feasible))
    pd.DataFrame(rows).to_csv(OUT / "side_constraints_v2.csv", index=False)
    print("side_constraints_v2.csv", len(rows))


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "milps" and shutil.which("caffeinate") and not os.environ.get("CAFFEINATED"):
        os.execvpe("caffeinate", ["caffeinate", "-i", "-s", sys.executable, __file__, "milps"], {**os.environ, "CAFFEINATED": "1"})
    t0 = time.time()
    {"milps": milps, "fast": fast, "lagr": lagr, "c2": c2, "merge": merge}[what]()
    print(f"== {what} done in {time.time() - t0:.0f}s", flush=True)
