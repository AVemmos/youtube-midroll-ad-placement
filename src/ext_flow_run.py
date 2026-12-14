"""Experiments for track ext_flow. Writes only to results/ext_flow/.

    python src/ext_flow_run.py [exact|scaling|lagr|side|all]   (then: python src/ext_flow_figs.py)
"""
import sys, pathlib, time, os
import numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from ext_flow import *
from multiprocessing import Pool

OUT = ROOT / "results" / "ext_flow"; OUT.mkdir(parents=True, exist_ok=True)
EPS = (0.03, 0.05, 0.08)
MULT = 1.5
TL = 60.0
WORKERS = int(os.environ.get("EXT_FLOW_WORKERS", 8))
N_SUB = 20


def tm(f, *a, **k):
    t0 = time.perf_counter(); r = f(*a, **k); return r, time.perf_counter() - t0


# ------------------------------------------------------------------ (A) LP exactness on all videos
def exact():
    rows = []
    for v in load_videos():
        inst = build(v, Params()); K = budget(inst)
        (dads, dval), tdp = tm(solve_dp, inst, K, LAM)
        G, tb = tm(build_graph, inst, K, LAM)
        lv, f, tl, res = solve_flow_lp(G)
        pads, _ = path_from_arcs(G, f)
        (gv, gads, _, _), tg = tm(graph_dp, G)
        ev = evaluate(inst, pads, LAM)["obj"]
        rows.append(dict(video=v["id"], channel=v["channel"], T=inst.T, K=K, n_nodes=G.n, n_arcs=G.m,
                         dp_val=dval, lp_val=lv, lp_path_eval=ev, dp_plan_eval=evaluate(inst, dads, LAM)["obj"],
                         graph_dp_val=gv, lp_positive_arcs=int((f > 1e-9).sum()), path_len=len(pads) + 1,
                         same_plan=pads == dads, lp_feasible=feasible(inst, pads, K),
                         abs_err_lp_dp=abs(lv - dval), abs_err_lp_eval=abs(lv - ev),
                         dp_s=tdp, build_s=tb, lp_s=tl, graph_dp_s=tg))
    df = pd.DataFrame(rows); df.to_csv(OUT / "lp_exactness.csv", index=False)
    print("exact: max |LP-DP| %.2e  max |LP-eval| %.2e  integral %d/%d" % (
        df.abs_err_lp_dp.max(), df.abs_err_lp_eval.max(), (df.lp_positive_arcs == df.path_len).sum(), len(df)))


# ------------------------------------------------------------------ (A) scaling, same videos as experiments.scaling()
def scaling():
    vids = load_videos()
    pick = [vids[i] for i in np.linspace(0, len(vids) - 1, 6).round().astype(int)]
    old = pd.read_csv(ROOT / "results" / "scaling.csv")
    rows = []
    for v in pick:
        for T in (25, 50, 100, 150, 200, 400):
            inst = build(v, Params(T=T)); K = 3
            (dads, dval), tdp = tm(solve_dp, inst, K, LAM)
            G, tb = tm(build_graph, inst, K, LAM)
            lv, f, tl, _ = solve_flow_lp(G)
            pads, _ = path_from_arcs(G, f)
            (gv, _, _, _), tg = tm(graph_dp, G)
            r = dict(video=v["id"], channel=v["channel"], T=T, K=K, n_nodes=G.n, n_arcs=G.m, dp_val=dval, lp_val=lv,
                     lp_path_eval=evaluate(inst, pads, LAM)["obj"], graph_dp_val=gv,
                     abs_err=max(abs(lv - dval), abs(lv - evaluate(inst, pads, LAM)["obj"])),
                     lp_positive_arcs=int((f > 1e-9).sum()), path_len=len(pads) + 1,
                     dp_s=tdp, build_s=tb, lp_s=tl, graph_dp_s=tg)
            if T <= 200:
                fm = solve_flow_milp(G, time_limit=TL)
                r.update(flow_milp_val=fm[0], flow_milp_s=fm[3], flow_milp_status=fm[4].status)
            o = old[(old.video == v["id"]) & (old["T"] == T)]
            if len(o) and not np.isnan(o.iloc[0].get("milp_s", np.nan)):
                o = o.iloc[0]
                r.update(mc_milp_s=o.milp_s, mc_milp_status=o.milp_status, mc_milp_val=o.milp_val,
                         mc_lp_relax=o.lp_relax, mc_root_gap=o.root_gap, flow_root_gap=(lv - dval) / dval)
            else:
                r.update(flow_root_gap=(lv - dval) / dval)
            rows.append(r); print({k: r[k] for k in ("channel", "T", "n_arcs", "abs_err", "dp_s", "lp_s")}, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "scaling_flow.csv", index=False)


# ------------------------------------------------------------------ (B) Lagrangian relaxation of the ad budget
def lagr():
    rows = []
    for v in load_videos():
        inst = build(v, Params()); K = budget(inst)
        nmax = max_ads(inst)
        (_, optK), tdp = tm(solve_dp, inst, K, LAM)
        opt, tall = tm(dp_all_budgets, inst, max(nmax, 8), LAM)
        check = max(abs(opt[n] - solve_dp(inst, n, LAM)[1]) for n in range(0, 9))
        env = concave_envelope_at(opt, K)
        (dual, mu), tbis = tm(dual_by_bisection, opt, K)
        wb, tw = tm(weighted_lagrangian, inst, K, LAM)
        d2 = np.diff(opt, 2)
        rows.append(dict(video=v["id"], channel=v["channel"], K=K, n_max=nmax, opt_K=optK, check_dp_all_vs_solve_dp=check,
                         dual_envelope=env, dual_bisection=dual, mu_star=mu, gap_abs=dual - optK, gap_rel=(dual - optK) / optK,
                         concave_0_8=bool((d2[:7] <= 1e-9).all()), concave_all=bool((d2 <= 1e-9).all()),
                         max_second_diff_0_8=float(d2[:7].max()),
                         n_unbudgeted_opt=int(np.argmax(opt >= opt.max() - 1e-12)),
                         weighted_bound=wb, weighted_gap_rel=(wb - optK) / optK,
                         dp_K_s=tdp, dp_all_s=tall, bisection_s=tbis, weighted_s=tw,
                         opt_curve=" ".join("%.10f" % x for x in opt[:9])))
        print(v["channel"], K, "%.2e" % (dual - optK), rows[-1]["concave_0_8"], flush=True)
    df = pd.DataFrame(rows); df.to_csv(OUT / "lagrangian_budget.csv", index=False)


# ------------------------------------------------------------------ (C) side constraints
def _c1_fast(vid_idx):
    """Flow LP bound, Lagrangian (+repair), ranked-path exact, unconstrained DP; all serial and cheap."""
    v = load_videos()[vid_idx]
    inst = build(v, Params()); K = budget(inst)
    W0 = evaluate(inst, [], LAM)["watch"]
    dads, dval = solve_dp(inst, K, LAM)
    out = []
    for eps in EPS:
        wm = (1 - eps) * W0
        G = build_graph(inst, K, LAM)
        lpv, _, tlp, _ = solve_flow_lp(G, extra_ub=(-G.watch[None, :], [-wm]))
        (dual, lplan, lval, nu, calls), tlag = tm(lagrangian_watch, inst, K, LAM, wm)
        (rval, rplan, proven, npaths, _, _), trk = tm(ranked_watch, inst, K, LAM, wm)
        e = evaluate(inst, rplan, LAM)
        out.append(dict(video=v["id"], channel=v["channel"], K=K, constraint="C1_watch", eps=eps, W0=W0, watch_min=wm,
                        unconstrained_opt=dval, unconstrained_watch_loss=1 - evaluate(inst, dads, LAM)["watch"] / W0,
                        binding=evaluate(inst, dads, LAM)["watch"] < wm,
                        flow_lp_bound=lpv, flow_lp_s=tlp, n_arcs=G.m,
                        lag_dual=dual, lag_primal=lval, lag_s=tlag, lag_dp_calls=calls, nu_star=nu,
                        ranked_val=rval, ranked_proven=proven, ranked_paths=npaths, ranked_s=trk,
                        ranked_plan=" ".join(map(str, rplan)),
                        ranked_feasible=feasible(inst, rplan, K) and e["watch"] >= wm - 1e-12, ranked_eval=e["obj"]))
    return out


def _c2_fast(vid_idx):
    v = load_videos()[vid_idx]
    inst = build(v, Params()); K = budget(inst)
    win = sponsor_window(inst)
    if win is None:
        return []
    dads, dval = solve_dp(inst, K, LAM)
    G, tb = tm(build_graph, inst, K, LAM, window=win, mult=MULT)
    lv, f, tl, _ = solve_flow_lp(G)
    ads, sp = path_from_arcs(G, f)
    (gv, gads, gsp, _), tg = tm(graph_dp, G)
    e = evaluate_joint(inst, ads, sp, LAM, MULT)
    # baseline: creator's own slot (clamped), mid-rolls optimised around it, = best plan with a 1-slot window
    c = int(np.where(win)[0][np.argmin(abs(np.where(win)[0] - min(max(inst.sponsor[0], np.where(inst.allowed)[0][0]), np.where(inst.allowed)[0][-1])))])
    w1 = np.zeros(inst.T, bool); w1[c] = True
    G1 = build_graph(inst, K, LAM, window=w1, mult=MULT)
    v1, _, _, _ = graph_dp(G1)
    return [dict(video=v["id"], channel=v["channel"], K=K, constraint="C2_sponsor", eps=np.nan, window_lo=int(np.where(win)[0][0]),
                 window_hi=int(np.where(win)[0][-1]), creator_slot=c, mult=MULT, n_nodes=G.n, n_arcs=G.m,
                 unconstrained_opt=dval, flow_lp_val=lv, flow_lp_s=tl, build_s=tb, graph_dp_val=gv, graph_dp_s=tg,
                 lp_positive_arcs=int((f > 1e-9).sum()), path_len=len(ads) + 2, plan=" ".join(map(str, ads)), sponsor_slot=sp,
                 joint_eval=e["obj"], abs_err_lp_eval=abs(lv - e["obj"]), abs_err_lp_dp=abs(lv - gv),
                 feasible=bool(feasible(inst, sorted(ads + [sp]), K + 1) and len(ads) <= K and win[sp]),
                 creator_slot_fixed_val=v1)]


def _milp_job(args):
    """One MILP run (flow or McCormick) for C1 or C2. Runs in a worker process."""
    kind, method, vid_idx, eps = args[:4]
    tl = args[4] if len(args) > 4 else TL
    v = load_videos()[vid_idx]
    inst = build(v, Params()); K = budget(inst)
    r = dict(video=v["id"], K=K, constraint=kind, eps=eps, method=method)
    if kind == "C1_watch":
        wm = (1 - eps) * evaluate(inst, [], LAM)["watch"]
        if method == "flow_milp":
            G = build_graph(inst, K, LAM)
            val, ads, _, el, res = solve_flow_milp(G, watch_min=wm, time_limit=tl)
            root = solve_flow_milp(G, watch_min=wm, relax=True)[0]
        else:
            val, ads, _, el, res = mccormick_side(inst, K, LAM, watch_min=wm, time_limit=tl)
            root = mccormick_side(inst, K, LAM, watch_min=wm, relax=True)[0]
        ok = ads is not None
        e = evaluate(inst, ads, LAM) if ok else None
        r.update(val=val, eval=e["obj"] if ok else np.nan, s=el, status=res.status, mip_gap=getattr(res, "mip_gap", np.nan),
                 dual_bound=-getattr(res, "mip_dual_bound", np.nan) if getattr(res, "mip_dual_bound", None) is not None else np.nan,
                 root_lp=root, plan=" ".join(map(str, ads)) if ok else "",
                 feasible=bool(ok and feasible(inst, ads, K) and e["watch"] >= wm - 1e-9))
    else:
        win = sponsor_window(inst)
        val, ads, sp, el, res = mccormick_side(inst, K, LAM, window=win, mult=MULT, time_limit=tl)
        root = mccormick_side(inst, K, LAM, window=win, mult=MULT, relax=True)[0]
        ok = ads is not None and sp is not None
        e = evaluate_joint(inst, ads, sp, LAM, MULT) if ok else None
        r.update(val=val, eval=e["obj"] if ok else np.nan, s=el, status=res.status, mip_gap=getattr(res, "mip_gap", np.nan),
                 dual_bound=-getattr(res, "mip_dual_bound", np.nan) if getattr(res, "mip_dual_bound", None) is not None else np.nan,
                 root_lp=root, plan=" ".join(map(str, ads)) if ok else "", sponsor_slot=sp,
                 feasible=bool(ok and feasible(inst, sorted(ads + [sp]), K + 1) and len(ads) <= K and win[sp]))
    print(kind, method, vid_idx, eps, "%.1fs" % el, res.status, flush=True)
    return r


def side():
    vids = load_videos()
    n = len(vids)
    # cheap exact/bound methods: serial, clean timings
    fast = []
    for i in range(n):
        fast += _c1_fast(i) + _c2_fast(i)
        print("fast", i, flush=True)
    fast = pd.DataFrame(fast)
    fast.to_csv(OUT / "side_fast.csv", index=False)
    # MILPs: flow-MILP and McCormick on a 20-video subsample (C1) and 20 sponsor videos (C2)
    sub = list(np.linspace(0, n - 1, N_SUB).round().astype(int))
    spons_idx = [i for i in range(n) if build(vids[i], Params()).sponsor]
    sub2 = [spons_idx[j] for j in np.linspace(0, len(spons_idx) - 1, N_SUB).round().astype(int)]
    jobs = [("C1_watch", "mccormick", i, e) for i in sub for e in EPS]
    jobs += [("C2_sponsor", "mccormick", i, np.nan) for i in sub2]
    # flow-MILP: same 20-video subsample by default (on all 168 it is ~1 h of mostly 60 s time-outs); EXT_FLOW_FULL=1 for all
    flow_vids = range(n) if os.environ.get("EXT_FLOW_FULL") == "1" else sub
    jobs += [("C1_watch", "flow_milp", i, e) for i in flow_vids for e in EPS]
    with Pool(WORKERS) as p:
        milps = p.map(_milp_job, jobs, chunksize=1)
    milps = pd.DataFrame(milps)
    milps["subsample"] = [(r.video in {vids[i]["id"] for i in (sub if r.constraint == "C1_watch" else sub2)}) for r in milps.itertuples()]
    milps.to_csv(OUT / "side_milp.csv", index=False)
    merge_side()


def certify():
    """Flow-MILP (120 s) on C1 instances where Lagrangian path ranking hit its path cap without a proof and no
    subsample MILP exists. Rows get method 'flow_milp_certify' so they do not bias the head-to-head subsample."""
    fast = pd.read_csv(OUT / "side_fast.csv"); milps = pd.read_csv(OUT / "side_milp.csv")
    milps = milps[milps.method != "flow_milp_certify"]
    vids = load_videos(); idx = {v["id"]: i for i, v in enumerate(vids)}
    c1 = fast[(fast.constraint == "C1_watch") & (fast.ranked_proven == False)]
    have = set(zip(milps[milps.method == "flow_milp"].video, milps[milps.method == "flow_milp"].eps.round(4)))
    jobs = [("C1_watch", "flow_milp", idx[r.video], r.eps, 120.0) for r in c1.itertuples() if (r.video, round(r.eps, 4)) not in have]
    with Pool(WORKERS) as p:
        out = pd.DataFrame(p.map(_milp_job, jobs, chunksize=1))
    if len(out):
        out["method"] = "flow_milp_certify"; out["subsample"] = False
    pd.concat([milps, out]).to_csv(OUT / "side_milp.csv", index=False)
    print("certify:", len(jobs), "jobs")
    merge_side()


def merge_side():
    fast = pd.read_csv(OUT / "side_fast.csv"); milps = pd.read_csv(OUT / "side_milp.csv")
    rows = []
    c1 = fast[fast.constraint == "C1_watch"]
    for r in c1.itertuples():
        mm = milps[(milps.constraint == "C1_watch") & (milps.video == r.video) & (np.isclose(milps.eps, r.eps))]
        if r.ranked_proven:
            opt, src = r.ranked_val, "ranked_paths (proof)"
        else:                                   # fall back to a MILP that finished (HiGHS rel. gap 1e-4), else best known
            done = mm[mm.status == 0]
            opt = max([r.ranked_eval] + list(mm["eval"].dropna()))
            src = "milp_optimal(1e-4)" if len(done) else "best_known(unproven)"
        base = dict(video=r.video, channel=r.channel, K=r.K, constraint="C1_watch", eps=r.eps, binding=r.binding, opt=opt, opt_source=src)
        rows.append(dict(base, method="flow_lp_bound", value=r.flow_lp_bound, bound=r.flow_lp_bound, s=r.flow_lp_s,
                         root_gap=(r.flow_lp_bound - opt) / opt))
        rows.append(dict(base, method="lagrangian_dp_repair", value=r.lag_primal, bound=r.lag_dual, s=r.lag_s,
                         optimal=abs(r.lag_primal - opt) < 1e-7 * opt, gap_to_opt=(opt - r.lag_primal) / opt,
                         bound_gap=(r.lag_dual - r.lag_primal) / r.lag_primal, feasible=True,
                         lp_equals_lag=abs(r.lag_dual - r.flow_lp_bound) < 1e-6))
        rows.append(dict(base, method="lagrangian_ranked_paths", value=r.ranked_eval, bound=r.ranked_val if r.ranked_proven else r.lag_dual,
                         s=r.ranked_s, optimal=abs(r.ranked_eval - opt) < 1e-7, proven=bool(r.ranked_proven), gap_to_opt=(opt - r.ranked_eval) / opt,
                         feasible=bool(r.ranked_feasible), paths=r.ranked_paths))
        for m in mm.itertuples():
            rows.append(dict(base, method=m.method, value=m.eval, bound=m.dual_bound, s=m.s, status=m.status, mip_gap=m.mip_gap,
                             root_lp=m.root_lp, root_gap=(m.root_lp - opt) / opt, optimal=abs(m.eval - opt) < 1e-6 * opt,
                             gap_to_opt=(opt - m.eval) / opt, feasible=m.feasible, subsample=m.subsample))
    c2 = fast[fast.constraint == "C2_sponsor"]
    for r in c2.itertuples():
        opt = r.flow_lp_val
        base = dict(video=r.video, channel=r.channel, K=r.K, constraint="C2_sponsor", eps=np.nan, binding=True, opt=opt)
        rows.append(dict(base, method="flow_lp", value=r.joint_eval, bound=r.flow_lp_val, s=r.flow_lp_s, root_gap=0.0 if r.lp_positive_arcs == r.path_len else np.nan,
                         optimal=r.abs_err_lp_eval < 1e-7, feasible=r.feasible, gap_to_opt=0.0))
        rows.append(dict(base, method="augmented_dp", value=r.graph_dp_val, bound=r.graph_dp_val, s=r.graph_dp_s,
                         optimal=r.abs_err_lp_dp < 1e-7, feasible=r.feasible, gap_to_opt=0.0))
        rows.append(dict(base, method="creator_slot_fixed", value=r.creator_slot_fixed_val, s=np.nan,
                         gap_to_opt=(opt - r.creator_slot_fixed_val) / opt))
        for m in milps[(milps.constraint == "C2_sponsor") & (milps.video == r.video)].itertuples():
            rows.append(dict(base, method="mccormick", value=m.eval, bound=m.dual_bound, s=m.s, status=m.status, mip_gap=m.mip_gap,
                             root_lp=m.root_lp, root_gap=(m.root_lp - opt) / opt, optimal=abs(m.eval - opt) < 1e-6,
                             gap_to_opt=(opt - m.eval) / opt, feasible=m.feasible, subsample=True))
    pd.DataFrame(rows).to_csv(OUT / "side_constraints.csv", index=False)
    print("side_constraints.csv written", len(rows))


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name, f in [("exact", exact), ("scaling", scaling), ("lagr", lagr), ("side", side), ("certify", certify), ("merge", merge_side)]:
        if what == name or (what == "all" and name != "merge"):
            t0 = time.perf_counter(); f(); print(name, "done in %.0fs" % (time.perf_counter() - t0), flush=True)
