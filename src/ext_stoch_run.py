"""Experiments for track ext_stoch. Writes only to results/ext_stoch/ (figures: ext_stoch_figs.py).

    python src/ext_stoch_run.py [exact|brute|main|jensen|summary|all]

exact    B1 scenario MILP vs B2 branch and bound at T in {25,40,50}, S in {5,10,20}  -> exact_small.csv
brute    B&B vs full enumeration (K<=4, T in {25,40}, S in {5,20}, 3 objectives) -> brute_small.csv
main     168 videos at T=100: SAA / robust / baselines, 200 held-out draws per video,
         SAA convergence (S_train in {1,5,10,20,50,100,200}, 20 replications), viewer-type scenarios
         -> oos.csv, oos_draws.csv.gz, saa_convergence.csv, viewer_types.csv, solver_stats.csv
summary  aggregates -> summary.csv, key_numbers.csv
"""
import sys, time, pathlib, os
import numpy as np, pandas as pd
from multiprocessing import Pool

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from ext_stoch import *  # noqa

OUT = ROOT / "results" / "ext_stoch"
N_OOS = 200
S_MAIN = 50
S_CONV = (1, 5, 10, 20, 50, 100, 200)
R_CONV = 20
TYPES = {"Cliffhanger": 1.5, "Neutral": 0.0, "Natural-break": -1.5}
NPROC = min(8, os.cpu_count() or 1)


# ---------------------------------------------------------------- B1 vs B2 at small T
def exact_task(args):
    vi, T, S, kind = args
    v = load_videos()[vi]
    sc = Scen(v, draw_params(np.random.default_rng([3, vi, T, S]), S, T=T))
    K = budget(sc.insts[0])
    Fstar = scenario_dp(sc, K)[2]
    agg = make_agg(kind, sc, Fstar)
    m = solve_milp_scen(sc, K, kind, time_limit=120)
    b = solve(sc, K, kind, ls=False)                    # B&B from the best per-scenario DP plan
    b0 = bnb(sc, K, kind, incumbent=[])                 # B&B from the empty plan (no warm start)
    mv = agg(eval_plan(sc, m["plan"])) if m["plan"] is not None else np.nan
    return dict(video=v["id"], vidx=vi, minutes=v["duration"] / 60, T=T, S=S, K=K, g=sc.g, objective=kind,
                milp_val=m["val"], milp_val_eval=mv, milp_s=m["time"], milp_status=m["status"], milp_gap=m["gap"],
                milp_nvars=m["nvars"], milp_nrows=m["nrows"], milp_plan=str(m["plan"]),
                bnb_val=b["val"], bnb_s=b["time_total"], bnb_nodes=b["nodes"], bnb_optimal=b["optimal"],
                bnb_plan=str(b["plan"]), bnb_cold_val=b0["val"], bnb_cold_nodes=b0["nodes"], bnb_cold_s=b0["time"],
                wait_and_see_bound=b["root_bound"],
                rel_diff=(b["val"] - mv) / abs(mv), same_plan=b["plan"] == m["plan"])


def exact():
    rng = np.random.default_rng(0)
    vids = sorted(rng.choice(168, 3, replace=False).tolist())
    tasks = [(vi, T, S, kind) for vi in vids for T in (25, 40, 50) for S in (5, 10, 20) for kind in ("exp", "regret")]
    tasks.sort(key=lambda a: -a[1] * a[2])
    rows = []
    with Pool(NPROC) as pool:
        for r in pool.imap_unordered(exact_task, tasks):
            rows.append(r)
            print(f"exact {r['vidx']} T={r['T']} S={r['S']} {r['objective']}: milp {r['milp_val_eval']:.6f} "
                  f"({r['milp_s']:.1f}s st={r['milp_status']}) bnb {r['bnb_val']:.6f} ({r['bnb_s']:.3f}s)", flush=True)
    pd.DataFrame(rows).sort_values(["vidx", "objective", "T", "S"]).to_csv(OUT / "exact_small.csv", index=False)


# ---------------------------------------------------------------- brute-force check of B&B (tiny instances)
def brute_task(args):
    vi, T, S = args
    v = load_videos()[vi]
    sc = Scen(v, draw_params(np.random.default_rng([4, vi, T, S]), S, T=T))
    K = min(4, budget(sc.insts[0]))
    al = sc.allowed_idx
    plans = []
    def rec(ads, start):
        plans.append(tuple(ads))
        if len(ads) < K:
            for l in al[al >= start]:
                rec(ads + [int(l)], l + sc.g)
    rec([], 0)
    Fmat = np.array([eval_plan(sc, p) for p in plans])           # (n_plans, S)
    Fstar = scenario_dp(sc, K)[2]
    out = []
    for kind in ("exp", "maxmin", "regret"):
        agg = make_agg(kind, sc, Fstar)
        vals = agg(Fmat)
        r = bnb(sc, K, kind, incumbent=[])
        out.append(dict(video=v["id"], vidx=vi, T=T, S=S, K=K, g=sc.g, objective=kind, n_plans=len(plans),
                        brute_val=vals.max(), bnb_val=r["val"], bnb_nodes=r["nodes"],
                        rel_diff=(r["val"] - vals.max()) / abs(vals.max()), brute_plan=str(list(plans[int(vals.argmax())])),
                        bnb_plan=str(r["plan"])))
    # the per-scenario DP must equal brute force in each scenario too
    assert np.allclose(Fmat.max(0), Fstar)
    return out


def brute():
    rng = np.random.default_rng(1)
    vids = sorted(rng.choice(168, 8, replace=False).tolist())
    tasks = [(vi, T, S) for vi in vids for T in (25, 40) for S in (5, 20)]
    rows = []
    with Pool(NPROC) as pool:
        for r in pool.imap_unordered(brute_task, tasks):
            rows += r
    df = pd.DataFrame(rows).sort_values(["vidx", "T", "S", "objective"])
    df.to_csv(OUT / "brute_small.csv", index=False)
    print(f"brute force: {len(df)} problems, max |rel diff| = {df.rel_diff.abs().max():.2e}, "
          f"plans enumerated up to {df.n_plans.max()}")


# ---------------------------------------------------------------- main T=100 experiment
def structure(inst, plan, nom_plan):
    k = max(1, int(round(60.0 / inst.dt)))
    ahead = np.array([inst.interest[t:t + k].mean() for t in range(inst.T)])
    chap = set(inst.chapters)
    near = [any(abs(a - c) <= 1 for c in chap) for a in plan]
    return dict(n_ads=len(plan), mean_pos=np.mean(plan) / inst.T if plan else np.nan,
                first_pos=plan[0] / inst.T if plan else np.nan,
                chapter_share=np.mean(near) if (plan and chap) else np.nan,
                cliff_score=np.mean(ahead[plan] - inst.interest.mean()) if plan else np.nan,
                match_nominal=np.mean([any(abs(a - b) <= 1 for b in nom_plan) for a in plan]) if plan else np.nan)


def video_task(vi):
    t0 = time.perf_counter()
    v = load_videos()[vi]
    nom = build(v, Params()); K = budget(nom)
    oos = Scen(v, draw_params(np.random.default_rng([7, vi]), N_OOS))
    Fo = scenario_dp(oos, K)[2]                                  # per-draw oracle (exact DP on each draw)
    stats, conv = [], []
    # ---- training sets, SAA convergence
    sols = {}
    for S in S_CONV:
        for r in range(R_CONV):
            tr = Scen(v, draw_params(np.random.default_rng([11, vi, S, r]), S))
            res = solve(tr, K, "exp", ls=False)
            Foos = eval_plan(oos, res["plan"])
            conv.append(dict(video=v["id"], vidx=vi, S_train=S, rep=r, insample_opt=res["val"],
                             insample_wait_and_see=res["root_bound"], oos_mean=Foos.mean(), oracle_mean=Fo.mean(),
                             oos_pct_oracle=100 * Foos.mean() / Fo.mean(), n_ads=len(res["plan"]), plan=str(res["plan"])))
            stats.append(dict(video=v["id"], kind="exp", S=S, rep=r, nodes=res["nodes"], time=res["time_total"],
                              optimal=res["optimal"], gap=res["gap"]))
            if r == 0:
                sols[S] = (tr, res)
    tr50 = sols[S_MAIN][0]; tr10 = sols[10][0]
    plans = {"Nominal DP": solve_dp(nom, K, LAM)[0],
             "Mean-parameter DP": solve_dp(build(v, Params(**MEAN_PARAMS)), K, LAM)[0],
             "Even spacing (K ads)": even_spacing(nom, K)}
    for S in (5, 10, 20, 50, 100):
        plans[f"SAA S={S}"] = sols[S][1]["plan"]
    for name, tr, kind in [("Max-min S=50", tr50, "maxmin"), ("Min-max regret S=50", tr50, "regret"),
                           ("Min-max regret S=10", tr10, "regret")]:
        res = solve(tr, K, kind, ls=False)
        plans[name] = res["plan"]
        stats.append(dict(video=v["id"], kind=kind, S=tr.S, rep=0, nodes=res["nodes"], time=res["time_total"],
                          optimal=res["optimal"], gap=res["gap"]))
    # ---- viewer types (interpretable 3-scenario case)
    vt = Scen(v, [Params(alpha=a) for a in TYPES.values()])
    vt_plans = dict(zip([f"DP for {n} viewers" for n in TYPES], dp_plans(vt, K)))
    r_e = solve(vt, K, "exp", ls=False); r_r = solve(vt, K, "regret", ls=False)
    plans["Viewer-type SAA (3 types)"] = r_e["plan"]; plans["Viewer-type min-max regret"] = r_r["plan"]
    vt_plans.update({"Viewer-type SAA (3 types)": r_e["plan"], "Viewer-type min-max regret": r_r["plan"],
                     "Even spacing (K ads)": plans["Even spacing (K ads)"], "SAA S=50 (random draws)": plans["SAA S=50"]})
    Fvt = scenario_dp(vt, K)[2]
    vrows = []
    for name, p in vt_plans.items():
        reg = 100 * (1 - eval_plan(vt, p) / Fvt)
        for tname, rg in zip(TYPES, reg):
            vrows.append(dict(video=v["id"], vidx=vi, planned=name, truth=tname, regret_pct=rg, n_ads=len(p), plan=str(p)))
    # ---- out-of-sample evaluation
    rows, draws = [], []
    oracle_row = dict(video=v["id"], vidx=vi, minutes=nom.duration / 60, K=K, method="Oracle (per draw)",
                      oos_mean=Fo.mean(), oos_pct_oracle=100.0, regret_mean=0, regret_median=0, regret_p95=0,
                      regret_max=0, has_chapters=bool(nom.chapters))
    rows.append(oracle_row)
    for name, p in plans.items():
        F = eval_plan(oos, p)
        reg = 100 * (1 - F / Fo)
        assert reg.min() > -1e-7, (name, reg.min())
        rows.append(dict(video=v["id"], vidx=vi, minutes=nom.duration / 60, K=K, method=name, oos_mean=F.mean(),
                         oos_pct_oracle=100 * F.mean() / Fo.mean(), regret_mean=reg.mean(), regret_median=np.median(reg),
                         regret_p95=np.percentile(reg, 95), regret_max=reg.max(), has_chapters=bool(nom.chapters),
                         plan=str(p), **structure(nom, p, plans["Nominal DP"])))
        draws.append(pd.DataFrame(dict(video=v["id"], method=name, draw=np.arange(N_OOS), regret_pct=reg)))
    # sanity: eval_plan agrees with model.evaluate on a few draws
    for s in range(3):
        assert abs(eval_plan(oos.subset([s]), plans["SAA S=50"])[0] - evaluate(oos.insts[s], plans["SAA S=50"], LAM)["obj"]) < 1e-9
    print(f"video {vi} K={K} done in {time.perf_counter() - t0:.1f}s", flush=True)
    return rows, conv, vrows, stats, pd.concat(draws)


def main():
    rows, conv, vrows, stats, draws = [], [], [], [], []
    with Pool(NPROC) as pool:
        for r in pool.imap_unordered(video_task, range(len(load_videos()))):
            rows += r[0]; conv += r[1]; vrows += r[2]; stats += r[3]; draws.append(r[4])
    pd.DataFrame(rows).sort_values(["vidx", "method"]).to_csv(OUT / "oos.csv", index=False)
    pd.DataFrame(conv).sort_values(["vidx", "S_train", "rep"]).to_csv(OUT / "saa_convergence.csv", index=False)
    pd.DataFrame(vrows).sort_values(["vidx", "planned", "truth"]).to_csv(OUT / "viewer_types.csv", index=False)
    pd.DataFrame(stats).to_csv(OUT / "solver_stats.csv", index=False)
    pd.concat(draws).to_csv(OUT / "oos_draws.csv.gz", index=False, float_format="%.6g")


# ---------------------------------------------------------------- why VSS is ~0: Jensen gap is nearly plan-independent
def jensen():
    """For every video and every plan in oos.csv: F under the mean parameters vs held-out expected F.
    If E[F(x)] - F_mean(x) barely varies across plans x, the mean-value problem ranks plans like the SAA."""
    o = pd.read_csv(OUT / "oos.csv")
    o = o[o.method != "Oracle (per draw)"]
    vids = load_videos()
    rows = []
    for vi, g in o.groupby("vidx"):
        v = vids[vi]; mv = Scen(v, [Params(**MEAN_PARAMS)])
        for _, r in g.iterrows():
            p = [int(a) for a in r.plan.strip("[]").split(",") if a.strip()]
            fm = eval_plan(mv, p)[0]
            rows.append(dict(video=r.video, vidx=vi, method=r.method, F_mean_params=fm, EF_heldout=r.oos_mean,
                             jensen_gap=r.oos_mean - fm))
    j = pd.DataFrame(rows)
    j.to_csv(OUT / "jensen.csv", index=False)
    per = j.groupby("video").agg(sd_gap=("jensen_gap", "std"), sd_EF=("EF_heldout", "std"), gap=("jensen_gap", "mean"),
                                 EF=("EF_heldout", "mean"),
                                 corr=("EF_heldout", lambda x: np.corrcoef(x, j.loc[x.index, "F_mean_params"])[0, 1]))
    print(f"Jensen gap E[F]-F(mean theta): mean {100 * (per.gap / per.EF).mean():.3f}% of E[F]; "
          f"across-plan sd of gap / sd of E[F] = {(per.sd_gap / per.sd_EF).median():.3f} (median over videos); "
          f"rank corr proxy: median Pearson corr(E[F], F_mean) across plans = {per['corr'].median():.4f}")
    per.to_csv(OUT / "jensen_by_video.csv")


# ---------------------------------------------------------------- summary
def summary():
    o = pd.read_csv(OUT / "oos.csv")
    d = pd.read_csv(OUT / "oos_draws.csv.gz")
    g = o.groupby("method")
    s = pd.DataFrame(dict(videos=g.video.nunique(), oos_pct_oracle_mean=g.oos_pct_oracle.mean(),
                          regret_mean=g.regret_mean.mean(), regret_median_of_medians=g.regret_median.median(),
                          regret_p95_mean=g.regret_p95.mean(), regret_max_mean=g.regret_max.mean(),
                          regret_max_worst=g.regret_max.max(), n_ads_mean=g.n_ads.mean(), mean_pos=g.mean_pos.mean(),
                          first_pos=g.first_pos.mean(), chapter_share=g.chapter_share.mean(),
                          cliff_score=g.cliff_score.mean(), match_nominal=g.match_nominal.mean()))
    pooled = d.groupby("method").regret_pct.agg(pooled_p95=lambda x: np.percentile(x, 95), pooled_p99=lambda x: np.percentile(x, 99),
                                               pooled_max="max", pooled_mean="mean")
    s = s.join(pooled)
    s.index.name = "method"
    s.reset_index().to_csv(OUT / "summary.csv", index=False)
    print(s.round(3).to_string())
    # key numbers: VSS, EVPI, price of robustness
    w = o.pivot(index="video", columns="method", values="oos_mean")
    orc = w["Oracle (per draw)"]
    pct = lambda a: 100 * a / orc
    kn = []
    def add(name, ser, desc):
        kn.append(dict(metric=name, mean=ser.mean(), median=ser.median(), min=ser.min(), max=ser.max(),
                       share_positive=(ser > 1e-9).mean(), description=desc))
    add("VSS_pct (SAA50 - mean-param DP)", pct(w["SAA S=50"] - w["Mean-parameter DP"]), "value of the stochastic solution, % of E[oracle]")
    add("VSS_nominal_pct (SAA50 - nominal DP)", pct(w["SAA S=50"] - w["Nominal DP"]), "gain of SAA over the nominal plan, % of E[oracle]")
    add("EVPI_pct (oracle - SAA50)", pct(orc - w["SAA S=50"]), "expected value of perfect information, % of E[oracle]")
    add("EVPI_abs (oracle - SAA50)", orc - w["SAA S=50"], "absolute, objective units (impressions + lam*views)")
    add("VSS_abs (SAA50 - mean-param DP)", w["SAA S=50"] - w["Mean-parameter DP"], "absolute, objective units")
    add("SAA50_minus_even_pct", pct(w["SAA S=50"] - w["Even spacing (K ads)"]), "SAA vs even spacing, % of E[oracle]")
    rp = o.pivot(index="video", columns="method", values="regret_p95")
    rm = o.pivot(index="video", columns="method", values="regret_max")
    for rob in ("Max-min S=50", "Min-max regret S=50", "Min-max regret S=10", "Viewer-type min-max regret"):
        add(f"PoR_expected_loss_pct ({rob})", pct(w["SAA S=50"] - w[rob]), "expected-value loss vs SAA50, % of E[oracle]")
        add(f"p95_regret_change ({rob})", rp[rob] - rp["SAA S=50"], "per-video p95 regret, robust minus SAA50 (pct points)")
        add(f"max_regret_change ({rob})", rm[rob] - rm["SAA S=50"], "per-video max regret, robust minus SAA50 (pct points)")
    pl = o.pivot(index="video", columns="method", values="plan")
    for a, b in [("SAA S=50", "Nominal DP"), ("SAA S=50", "Mean-parameter DP"), ("Min-max regret S=50", "SAA S=50")]:
        add(f"identical_plan ({a} == {b})", (pl[a] == pl[b]).astype(float), "share of videos with the identical plan")
    st = pd.read_csv(OUT / "solver_stats.csv")
    for kind, gg in st.groupby("kind"):
        add(f"bnb_time_s ({kind}, T=100)", gg.time, "B&B solve time incl. per-scenario DPs, all S")
        add(f"bnb_nodes ({kind}, T=100)", gg.nodes.astype(float), "B&B nodes")
        add(f"bnb_proved_optimal ({kind}, T=100)", gg.optimal.astype(float), "share of solves proved optimal")
    c = pd.read_csv(OUT / "saa_convergence.csv")
    for S, gg in c.groupby("S_train"):
        per = gg.groupby("video").agg(ub=("insample_opt", "mean"), lb=("oos_mean", "mean"), orc=("oracle_mean", "first"),
                                      ws=("insample_wait_and_see", "mean"))
        add(f"MMW_gap_pct S={S}", 100 * (per.ub - per.lb) / per.orc, "mean_r in-sample SAA optimum minus mean_r OOS value, % of E[oracle]")
        add(f"SAA_oos_regret_pct S={S}", 100 * (1 - per.lb / per.orc), "E[oracle] minus OOS value of SAA plan, % of E[oracle]")
    cs = []
    for S, gg in c.groupby("S_train"):
        per = gg.groupby("video").agg(ub=("insample_opt", "mean"), lb=("oos_mean", "mean"), orc=("oracle_mean", "first"),
                                      ws=("insample_wait_and_see", "mean"), sd_lb=("oos_mean", "std"))
        cs.append(dict(S_train=S, ub_pct_oracle=(100 * per.ub / per.orc).mean(), lb_pct_oracle=(100 * per.lb / per.orc).mean(),
                       mmw_gap_pct=(100 * (per.ub - per.lb) / per.orc).mean(),
                       mmw_gap_pct_se=(100 * (per.ub - per.lb) / per.orc).sem(),
                       insample_wait_and_see_pct=(100 * per.ws / per.orc).mean(),
                       across_rep_sd_of_oos_pct=(100 * per.sd_lb / per.orc).mean(),
                       n_ads_mean=gg.n_ads.mean()))
    pd.DataFrame(cs).to_csv(OUT / "saa_convergence_summary.csv", index=False)
    print(pd.DataFrame(cs).round(4).to_string())
    v = pd.read_csv(OUT / "viewer_types.csv")
    vs = v.pivot_table(index="planned", columns="truth", values="regret_pct", aggfunc="mean")
    vs["mean_over_types"] = v.groupby("planned").regret_pct.mean()
    vs["worst_type_mean_over_videos"] = v.groupby(["planned", "video"]).regret_pct.max().groupby("planned").mean()
    vs.to_csv(OUT / "viewer_types_summary.csv")
    print(vs.round(3).to_string())
    wv = v.groupby(["planned", "video"]).regret_pct.agg(["mean", "max"]).groupby("planned").mean()
    for pnm, r in wv.iterrows():
        kn.append(dict(metric=f"viewer_types mean/worst-type regret ({pnm})", mean=r["mean"], median=np.nan, min=np.nan,
                       max=r["max"], share_positive=np.nan, description="mean over videos of (mean over 3 types, worst type) regret %; 'max' column = worst-type"))
    k = pd.DataFrame(kn)
    k.to_csv(OUT / "key_numbers.csv", index=False)
    print(k.round(4).to_string())
    e = OUT / "exact_small.csv"
    if e.exists():
        e = pd.read_csv(e)
        print(e.groupby(["T", "S", "objective"]).agg(milp_s=("milp_s", "median"), bnb_s=("bnb_s", "median"),
                                                     max_rel_diff=("rel_diff", lambda x: x.abs().max()),
                                                     timeouts=("milp_status", lambda x: (x != 0).sum())).round(5).to_string())


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name, f in [("exact", exact), ("brute", brute), ("main", main), ("jensen", jensen), ("summary", summary)]:
        if what in (name, "all"):
            t0 = time.time(); f(); print(f"== {name} done in {time.time() - t0:.0f}s", flush=True)
