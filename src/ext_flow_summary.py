"""Summary tables for notes/ext_flow.md, computed from results/ext_flow/*.csv -> results/ext_flow/summary.md"""
import pathlib
import numpy as np, pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "ext_flow"
L = []
p = L.append

# (A) exactness
d = pd.read_csv(RES / "lp_exactness.csv")
p("## A. LP exactness, 168 videos, T=100, K=budget (lp_exactness.csv)\n")
p(f"- instances: {len(d)}; max |LP - solve_dp| = {d.abs_err_lp_dp.max():.2e}; max |LP - evaluate(LP path)| = {d.abs_err_lp_eval.max():.2e}; "
  f"max |graph Bellman DP - solve_dp| = {(d.graph_dp_val - d.dp_val).abs().max():.2e}")
p(f"- LP vertex is a single path (positive arcs = path length) on {(d.lp_positive_arcs == d.path_len).sum()}/{len(d)}; "
  f"same plan as solve_dp on {d.same_plan.sum()}/{len(d)}; feasible() on {d.lp_feasible.sum()}/{len(d)}")
p(f"- size: nodes median {d.n_nodes.median():.0f} (max {d.n_nodes.max()}), arcs median {d.n_arcs.median():.0f} (max {d.n_arcs.max()})")
p(f"- median time: solve_dp {d.dp_s.median()*1e3:.1f} ms, graph build {d.build_s.median()*1e3:.1f} ms, flow LP {d.lp_s.median()*1e3:.1f} ms, "
  f"Bellman DP on graph {d.graph_dp_s.median()*1e3:.1f} ms\n")

s = pd.read_csv(RES / "scaling_flow.csv")
p("## A. Scaling, 6 videos (same as results/scaling.csv), K=3 (scaling_flow.csv; McCormick columns copied from results/scaling.csv)\n")
p("| T | nodes | arcs | max abs err LP vs DP/eval | DP s | flow LP s | flow MILP s | McCormick MILP s | McCormick root gap | flow root gap |")
p("|---|---|---|---|---|---|---|---|---|---|")
for T, g in s.groupby("T"):
    mc = g.mc_milp_s.dropna() if "mc_milp_s" in g else pd.Series(dtype=float)
    p(f"| {T} | {g.n_nodes.median():.0f} | {g.n_arcs.median():.0f} | {g.abs_err.max():.1e} | {g.dp_s.median():.4f} | {g.lp_s.median():.4f} | "
      + (f"{g.flow_milp_s.median():.2f}" if g.flow_milp_s.notna().any() else "-") + " | "
      + (f"{mc.median():.2f} (n={len(mc)}, {int((g.mc_milp_status == 1).sum())} time-outs)" if len(mc) else "not run") + " | "
      + (f"{100*g.mc_root_gap.median():.1f}%" if g.mc_root_gap.notna().any() else "-") + f" | {100*g.flow_root_gap.abs().max():.1e}% |")
p("")

# (B) Lagrangian budget
b = pd.read_csv(RES / "lagrangian_budget.csv")
p("## B. Lagrangian relaxation of the ad budget, 168 videos (lagrangian_budget.csv)\n")
p(f"- dp_all_budgets vs solve_dp for K=0..8: max diff {b.check_dp_all_vs_solve_dp.max():.1e}")
p(f"- duality gap min_mu L(mu)+mu K - OPT(K): zero (< 1e-9 relative) on {(b.gap_rel < 1e-9).sum()}/{len(b)}; max abs {b.gap_abs.max():.1e}; "
  f"envelope vs bisection max diff {(b.dual_envelope - b.dual_bisection).abs().max():.1e}")
p(f"- OPT(n) concave on n=0..8: {b.concave_0_8.sum()}/{len(b)}; concave on n=0..n_max: {b.concave_all.sum()}/{len(b)}; "
  f"largest second difference (0..8): {b.max_second_diff_0_8.max():.2e}")
p(f"- budget binding (unbudgeted optimum uses more than K ads): {(b.n_unbudgeted_opt > b.K).sum()}/{len(b)}; mu* median {b.mu_star.median():.4f}")
p(f"- audience-weighted O(T^2) bound: relative gap mean {100*b.weighted_gap_rel.mean():.1f}%, median {100*b.weighted_gap_rel.median():.1f}%, "
  f"max {100*b.weighted_gap_rel.max():.1f}%")
p(f"- median time: solve_dp(K) {b.dp_K_s.median()*1e3:.1f} ms; vectorised DP for all n<=max(n_max,8) {b.dp_all_s.median()*1e3:.2f} ms; "
  f"bisection on the dual {b.bisection_s.median()*1e3:.2f} ms; weighted bound (62 O(T^2) DPs) {b.weighted_s.median()*1e3:.0f} ms\n")

# (C) side constraints
c = pd.read_csv(RES / "side_constraints.csv")
p("## C1. Watch-time cap (side_constraints.csv)\n")
c1 = c[c.constraint == "C1_watch"]
p("| eps | binding | method | n | median s | max s | optimal | median root/bound gap | mean gap to opt | feasible |")
p("|---|---|---|---|---|---|---|---|---|---|")
for eps, g in c1.groupby("eps"):
    nb = g[g.method == "flow_lp_bound"]
    bind = f"{int(nb.binding.sum())}/{len(nb)}"
    for m in ("flow_lp_bound", "lagrangian_dp_repair", "lagrangian_ranked_paths", "flow_milp", "mccormick"):
        h = g[g.method == m]
        if not len(h):
            continue
        if m == "flow_lp_bound":
            gap = f"{100*h.root_gap.median():.2f}% (LP)"
            opt = "-"; feas = "-"; gto = "-"
        elif m in ("flow_milp", "mccormick"):
            gap = f"{100*h.root_gap.median():.2f}% (root LP)"
            opt = f"{int((h.optimal == True).sum())}/{len(h)}"; feas = f"{int((h.feasible == True).sum())}/{len(h)}"
            gto = f"{100*h.gap_to_opt.mean():.3f}%"
        elif m == "lagrangian_dp_repair":
            gap = f"{100*h.bound_gap.median():.2f}% (dual vs primal)"
            opt = f"{int((h.optimal == True).sum())}/{len(h)}"; feas = f"{int((h.feasible == True).sum())}/{len(h)}"
            gto = f"{100*h.gap_to_opt.mean():.3f}%"
        else:
            gap = f"proof on {int((h.proven == True).sum())}/{len(h)}"; opt = f"{int((h.optimal == True).sum())}/{len(h)}"
            feas = f"{int((h.feasible == True).sum())}/{len(h)}"; gto = f"{100*h.gap_to_opt.mean():.3f}%"
        p(f"| {eps:.2f} | {bind} | {m} | {len(h)} | {h.s.median():.3f} | {h.s.max():.2f} | {opt} | {gap} | {gto} | {feas} |")
lagdual = c1[c1.method == "lagrangian_dp_repair"]
p(f"\n- reference optimum source: " + ", ".join(f"{k}: {v}" for k, v in c1[c1.method == "flow_lp_bound"].opt_source.value_counts().items()))
p(f"- flow LP bound equals Lagrangian dual (|diff| < 1e-6) on {int(lagdual.lp_equals_lag.sum())}/{len(lagdual)} instances")
# head-to-head on the subsample
sub = c1[c1.subsample == True]
vids = set(c1[c1.method == "mccormick"].video)
hh = c1[c1.video.isin(vids)]
for m in ("flow_milp", "mccormick", "lagrangian_ranked_paths", "lagrangian_dp_repair"):
    h = hh[hh.method == m]
    st = f", time-outs {int((h.status == 1).sum())}" if "status" in h and h.status.notna().any() else ""
    fin = h.bound.dropna()
    p(f"- subsample ({len(vids)} videos x 3 eps) {m}: median {h.s.median():.2f} s, mean {h.s.mean():.2f} s, optimal {int((h.optimal == True).sum())}/{len(h)}{st}"
      + (f", median final MIP gap {100*h.mip_gap.median():.2f}%" if "mip_gap" in h and h.mip_gap.notna().any() else ""))
p("")
p("## C2. Sponsor read in window, 1.5x abandonment (side_constraints.csv)\n")
c2 = c[c.constraint == "C2_sponsor"]
fl = c2[c2.method == "flow_lp"]; ad = c2[c2.method == "augmented_dp"]; mc = c2[c2.method == "mccormick"]; cr = c2[c2.method == "creator_slot_fixed"]
p(f"- videos with a sponsor segment: {len(fl)}; flow LP integral & equal to evaluate_joint (1e-7): {int(fl.optimal.sum())}/{len(fl)}, "
  f"root gap 0 on {int((fl.root_gap == 0).sum())}/{len(fl)}; augmented Bellman DP equal: {int(ad.optimal.sum())}/{len(ad)}; feasible {int(fl.feasible.sum())}/{len(fl)}")
p(f"- median time: flow LP {fl.s.median()*1e3:.1f} ms, augmented DP {ad.s.median()*1e3:.1f} ms; McCormick MILP ({len(mc)} videos): median {mc.s.median():.1f} s, "
  f"time-outs {int((mc.status == 1).sum())}/{len(mc)}, optimal {int((mc.optimal == True).sum())}/{len(mc)}, mean gap to opt {100*mc.gap_to_opt.mean():.3f}%, "
  f"median root LP gap {100*mc.root_gap.median():.1f}%, median final MIP gap {100*mc.mip_gap.median():.1f}%, feasible {int((mc.feasible == True).sum())}/{len(mc)}")
p(f"- moving the sponsor read within +-1 min (vs fixing it at the creator's slot, mid-rolls re-optimised): mean gain {100*cr.gap_to_opt.mean():.3f}% of objective, "
  f"max {100*cr.gap_to_opt.max():.3f}%, zero on {int((cr.gap_to_opt < 1e-9).sum())}/{len(cr)}")
(RES / "summary.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
