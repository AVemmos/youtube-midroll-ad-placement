"""Round-2 ext_flow figures and summary (reads results/ext_flow/v2/*.csv; writes figs/ext_flow/*_v2.png and
results/ext_flow/v2/summary_v2.md). Every ratio in a title is computed from same-run data."""
import pathlib
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "ext_flow"
V2 = RES / "v2"
FIG = ROOT / "figs" / "ext_flow"; FIG.mkdir(parents=True, exist_ok=True)
C = {"blue": "#257de0", "orange": "#f47230", "aqua": "#00b894", "yellow": "#f2a600", "magenta": "#ee7fac", "green": "#008a17", "grey": "#666666"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#999999",
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "text.color": "#191919", "axes.labelcolor": "#191919", "xtick.color": "#444444", "ytick.color": "#444444"})
L = []
p = L.append


def scaling_table():
    f = pd.read_csv(V2 / "scaling_fast_v2.csv")
    m = pd.read_csv(V2 / "milp_runs_v2.csv")
    fl = m[m.kind == "scale_flow"].set_index(["video", "T"])
    mc = m[m.kind == "scale_mc"].set_index(["video", "T"])
    f = f.set_index(["video", "T"])
    f["flow_milp_s"] = fl.milp_wall_s; f["flow_milp_status"] = fl.milp_status
    f["mc_milp_s"] = mc.milp_wall_s; f["mc_milp_status"] = mc.milp_status
    f["flow_milp_ok"] = (fl["eval"].reindex(f.index) - f.dp_val).abs() < 1e-6 * f.dp_val
    f["mc_ok"] = (mc["eval"].reindex(f.index) - f.dp_val).abs() < 1e-6 * f.dp_val
    return f.reset_index()


def fig_scaling(f):
    g = f.groupby("T")
    t100 = f[f["T"] == 100]
    r_mc_lp = (t100.mc_milp_s / t100.lp_s)
    r_lp_dp = (t100.lp_s / t100.dp_vec_s)
    fig, ax = plt.subplots(figsize=(7.0, 5.2))
    series = [("dp_s", "DP, pure Python (model.solve_dp)", C["blue"]), ("dp_vec_s", "DP, numpy-vectorised", C["green"]),
              ("graph_dp_s", "Bellman recursion on the flow graph", C["aqua"]), ("lp_s", "Flow LP (HiGHS simplex)", C["orange"]),
              ("flow_milp_s", "Flow MILP (binary arcs)", C["yellow"]), ("mc_milp_s", "McCormick MILP", C["magenta"])]
    for col, lab, cc in series:
        md = g[col].median().dropna()
        ax.plot(md.index, md.values, "-", color=cc, lw=2, marker="o", ms=6, label=lab)
    ax.axhline(60, color=C["grey"], lw=1, ls=":")
    ax.text(220, 70, "60 s MILP limit", fontsize=8, color=C["grey"])
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks([25, 50, 100, 150, 200, 400]); ax.set_xticklabels([25, 50, 100, 150, 200, 400])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel("slots T  (K = 3 ads)"); ax.set_ylabel("seconds (median of 6 videos, same run)")
    ncens = int((t100.mc_milp_status == 1).sum())
    ax.set_title(f"Same-run solve times. At T=100: McCormick MILP / flow LP = {r_mc_lp.median():.0f}x (range {r_mc_lp.min():.0f}-{r_mc_lp.max():.0f}x,\n"
                 f"{ncens} of {len(t100)} McCormick runs censored at 60 s);\n"
                 f"flow LP / vectorised DP = {r_lp_dp.median():.0f}x. The flow LP's value is a tight (0% gap) bound, not speed.",
                 fontsize=9, loc="left")
    ax.legend(frameon=False, fontsize=7.5, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.14))
    fig.tight_layout(); fig.savefig(FIG / "fig_flow_scaling_v2.png", dpi=160); plt.close(fig)
    return r_mc_lp, r_lp_dp


def fig_side(s):
    a = s[(s.constraint == "C1_watch") & (s.in_milp_subsample == True)]
    meths = [("lagrangian_dp_repair", "Lagrangian DP\n+ repair", C["blue"]), ("lagrangian_ranked_paths", "Lagrangian\n+ path ranking", C["aqua"]),
             ("flow_milp", "Flow MILP", C["orange"]), ("mccormick", "McCormick MILP", C["magenta"])]
    fig, axs = plt.subplots(1, 2, figsize=(9, 4))
    for i, (m, lab, col) in enumerate(meths):
        b = a[a.method == m]
        jit = (np.random.default_rng(i).random(len(b)) - 0.5) * 0.4
        axs[0].scatter(i + jit, b.s, s=14, color=col, alpha=0.85, lw=0)
        axs[0].plot([i - 0.25, i + 0.25], [b.s.median()] * 2, color="#191919", lw=2)
        pr = (b.proven_optimal == True).mean() * 100
        axs[1].bar(i, pr, 0.6, color=col, edgecolor="white", lw=2)
        axs[1].text(i, pr + 1.5, f"{int((b.proven_optimal == True).sum())}/{len(b)}", ha="center", fontsize=8)
    axs[0].set_yscale("log"); axs[0].axhline(60, color=C["grey"], ls=":", lw=1)
    axs[0].text(-0.4, 70, "60 s limit", fontsize=8, color=C["grey"])
    for ax in axs:
        ax.set_xticks(range(len(meths))); ax.set_xticklabels([m[1] for m in meths], fontsize=8)
    axs[0].set_ylabel("wall time, s (line = median)")
    axs[1].set_ylabel("instances with a proof of optimality, %"); axs[1].set_ylim(0, 112)
    nv = a.video.nunique()
    fig.suptitle(f"C1 watch-time cap: {nv} videos x 3 caps (T=100, K=budget); MILPs one per fresh process, 2 at a time",
                 fontsize=10, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(FIG / "fig_flow_side_c1_v2.png", dpi=160); plt.close(fig)


def fig_root_gap(s):
    groups = []
    for eps in (0.03, 0.05, 0.08):
        a = s[(s.constraint == "C1_watch") & np.isclose(s.eps, eps) & (s.in_milp_subsample == True)]
        groups.append((f"C1 watch loss\n<= {int(eps * 100)}%", a[a.method == "flow_milp"].root_gap * 100, a[a.method == "mccormick"].root_gap * 100,
                       a[a.method == "flow_lp_bound"].root_gap * 100))
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    w = 0.26
    for i, (lab, fm, mc, lp) in enumerate(groups):
        for off, vals, col in ((-w, lp, C["aqua"]), (0, fm, C["orange"]), (w, mc, C["magenta"])):
            vals = vals.dropna()
            ax.bar(i + off, vals.median(), w - 0.03, color=col, edgecolor="white", lw=2)
            ax.scatter(i + off + (np.random.default_rng(i).random(len(vals)) - 0.5) * w * 0.5, vals, s=9, color="#191919", alpha=0.45, lw=0, zorder=3)
            ax.text(i + off, max(vals.max(), vals.median()) + 0.8, f"{vals.median():.1f}%", ha="center", fontsize=8)
    ax.set_xticks(range(len(groups))); ax.set_xticklabels([g[0] for g in groups], fontsize=8)
    ax.set_ylabel("LP relaxation above the proven optimum, %")
    from matplotlib.patches import Patch
    ax.legend([Patch(color=C["aqua"]), Patch(color=C["orange"]), Patch(color=C["magenta"])],
              ["Flow LP + watch-time row", "Flow MILP root LP (f <= U z)", "McCormick root LP"], frameon=False, fontsize=8,
              ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.14))
    ax.set_title("Root relaxation gap on the C1 MILP subsample (bar = median, dots = instances with a proven optimum)", fontsize=9, loc="left")
    fig.tight_layout(); fig.savefig(FIG / "fig_flow_root_gap_v2.png", dpi=160); plt.close(fig)


def main():
    d = pd.read_csv(RES / "lp_exactness.csv")
    p(f"## A0. LP exactness (round 1, lp_exactness.csv): {len(d)} videos, {d.channel.nunique()} channels, T=100, K=budget\n")
    p(f"- max |LP - solve_dp| = {d.abs_err_lp_dp.max():.2e}; max |LP - evaluate(LP path)| = {d.abs_err_lp_eval.max():.2e}; "
      f"max |Bellman graph DP - solve_dp| = {(d.graph_dp_val - d.dp_val).abs().max():.2e}")
    p(f"- LP vertex is a single path on {(d.lp_positive_arcs == d.path_len).sum()}/{len(d)}; same plan as solve_dp on {d.same_plan.sum()}/{len(d)}; "
      f"nodes median {d.n_nodes.median():.0f}, arcs median {d.n_arcs.median():.0f}\n")
    f = scaling_table(); f.to_csv(V2 / "scaling_v2.csv", index=False)
    r_mc_lp, r_lp_dp = fig_scaling(f)
    p("## A. Scaling, same run (scaling_v2.csv = scaling_fast_v2.csv + milp_runs_v2.csv), K=3\n")
    p(f"videos: {f.video.nunique()}, channels: {f.channel.nunique()}")
    p("| T | arcs | max abs err LP/DP | DP py s | DP vec s | Bellman s | flow LP s | flow MILP s (status 1 / n) | McCormick s (status 1 / n) |")
    p("|---|---|---|---|---|---|---|---|---|")
    for T, g in f.groupby("T"):
        fm = g.flow_milp_s.dropna(); mc = g.mc_milp_s.dropna()
        p(f"| {T} | {g.n_arcs.median():.0f} | {g.abs_err.max():.1e} | {g.dp_s.median():.4f} | {g.dp_vec_s.median():.5f} | {g.graph_dp_s.median():.5f} | "
          f"{g.lp_s.median():.4f} | " + (f"{fm.median():.2f} ({int((g.flow_milp_status == 1).sum())}/{len(fm)})" if len(fm) else "-") + " | "
          + (f"{mc.median():.2f} ({int((g.mc_milp_status == 1).sum())}/{len(mc)})" if len(mc) else "-") + " |")
    p(f"\nT=100 same-run ratios: McCormick/flow LP median {r_mc_lp.median():.1f}x (min {r_mc_lp.min():.1f}, max {r_mc_lp.max():.1f}); "
      f"flow LP / vectorised DP median {r_lp_dp.median():.1f}x; flow LP / pure-Python DP median {(f[f['T'] == 100].lp_s / f[f['T'] == 100].dp_s).median():.2f}x; "
      f"flow LP / Bellman on graph median {(f[f['T'] == 100].lp_s / f[f['T'] == 100].graph_dp_s).median():.1f}x")
    p(f"flow MILP equals DP (status 0 rows): {int(f[f.flow_milp_status == 0].flow_milp_ok.sum())}/{int((f.flow_milp_status == 0).sum())}; "
      f"McCormick equals DP (status 0 rows): {int(f[f.mc_milp_status == 0].mc_ok.sum())}/{int((f.mc_milp_status == 0).sum())}")
    m = pd.read_csv(V2 / "milp_runs_v2.csv")
    p(f"\nMILP protocol check: {len(m)} runs, status 1 = {int((m.milp_status == 1).sum())}, all with wall >= 0.98*limit: "
      f"{bool(((m.milp_status != 1) | (m.milp_wall_s >= 0.98 * m.limit)).all())}; max sleep during a solve {m.milp_sleep_s.max():.3f} s; "
      f"load average during runs median {m.milp_load_before.median():.1f} (max {m.milp_load_before.max():.1f}); reruns {int(m.rerun.sum())}")

    lc = pd.read_csv(V2 / "lagr_cost.csv")
    p(f"\n## B. Lagrangian of the ad budget: algorithmic cost (lagr_cost.csv, {len(lc)} videos, {lc.channel.nunique()} channels)\n")
    p(f"- OPT(n) concave in n on n=0..8: {int(lc.concave_0_8.sum())}/{len(lc)}; on n=0..n_max: {int(lc.concave_all.sum())}/{len(lc)}; "
      f"zero duality gap (rel < 1e-9): {int((lc.gap_rel < 1e-9).sum())}/{len(lc)}; budget binding: {int(lc.binding.sum())}/{len(lc)}")
    p(f"- DP cell updates: layered DP for K median {lc.cells_layered_K.median():,.0f}; all budgets 0..max(n_max,8) median {lc.cells_all_budgets.median():,.0f}; "
      f"audience-weighted Lagrangian bound (66 O(T^2) DPs) median {lc.cells_weighted_bound.median():,.0f} = "
      f"{lc.ratio_weighted_over_layered.median():.1f}x the layered DP (range {lc.ratio_weighted_over_layered.min():.1f}-{lc.ratio_weighted_over_layered.max():.1f}x)")
    p(f"- same implementation (numpy): layered DP for K median {1e3 * lc.t_vec_dp_K_s.median():.2f} ms; one unbudgeted graph DP (one mu) "
      f"{1e3 * lc.t_graph_dp_unbudgeted_one_mu_s.median():.2f} ms; layered graph DP {1e3 * lc.t_graph_dp_layered_s.median():.2f} ms")
    p(f"- weighted bound relative gap: mean {100 * lc.weighted_gap_rel.mean():.1f}%, median {100 * lc.weighted_gap_rel.median():.1f}%, "
      f"min {100 * lc.weighted_gap_rel.min():.1f}%, max {100 * lc.weighted_gap_rel.max():.1f}% (negative result)")

    s = pd.read_csv(V2 / "side_constraints_v2.csv")
    fig_side(s); fig_root_gap(s)
    c1 = s[s.constraint == "C1_watch"]
    p(f"\n## C1. Watch-time cap (side_constraints_v2.csv; {c1.video.nunique()} videos, {c1.channel.nunique()} channels x 3 eps)\n")
    p("reference optimum source: " + ", ".join(f"{k}: {v}" for k, v in c1[c1.method == "flow_lp_bound"].ref_source.value_counts().items()))
    p("\n| eps | binding | method | n | median s | max s | proven optimal | matches ref | median root/bound gap |")
    p("|---|---|---|---|---|---|---|---|---|")
    for eps, g in c1.groupby("eps"):
        nb = g[g.method == "flow_lp_bound"]
        for mth in ("flow_lp_bound", "lagrangian_dp_repair", "lagrangian_ranked_paths", "flow_milp", "mccormick"):
            h = g[g.method == mth]
            if not len(h):
                continue
            prov = "-" if mth == "flow_lp_bound" else f"{int((h.proven_optimal == True).sum())}/{len(h)}"
            mt = "-" if mth == "flow_lp_bound" else f"{int((h.matches_ref == True).sum())}/{int(h.ref_opt.notna().sum())}"
            gap = (f"{100 * h.root_gap.median():.2f}%" if mth in ("flow_lp_bound", "flow_milp", "mccormick")
                   else (f"{100 * h.bound_gap.median():.2f}% (dual-primal)" if mth == "lagrangian_dp_repair" else "-"))
            p(f"| {eps:.2f} | {int(nb.binding.sum())}/{len(nb)} | {mth} | {len(h)} | {h.s.median():.3f} | {h.s.max():.2f} | {prov} | {mt} | {gap} |")
    sub = c1[c1.in_milp_subsample == True]
    for mth in ("lagrangian_ranked_paths", "lagrangian_dp_repair", "flow_milp", "mccormick"):
        h = sub[sub.method == mth]
        st = f", status 1 (time limit) {int((h.status == 1).sum())}" if mth in ("flow_milp", "mccormick") else ""
        p(f"- MILP subsample ({sub.video.nunique()} videos x 3 eps) {mth}: median {h.s.median():.2f} s, proven optimal "
          f"{int((h.proven_optimal == True).sum())}/{len(h)}, matches reference {int((h.matches_ref == True).sum())}/{len(h)}{st}")
    lpb = c1[(c1.method == "flow_lp_bound") & (c1.in_milp_subsample == True)].set_index(["video", "eps"]).bound
    fr = m[m.kind == "c1_flow"].set_index(["video", "eps"]).root_lp
    dd = ((lpb.reindex(fr.index) - fr).abs() / fr)
    p(f"- flow-MILP root LP (z relaxed, f <= U z) vs plain flow LP + watch row: max rel. diff {dd.max():.1e} on {len(dd)} instances "
      f"(the linking rows add nothing at the root)")
    c2 = s[s.constraint == "C2_sponsor"]
    mc = c2[c2.method == "mccormick"]; fl = c2[c2.method == "flow_lp"]
    p(f"\n## C2. Sponsor read in window (formulation demo; side_constraints_v2.csv, {fl.video.nunique()} videos, {fl.channel.nunique()} channels)\n")
    p(f"- flow LP integral and equal to evaluate_joint: {int(fl.proven_optimal.sum())}/{len(fl)}; McCormick MILP ({len(mc)} videos): median {mc.s.median():.1f} s, "
      f"status 1 {int((mc.status == 1).sum())}/{len(mc)}, proven {int((mc.proven_optimal == True).sum())}/{len(mc)}, matches flow optimum "
      f"{int((mc.matches_ref == True).sum())}/{len(mc)}, median root LP gap {100 * mc.root_gap.median():.1f}%")
    cs = pd.read_csv(V2 / "c2_sensitivity_summary.csv")
    p("\n" + cs.round(5).to_string(index=False))
    (V2 / "summary_v2.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
