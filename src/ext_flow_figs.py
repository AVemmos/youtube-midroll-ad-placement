"""Figures for track ext_flow (reads results/ext_flow/*.csv, writes figs/ext_flow/*.png)."""
import pathlib
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "ext_flow"
FIG = ROOT / "figs" / "ext_flow"; FIG.mkdir(parents=True, exist_ok=True)
C = {"blue": "#257de0", "orange": "#f47230", "aqua": "#00b894", "yellow": "#f2a600", "violet": "#6a4ce2", "grey": "#666666"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#999999",
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "text.color": "#191919", "axes.labelcolor": "#191919", "xtick.color": "#444444", "ytick.color": "#444444"})


def fig_scaling():
    d = pd.read_csv(RES / "scaling_flow.csv")
    g = d.groupby("T")
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    series = [("dp_s", "DP (model.solve_dp)", C["blue"], "-"), ("lp_s", "Flow LP (HiGHS simplex)", C["orange"], "-"),
              ("flow_milp_s", "Flow MILP (binary arcs)", C["aqua"], "-"), ("mc_milp_s", "McCormick MILP (results/scaling.csv)", C["violet"], "-")]
    for col, lab, col_, ls in series:
        if col not in d:
            continue
        m = g[col].median().dropna()
        ax.plot(m.index, m.values, ls, color=col_, lw=2, marker="o", ms=6, label=lab)
        ax.annotate(lab.split(" (")[0], (m.index[-1], m.values[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=9, color="#191919")
    tl = d[(d.get("mc_milp_status") == 1)]
    if len(tl):
        ax.axhline(60, color=C["grey"], lw=1, ls=":")
        ax.text(26, 66, "60 s MILP time limit (McCormick hits it at T=150)", fontsize=8, color=C["grey"])
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks([25, 50, 100, 150, 200, 400]); ax.set_xticklabels([25, 50, 100, 150, 200, 400])
    ax.set_xlim(20, 900)
    ax.set_xlabel("slots T  (K = 3 ads)"); ax.set_ylabel("solve time, seconds (median of 6 videos)")
    ax.set_title("Exact solve time (round 1; McCormick times copied from results/scaling.csv, NOT same-run; superseded by fig_flow_scaling_v2.png)", fontsize=8, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout(); fig.savefig(FIG / "fig_flow_scaling.png", dpi=160); plt.close(fig)


def fig_root_gap():
    s = pd.read_csv(RES / "side_constraints.csv")
    sc = pd.read_csv(RES / "scaling_flow.csv")
    groups = []
    mc0 = sc.loc[sc["T"] == 100, "mc_root_gap"].dropna() * 100
    fl0 = sc.loc[sc["T"] == 100, "flow_root_gap"].dropna() * 100
    groups.append(("No side constraint\n(T=100, K=3)", fl0, mc0))
    for eps in (0.03, 0.05, 0.08):
        a = s[(s.constraint == "C1_watch") & np.isclose(s.eps, eps)]
        fl = a[a.method == "flow_milp"]
        fl = fl[fl.subsample == True].root_gap * 100
        mc = a[a.method == "mccormick"].root_gap * 100
        groups.append((f"C1 watch loss\n<= {int(eps*100)}%", fl, mc))
    a = s[s.constraint == "C2_sponsor"]
    groups.append(("C2 sponsor read\nin window", a[(a.method == "flow_lp") & a.video.isin(a[a.method == "mccormick"].video)].root_gap * 100,
                   a[a.method == "mccormick"].root_gap * 100))
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    x = np.arange(len(groups)); w = 0.36
    for i, (lab, fl, mc) in enumerate(groups):
        for off, vals, col in ((-w / 2, fl, C["orange"]), (w / 2, mc, C["violet"])):
            ax.bar(i + off, vals.median(), w - 0.04, color=col, edgecolor="white", lw=2)
            jit = (np.random.default_rng(i).random(len(vals)) - 0.5) * w * 0.5
            ax.scatter(i + off + jit, vals, s=9, color="#191919", alpha=0.45, lw=0, zorder=3)
            ax.text(i + off, max(vals.max(), vals.median()) + 0.8, f"{vals.median():.1f}%", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([g[0] for g in groups], fontsize=8)
    ax.set_ylabel("root LP bound above true optimum, %")
    from matplotlib.patches import Patch
    ax.legend([Patch(color=C["orange"]), Patch(color=C["violet"])], ["Flow formulation", "McCormick formulation"], frameon=False, fontsize=8)
    ax.set_title("Root LP gap (bar = median, dots = instances; 20-video subsample for C1/C2)", fontsize=10, loc="left")
    fig.tight_layout(); fig.savefig(FIG / "fig_flow_root_gap.png", dpi=160); plt.close(fig)


def fig_side():
    s = pd.read_csv(RES / "side_constraints.csv")
    a = s[s.constraint == "C1_watch"]
    sub = set(a[a.method == "mccormick"].video)
    a = a[a.video.isin(sub)]
    meths = [("lagrangian_dp_repair", "Lagrangian DP\n+ repair", C["blue"]), ("lagrangian_ranked_paths", "Lagrangian\n+ path ranking", C["aqua"]),
             ("flow_milp", "Flow MILP", C["orange"]), ("mccormick", "McCormick MILP", C["violet"])]
    fig, axs = plt.subplots(1, 2, figsize=(9, 4))
    for i, (m, lab, col) in enumerate(meths):
        b = a[a.method == m]
        jit = (np.random.default_rng(i).random(len(b)) - 0.5) * 0.4
        axs[0].scatter(i + jit, b.s, s=12, color=col, alpha=0.8, lw=0)
        axs[0].plot([i - 0.25, i + 0.25], [b.s.median()] * 2, color="#191919", lw=2)
        gap = (b.gap_to_opt * 100).clip(lower=0)
        axs[1].bar(i, (b.optimal == True).mean() * 100, 0.6, color=col, edgecolor="white", lw=2)
        axs[1].text(i, (b.optimal == True).mean() * 100 + 1.5, f"{(b.optimal == True).mean()*100:.0f}%", ha="center", fontsize=8)
    axs[0].set_yscale("log"); axs[0].axhline(60, color=C["grey"], ls=":", lw=1)
    axs[0].text(-0.4, 70, "60 s limit", fontsize=8, color=C["grey"])
    for ax in axs:
        ax.set_xticks(range(len(meths))); ax.set_xticklabels([m[1] for m in meths], fontsize=8)
    axs[0].set_ylabel("solve time, s (line = median)")
    axs[1].set_ylabel("instances solved to optimality, %"); axs[1].set_ylim(0, 110)
    fig.suptitle(f"C1 watch-time cap, {len(sub)} videos x 3 caps (T=100, K=budget)", fontsize=10, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(FIG / "fig_flow_side_c1.png", dpi=160); plt.close(fig)


if __name__ == "__main__":
    fig_scaling(); fig_root_gap(); fig_side()
    print("figs written to", FIG)
