"""Figures for the scale track (reads results/ext_scale/*.csv, writes figs/ext_scale/*.png)."""
import sys, pathlib
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from ext_scale import RES, FIG

CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": TXT2, "axes.labelcolor": TXT, "xtick.color": TXT2,
                     "ytick.color": TXT2, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
SET_ORDER = ["alpha=1.5", "alpha=0", "alpha=-1.5", "mean-params", "eta=0, alpha=0"]


def fig_rules():
    s = pd.read_csv(RES / "sensitivity_alpha.csv")
    s = s[s.kind == "gain share (videos with chapters)"]
    plans = ["Local search (1-swap)", "Greedy", "Even, snapped to chapter", "Chapter breaks", "Even spacing",
             "Every 4 minutes", "Random feasible (mean of 20)", "Lowest-interest moments"]
    fig, axs = plt.subplots(1, len(SET_ORDER), figsize=(13, 3.6), sharey=True)
    for ax, st in zip(axs, SET_ORDER):
        x = s[s.setting == st].set_index("plan").loc[plans]
        y = np.arange(len(plans))[::-1]
        ax.errorbar(x["mean"], y, xerr=[x["mean"] - x.ci_lo, x.ci_hi - x["mean"]], fmt="o", ms=5, color=CAT[0],
                    ecolor=CAT[0], elinewidth=2, capsize=0)
        for p, yy in zip(["Chapter breaks", "Lowest-interest moments"], [y[plans.index("Chapter breaks")], y[plans.index("Lowest-interest moments")]]):
            ax.plot(x.loc[p, "mean"], yy, "o", ms=7, color=CAT[1], zorder=3)
        ax.set_xlim(0.72, 1.01); ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
        ax.set_title(st, fontsize=9, color=TXT)
        ax.set_xlabel("gain share")
    axs[0].set_yticks(np.arange(len(plans))[::-1]); axs[0].set_yticklabels(plans)
    n = int(s.n_videos.iloc[0]); c = int(s.n_channels.iloc[0])
    fig.suptitle(f"Gain share of each rule at the optimal ad count, by viewer-model setting (simulated; {n} videos with chapters, {c} channels; "
                 "95% channel-cluster CIs). Orange = the two report claims.", fontsize=9, color=TXT, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(FIG / "fig1_rules_by_setting.png", bbox_inches="tight"); plt.close(fig)


def fig_uplift():
    u = pd.read_csv(RES / "uplift_decomposition.csv")
    u = u[(u.subset_type == "all") & u.metric.str.startswith("impressions")]
    comps = [("total: optimal vs every 4 min", "Total (optimal vs every 4 min)"),
             ("ad-count effect: even at optimal count vs every 4 min", "Ad-count effect"),
             ("position effect: optimal vs even, same count", "Position effect (same count)"),
             ("matched count: optimal at every-4-min count vs every 4 min", "Optimal at every-4-min count")]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    w = 0.19
    for i, (k, lab) in enumerate(comps):
        x = u[u.component == k].set_index("setting").loc[SET_ORDER]
        pos = np.arange(len(SET_ORDER)) + (i - 1.5) * (w + 0.02)
        ax.bar(pos, x["mean"], width=w, color=CAT[i], label=lab)
        ax.errorbar(pos, x["mean"], yerr=[x["mean"] - x.ci_lo, x.ci_hi - x["mean"]], fmt="none", ecolor=TXT, elinewidth=1)
    ax.set_xticks(np.arange(len(SET_ORDER))); ax.set_xticklabels(SET_ORDER)
    ax.axhline(0, color=TXT2, lw=0.8); ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.set_ylabel("impressions change, % of every-4-min")
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper left")
    n, c = int(u.n_videos.iloc[0]), int(u.n_channels.iloc[0])
    ax.set_title(f"Ad-impression uplift over 'one ad every 4 minutes', split into ad count and position (simulated; {n} videos, {c} channels; 95% cluster CIs)",
                 fontsize=9, color=TXT, loc="left")
    fig.tight_layout(); fig.savefig(FIG / "fig2_uplift_decomposition.png", bbox_inches="tight"); plt.close(fig)


def fig_cross():
    c = pd.read_csv(RES / "cross_eval.csv")
    c = c[c.metric == "gain_share"]
    order = ["alpha=1.5", "alpha=0", "alpha=-1.5"]
    M = c.pivot_table(index="opt_under", columns="eval_under", values="mean").loc[order, order]
    L = c.pivot_table(index="opt_under", columns="eval_under", values="ci_lo").loc[order, order]
    H = c.pivot_table(index="opt_under", columns="eval_under", values="ci_hi").loc[order, order]
    fig, ax = plt.subplots(figsize=(4.8, 4))
    im = ax.imshow(M.values, cmap="Blues", vmin=0.85, vmax=1.0)
    for i in range(3):
        for j in range(3):
            v = M.values[i, j]
            ax.text(j, i, f"{v:.3f}\n[{L.values[i, j]:.3f}, {H.values[i, j]:.3f}]", ha="center", va="center", fontsize=8,
                    color="white" if v > 0.95 else TXT)
    ax.set_xticks(range(3)); ax.set_xticklabels(order); ax.set_yticks(range(3)); ax.set_yticklabels(order)
    ax.set_xlabel("scored under (true viewers)"); ax.set_ylabel("plan optimised under")
    fig.colorbar(im, ax=ax, fraction=0.046, label="gain share")
    n, ch = int(c.n_videos.iloc[0]), int(c.n_channels.iloc[0])
    ax.set_title(f"Cross-evaluation, gain share (simulated;\n{n} videos, {ch} channels; 95% cluster CIs)", fontsize=9, color=TXT, loc="left")
    fig.tight_layout(); fig.savefig(FIG / "fig3_cross_eval.png", bbox_inches="tight"); plt.close(fig)


def fig_pareto():
    p = pd.read_csv(RES / "pareto_v3.csv")
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, ym, ylab in [(axs[0], "impressions", "ad impressions per view"), (axs[1], "ads_per_10min", "ads per 10 minutes")]:
        for g in sorted(set(p.genre) - {"all"}):
            x = p[(p.genre == g)]
            xs = x[x.metric == "watch_loss_pct"].sort_values("lam"); ys = x[x.metric == ym].sort_values("lam")
            ax.plot(xs["mean"].values, ys["mean"].values, color="#c8c8c8", lw=1)
        a = p[p.genre == "all"]
        xs = a[a.metric == "watch_loss_pct"].sort_values("lam"); ys = a[a.metric == ym].sort_values("lam")
        ax.errorbar(xs["mean"], ys["mean"], xerr=[xs["mean"] - xs.ci_lo, xs.ci_hi - xs["mean"]],
                    yerr=[ys["mean"].values - ys.ci_lo.values, ys.ci_hi.values - ys["mean"].values], fmt="-o", ms=4, lw=2, color=CAT[0])
        for lam, xx, yy in zip(xs.lam, xs["mean"], ys["mean"]):
            if lam in (0.5, 5, 10, 20, 50, 100, 200):
                ax.annotate(f"λ={lam:g}", (xx, yy), textcoords="offset points", xytext=(5, -10), fontsize=7, color=TXT2)
        ax.set_xlabel("watch time lost vs no ads (%)"); ax.set_ylabel(ylab); ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
    n, c = int(p.n_videos.max()), int(p.n_channels.max())
    fig.suptitle(f"Revenue vs watch-time trade-off, K=8 (simulated, alpha=1.5; {n} videos, {c} channels). Blue = all videos with 95% cluster CIs; grey = one line per genre",
                 fontsize=9, color=TXT, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(FIG / "fig4_pareto.png", bbox_inches="tight"); plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    fig_rules(); fig_uplift(); fig_cross(); fig_pareto()
    print("figs written to", FIG)


if __name__ == "__main__":
    main()
