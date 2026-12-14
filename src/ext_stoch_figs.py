"""Figures for track ext_stoch (reads results/ext_stoch/*.csv, writes figs/ext_stoch/*.png)."""
import sys, pathlib
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "ext_stoch"
FIG = ROOT / "figs" / "ext_stoch"; FIG.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = ("#257de0", "#f47230", "#00b894", "#f2a600",
                                                            "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "figure.dpi": 150})

METHODS = [("Even spacing (K ads)", "Even spacing"), ("Nominal DP", "Nominal DP"),
           ("Mean-parameter DP", "Mean-parameter DP"), ("Viewer-type SAA (3 types)", "Viewer-type SAA"),
           ("SAA S=50", "SAA (S=50)"), ("Max-min S=50", "Max-min (S=50)"),
           ("Min-max regret S=50", "Min-max regret (S=50)")]


def fig_regret():
    d = pd.read_csv(RES / "oos_draws.csv.gz")
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    data = [d.loc[d.method == m, "regret_pct"].values for m, _ in METHODS]
    pos = np.arange(len(METHODS))
    ax.boxplot(data, positions=pos, orientation="horizontal", widths=0.55, whis=(5, 95), showfliers=False,
               medianprops=dict(color=BLUE, linewidth=2), boxprops=dict(color=INK2), whiskerprops=dict(color=INK2),
               capprops=dict(color=INK2))
    for i, x in enumerate(data):
        ax.plot(x.mean(), i, "o", ms=6, color=ORANGE, mec="white", mew=1.5, zorder=3)
        ax.text(np.percentile(x, 95) + 0.25, i, f"mean {x.mean():.2f}%  p95 {np.percentile(x, 95):.1f}%", va="center",
                fontsize=8, color=INK)
    ax.set_yticks(pos, [l for _, l in METHODS])
    ax.set_xlabel("Regret vs. per-draw oracle (% of oracle objective), held-out draws")
    ax.set_title("Out-of-sample regret, 168 videos x 200 held-out draws\n(box 25-75%, whiskers 5-95%, orange dot = mean)",
                 fontsize=9, loc="left", color=INK)
    ax.set_xlim(0, max(np.percentile(x, 95) for x in data) + 3.2)
    ax.grid(axis="y", visible=False)
    fig.tight_layout(); fig.savefig(FIG / "regret_by_method.png"); plt.close(fig)


def fig_convergence():
    c = pd.read_csv(RES / "saa_convergence.csv")
    per = c.groupby(["S_train", "video"]).agg(ub=("insample_opt", "mean"), lb=("oos_mean", "mean"),
                                              orc=("oracle_mean", "first")).reset_index()
    per["ub_pct"] = 100 * per.ub / per.orc; per["lb_pct"] = 100 * per.lb / per.orc
    m = per.groupby("S_train")[["ub_pct", "lb_pct"]].mean()
    se = per.groupby("S_train")[["ub_pct", "lb_pct"]].sem()
    o = pd.read_csv(RES / "oos.csv")
    nom = o[o.method == "Nominal DP"].oos_pct_oracle.mean()
    mv = o[o.method == "Mean-parameter DP"].oos_pct_oracle.mean()
    fig, ax = plt.subplots(figsize=(6, 3.6))
    S = m.index.values
    ax.errorbar(S, m.ub_pct, yerr=1.96 * se.ub_pct, color=ORANGE, marker="o", ms=5, lw=2, capsize=2,
                label="SAA in-sample optimum (upper-bound estimate)")
    ax.errorbar(S, m.lb_pct, yerr=1.96 * se.lb_pct, color=BLUE, marker="o", ms=5, lw=2, capsize=2,
                label="SAA plan, held-out value (lower bound)")
    ax.axhline(nom, color=INK2, ls="--", lw=1); ax.text(S[-1] * 1.3, nom, "nominal DP\n(held-out)", va="center", fontsize=8, color=INK, backgroundcolor="white")
    ax.axhline(mv, color=INK2, ls=":", lw=1); ax.text(S[-1] * 1.3, mv - 0.12, "mean-param.\nDP (held-out)", va="top", fontsize=8, color=INK)
    ax.set_xscale("log"); ax.set_xticks(S, [str(s) for s in S])
    ax.set_xlabel("Training scenarios S"); ax.set_ylabel("% of E[per-draw oracle]")
    ax.set_title("SAA convergence (mean over 168 videos, 20 replications; bars = 95% CI)", fontsize=9, loc="left", color=INK)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.set_xlim(S[0] * 0.8, S[-1] * 3)
    fig.tight_layout(); fig.savefig(FIG / "saa_convergence.png"); plt.close(fig)


def fig_tradeoff():
    o = pd.read_csv(RES / "oos.csv")
    s = pd.read_csv(RES / "summary.csv").set_index("method")
    pts = [("Even spacing (K ads)", "Even spacing", INK2), ("Nominal DP", "Nominal DP", RED),
           ("Mean-parameter DP", "Mean-param DP", VIOLET), ("Viewer-type SAA (3 types)", "Viewer-type SAA", MAGENTA),
           ("Viewer-type min-max regret", "Viewer-type min-max regret", YELLOW),
           ("SAA S=50", "SAA S=50", BLUE), ("SAA S=5", "SAA S=5", BLUE),
           ("Max-min S=50", "Max-min S=50", GREEN), ("Min-max regret S=50", "Min-max regret S=50", ORANGE),
           ("Min-max regret S=10", "Min-max regret S=10", ORANGE)]
    OFF = {"Mean-param DP": (-7, 2), "Viewer-type SAA": (-7, -3), "SAA S=50": (-7, -9), "SAA S=5": (5, 5),
           "Max-min S=50": (-6, 6), "Nominal DP": (-6, -9)}
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.8))
    for ax, col, lab in [(axes[0], "regret_p95_mean", "Mean per-video 95th-pct regret (%)"),
                         (axes[1], "regret_max_mean", "Mean per-video max regret over 200 draws (%)")]:
        for m, l, c in pts:
            if m == "Even spacing (K ads)":
                continue
            x, y = s.loc[m, "regret_mean"], s.loc[m, col]
            ax.plot(x, y, "o", ms=8, color=c, mec="white", mew=2, zorder=3)
            dx, dy = OFF.get(l, (5, 3))
            ax.annotate(l, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=7, color=INK,
                        ha="right" if dx < 0 else "left")
        ax.set_xlabel("Expected regret (mean over draws and videos, %)"); ax.set_ylabel(lab)
        ax.set_xlim(0.85, 2.3)
    fig.suptitle("Price of robustness: expected vs. tail regret on held-out draws "
                 f"(even spacing off-scale: {s.loc['Even spacing (K ads)', 'regret_mean']:.1f}% / "
                 f"{s.loc['Even spacing (K ads)', 'regret_p95_mean']:.1f}% / {s.loc['Even spacing (K ads)', 'regret_max_mean']:.1f}%)",
                 fontsize=9, x=0.01, ha="left", color=INK)
    fig.tight_layout(); fig.savefig(FIG / "robustness_tradeoff.png"); plt.close(fig)


if __name__ == "__main__":
    fig_regret(); fig_convergence(); fig_tradeoff()
    print("figures written to", FIG)
