"""Figures 1 and 2 for report_final, redrawn from round-2 CSVs."""
import pathlib
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[3]  # repository root
OUT = ROOT / "report/final/figs"
BLUE, LBLUE, ORANGE, GRAY, INK, INK2 = "#257de0", "#9dc8f7", "#f47230", "#8a8a8a", "#191919", "#666666"
plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": 8.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2})


def fig_uplift():
    d = pd.read_csv(ROOT / "results/ext_scale/uplift_decomposition.csv")
    d = d[(d.subset_type == "all") & d.metric.str.startswith("impressions")]
    sets = [("alpha=1.5", "α = 1.5 (base)"), ("alpha=0", "α = 0"), ("alpha=-1.5", "α = −1.5"),
            ("mean-params", "mean parameters"), ("eta=0, alpha=0", "η = 0, α = 0")]
    g = lambda s, c: d[(d.setting == s) & d.component.str.startswith(c)].iloc[0]
    fig, ax = plt.subplots(figsize=(6.6, 2.6))
    y = np.arange(len(sets))[::-1]
    for yi, (s, lab) in zip(y, sets):
        cnt, pos, mat, tot = g(s, "ad-count"), g(s, "position"), g(s, "matched"), g(s, "total")
        ax.barh(yi + 0.17, cnt["mean"], height=0.3, color=LBLUE, edgecolor="white", linewidth=1)
        ax.barh(yi + 0.17, pos["mean"], left=cnt["mean"], height=0.3, color=BLUE, edgecolor="white", linewidth=1)
        ax.errorbar(tot["mean"], yi + 0.17, xerr=[[tot["mean"] - tot.ci_lo], [tot.ci_hi - tot["mean"]]], fmt="none",
                    ecolor=INK, elinewidth=0.9, capsize=2)
        ax.text(tot.ci_hi + 0.25, yi + 0.17, f"total {tot['mean']:.1f}", va="center", fontsize=7.5, color=INK2)
        ax.errorbar(mat["mean"], yi - 0.2, xerr=[[mat["mean"] - mat.ci_lo], [mat.ci_hi - mat["mean"]]], fmt="D",
                    color=ORANGE, ms=4.5, mec="white", mew=0.8, ecolor=ORANGE, elinewidth=1.2, capsize=2)
        ax.text(mat.ci_hi + 0.25, yi - 0.2, f"{mat['mean']:.1f} [{mat.ci_lo:.1f}, {mat.ci_hi:.1f}]", va="center",
                fontsize=7.5, color=INK)
    ax.set_yticks(y, [l for _, l in sets])
    ax.set_xlim(0, 20)
    ax.set_xlabel("impression uplift of the optimum over one ad every 4 minutes (% of every-4-min impressions)")
    ax.grid(axis="x", color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    ax.legend(handles=[Patch(color=LBLUE, label="from placing more ads"), Patch(color=BLUE, label="from ad position"),
                       Line2D([], [], marker="D", color=ORANGE, lw=0, label="matched ad count (95% CI)")],
              frameon=False, fontsize=7.3, loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=3)
    fig.tight_layout(); fig.savefig(OUT / "fig1_uplift.png", dpi=220); plt.close(fig)


def fig_profile():
    pr = pd.read_csv(ROOT / "results/ext_calib/v3/avoidance_profile.csv")
    W = 90.0  # drawn width of the read (it has varying length; inside is a fraction of the read)
    def xpos(d):
        return np.where(d.x_part == "before", d.x, np.where(d.x_part == "inside", d.x * W, W + (d.x - 1) * 165))
    fig, ax = plt.subplots(figsize=(6.6, 2.5))
    ax.axvspan(0, W, color="#f0f0f0", zorder=0)
    ax.axvspan(W, W + 30, color="#fde3d6", zorder=0)
    for k, col, ls, lab in (("placebo_noseg", GRAY, (0, (2, 1.5)), "placebo, matched video without segments"),
                            ("placebo_within", GRAY, "-", "placebo, same video"),
                            ("real", BLUE, "-", "real reads")):
        d = pr[pr.kind == k]
        ax.plot(xpos(d), d["mean"], color=col, lw=2 if k == "real" else 1.4, ls=ls, label=f"{lab} (n = {int(d.n.iloc[0]):,})")
    ax.axhline(0, color=INK2, lw=0.6)
    ax.text(W / 2, 0.95, "inside the read\n(share of its length)", ha="center", va="top", fontsize=7, color=INK2)
    ax.set_xticks([-120, -60, 0, W, W + 30, W + 90, W + 160],
                  ["−120 s", "−60 s", "read start", "read end", "+30 s", "+90 s", "+160 s"])
    ax.text(W + 50, 0.78, "landing window\n(first 30 s)", ha="center", va="top", fontsize=7, color=INK2)
    ax.set_ylabel("log replay level vs\nlocal baseline", fontsize=8)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=6.8)
    ax.set_xlim(-122, W + 162)
    fig.tight_layout(); fig.savefig(OUT / "fig2_avoidance.png", dpi=220); plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig_uplift(); fig_profile()
