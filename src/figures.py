"""Report figures (static PNG, light theme). Run after experiments.py."""
import sys, pathlib
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.ticker
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from model import *

RES, FIG = ROOT / "results", ROOT / "figs"; FIG.mkdir(exist_ok=True)
INK, MUT, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, BASE = "#257de0", "#f47230", "#00b894", "#9a9a9a"
LAM = 10.0
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": MUT, "axes.labelcolor": INK,
                     "xtick.color": MUT, "ytick.color": MUT, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": .8, "axes.axisbelow": True,
                     "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left", "figure.dpi": 200})


def save(fig, name):
    fig.savefig(FIG / name, bbox_inches="tight", facecolor="white"); plt.close(fig); print("wrote", name)


def fig_example():
    b = pd.read_csv(RES / "bench.csv")
    piv = b.pivot_table(index="video", columns="method", values="pct_opt")
    vids = {v["id"]: v for v in load_videos()}
    cand = piv.dropna(subset=["Chapter breaks"])
    vid = (100 - cand["Same number, evenly spaced"]).idxmax()
    v = vids[vid]; inst = build(v, Params()); K = int(b[b.video == vid].K.iloc[0])
    opt, _ = solve_dp(inst, K, LAM); even = even_spacing(inst, len(opt))
    m = (np.arange(inst.T) + .5) * inst.dt / 60
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.5, 5), sharex=True, gridspec_kw={"height_ratios": [1, 1.4]})
    a1.fill_between(m, inst.interest, color=BLUE, alpha=.18, lw=0); a1.plot(m, inst.interest, color=BLUE, lw=2)
    for c in inst.chapters:
        a1.axvline(c * inst.dt / 60, color=MUT, lw=.8, ls=":")
    a1.set_ylabel("Interest\n(most-replayed)"); a1.set_yticks([0, 1]); a1.set_ylim(0, 1.08)
    a1.set_title(f"{v['channel']}: “{v['title'][:60]}”", loc="left")
    for name, ads, col in [("No ads", [], BASE), ("Evenly spaced", even, ORANGE), ("Optimal (DP)", opt, BLUE)]:
        e = evaluate(inst, ads, LAM)
        a2.plot(m, 100 * e["curve"], color=col, lw=2, label=f"{name}: {len(ads)} ads, {e['impressions']:.2f} impressions/viewer, {100*e['watch']:.1f}% of video watched")
        for a in ads:
            a2.plot(a * inst.dt / 60, 100 * e["curve"][a], "o", ms=6, color=col, mec="white", mew=1.5)
            if col == BLUE:
                a1.axvline(a * inst.dt / 60, color=BLUE, lw=1.2, alpha=.6)
    a2.set_ylabel("Audience still watching (%)"); a2.set_xlabel("Minutes into the video")
    a2.set_ylim(0, 102); a2.set_xlim(0, m[-1])
    a2.legend(loc="lower left", frameon=False, fontsize=8.5)
    save(fig, "fig1_example.png")
    return vid


def fig_bench():
    b = pd.read_csv(RES / "bench.csv"); b = b[~b.method.isin(["Optimal (DP)", "Max ads, evenly spaced"])]
    g = b.groupby("method").pct_opt.agg(med="median", lo=lambda x: x.quantile(.1), hi=lambda x: x.quantile(.9), n="count").sort_values("med")
    fig, ax = plt.subplots(figsize=(7, 3.2))
    y = np.arange(len(g))
    ax.hlines(y, g.lo, g.hi, color=BASE, lw=2)
    ax.plot(g.med, y, "o", ms=8, color=BLUE, mec="white", mew=1.5)
    for i, (k, r) in enumerate(g.iterrows()):
        ax.text(100.4, i, f"{r.med:.1f}%", va="center", color=INK, fontsize=9)
    ax.set_yticks(y, [f"{k} (n={int(r.n)})" for k, r in g.iterrows()])
    ax.axvline(100, color=INK, lw=1); ax.set_xlim(None, 101.6)
    ax.set_xlabel("Objective as % of the DP optimum (dot: median video; line: 10th–90th percentile)")
    ax.set_title("Simple rules land 2–7% below the optimum; greedy is near-optimal")
    ax.grid(axis="y", visible=False)
    save(fig, "fig2_bench.png")


def fig_scaling():
    s = pd.read_csv(RES / "scaling.csv")
    d = s.groupby("T").dp_s.median(); mm = s.dropna(subset=["milp_s"]).groupby("T").milp_s.median()
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    ax.plot(d.index, d.values, "-o", color=BLUE, lw=2, ms=6, mec="white")
    ax.plot(mm.index, mm.values, "-o", color=ORANGE, lw=2, ms=6, mec="white")
    ax.set_yscale("log"); ax.set_xscale("log")
    ax.text(d.index[-1], d.values[-1] * 1.6, "Dynamic program", color=INK, ha="right")
    ax.text(mm.index[-2] * 1.08, mm.values[-2] * .55, "MILP (HiGHS, McCormick)", color=INK, ha="left")
    ax.axhline(60, color=MUT, lw=1, ls="--"); ax.text(800, 75, "60 s time limit", color=MUT, fontsize=9, ha="right")
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax.set_ylim(None, 300)
    ax.set_xticks([25, 50, 100, 200, 400, 800], ["25", "50", "100", "200", "400", "800"])
    ax.set_xlabel("Time slots per video (T)"); ax.set_ylabel("Median solve time (s)")
    ax.set_title("Same optimum, very different speed")
    save(fig, "fig3_scaling.png")


def fig_pareto():
    p = pd.read_csv(RES / "pareto.csv").groupby("lam")[["impressions", "watch_loss_pct", "ads_per_10min"]].mean()
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.plot(p.watch_loss_pct, p.impressions, "-o", color=BLUE, lw=2, ms=7, mec="white")
    for lam, r in p.iterrows():
        off = {0.5: (-10, 10), 10: (-14, 6), 20: (10, -12), 50: (10, -12), 100: (10, -10), 200: (10, -4)}
        if lam in off:
            ax.annotate(f"λ={lam:g}: {r.ads_per_10min:.1f} ads/10 min", (r.watch_loss_pct, r.impressions), xytext=off[lam],
                        textcoords="offset points", fontsize=8.5, color=INK, ha="right" if off[lam][0] < 0 else "left")
    ax.set_ylim(0.5, 4.3); ax.set_xlabel("Watch time lost vs. no ads (%)"); ax.set_ylabel("Ad impressions per viewer")
    ax.set_title("The revenue / watch-time frontier (average of 168 videos)")
    save(fig, "fig4_pareto.png")


def fig_inverse():
    s = pd.read_csv(RES / "sponsor.csv")
    s["lam"] = np.sqrt(s.implied_lam_lo * s.implied_lam_hi)
    order = s.groupby("channel").lam.median().sort_values()
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    rng = np.random.default_rng(1)
    for i, ch in enumerate(order.index):
        x = s[s.channel == ch].lam
        ax.plot(x, i + rng.uniform(-.18, .18, len(x)), "o", ms=5, color=ORANGE, alpha=.55, mec="none")
        ax.plot(order[ch], i, "|", ms=16, mew=2.5, color=INK)
    ax.set_xscale("log"); ax.set_yticks(range(len(order)), order.index)
    ax.set_xlabel("Implied value of one full view, in ad impressions (λ, log scale)")
    ax.set_title("What creators' sponsor placements reveal about their priorities")
    ax.text(0, -.13, "← early sponsor: impressions first", transform=ax.transAxes, fontsize=8.5, color=MUT)
    ax.text(1, -.13, "sponsor at the end: watch time first →", transform=ax.transAxes, fontsize=8.5, color=MUT, ha="right")
    ax.xaxis.labelpad = 22
    ax.grid(axis="y", visible=False)
    save(fig, "fig5_inverse.png")


if __name__ == "__main__":
    print("example video:", fig_example())
    fig_bench(); fig_pareto(); fig_inverse()
    if (RES / "scaling.csv").exists():
        fig_scaling()
