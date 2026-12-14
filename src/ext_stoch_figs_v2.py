"""Round-2 figures for ext_stoch (reads results/ext_stoch/v2/*.csv, writes figs/ext_stoch/v2/*.png)."""
import pathlib
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "ext_stoch" / "v2"
FIG = ROOT / "figs" / "ext_stoch" / "v2"; FIG.mkdir(parents=True, exist_ok=True)
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#999999",
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "text.color": "#191919", "axes.labelcolor": "#191919", "xtick.color": "#444444", "ytick.color": "#444444"})
SETLAB = {"U1": "U1\nround-1 box", "U2": "U2\n+ eta, retention", "U3": "U3\n+ heatmap noise", "U4": "U4\ncreator-revealed"}


def load(tag=""):
    s = pd.read_csv(RES / f"uncertainty_summary{tag}.csv")
    u = pd.read_csv(RES / f"uncertainty_sets{tag}.csv")
    return s, u


def get(s, metric, unit=None):
    h = s[s.metric == metric]
    if unit:
        h = h[h.unit == unit]
    return h.set_index("set")


def fig_vss_evpi():
    s, u = load()
    nv, nc = u.video.nunique(), u.channel.nunique()
    sets = sorted(s.set.unique())
    mets = [("VSS (SAA - mean-param DP)", "VSS: SAA minus DP at mean parameters"), ("SAA - nominal DP", "SAA minus nominal DP"),
            ("EVPI (oracle - SAA)", "EVPI: oracle minus SAA"), ("PoR (SAA - min-max regret)", "Price of robustness (SAA minus min-max regret)")]
    fig, ax = plt.subplots(figsize=(7.6, 4.9))
    x = np.arange(len(sets)); w = 0.19
    for i, (m, lab) in enumerate(mets):
        h = get(s, m, "gain share, pct points").reindex(sets)
        off = (i - 1.5) * w
        ax.bar(x + off, h["mean"], w - 0.03, color=C[i], label=lab, edgecolor="white", lw=1)
        ax.errorbar(x + off, h["mean"], yerr=[h["mean"] - h.ci_lo, h.ci_hi - h["mean"]], fmt="none", ecolor="#191919", lw=1, capsize=2)
        for xi, (mv, hi) in enumerate(zip(h["mean"], h.ci_hi)):
            ax.text(x[xi] + off, max(hi, 0) + 0.25, f"{mv:.2f}", ha="center", fontsize=7, color="#191919")
    ax.axhline(0, color="#999999", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels([SETLAB.get(t, t) for t in sets], fontsize=9)
    ax.set_ylabel("percentage points of the achievable gain\n(oracle minus no-ads plan)")
    ax.set_title(f"Value of stochastic solution vs perfect information, by uncertainty set\n"
                 f"{nv} v3 videos, {nc} channels, 200 held-out draws each\nbars = mean over videos, whiskers = 95% channel-cluster bootstrap CI",
                 fontsize=9, loc="left")
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.17))
    fig.tight_layout(); fig.savefig(FIG / "vss_evpi_by_set.png", dpi=160); plt.close(fig)


def fig_chapter():
    s, u = load()
    nv = u[u.has_chapters].video.nunique(); nc = u[u.has_chapters].channel.nunique()
    sets = sorted(s.set.unique())
    plans = ["Nominal DP", "Mean-parameter DP", "SAA S=50", "Min-max regret S=50", "Even spacing"]
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    x = np.arange(len(sets)); w = 0.16
    for i, p in enumerate(plans):
        h = get(s, f"chapter share: {p}").reindex(sets)
        off = (i - 2) * w
        ax.bar(x + off, h["mean"], w - 0.03, color=C[i], label=p, edgecolor="white", lw=1)
        ax.errorbar(x + off, h["mean"], yerr=[h["mean"] - h.ci_lo, h.ci_hi - h["mean"]], fmt="none", ecolor="#191919", lw=1, capsize=2)
    ax.set_xticks(x); ax.set_xticklabels([SETLAB.get(t, t) for t in sets], fontsize=9)
    ax.set_ylabel("% of ads within 1 slot of a chapter start")
    ax.set_ylim(0, 100)
    ax.set_title(f"Chapter hedge by uncertainty set ({nv} v3 videos with chapters, {nc} channels; 95% cluster CIs)", fontsize=9, loc="left")
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.17))
    fig.tight_layout(); fig.savefig(FIG / "chapter_share_by_set.png", dpi=160); plt.close(fig)


def fig_nodes():
    st = pd.read_csv(RES / "solver_stats_v2.csv")
    if (RES / "solver_stats_v2_U4.csv").exists():
        st = pd.concat([st, pd.read_csv(RES / "solver_stats_v2_U4.csv")])
    sets = sorted(st.set.unique())
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.9), sharey=True)
    for ax, kind, title in zip(axs, ("exp", "regret"), ("SAA (expected value), S=50", "Min-max relative regret, S=50")):
        data = [st[(st.set == t) & (st.kind == kind)].nodes.clip(lower=1).values for t in sets]
        bp = ax.boxplot(data, whis=(5, 95), showfliers=False, patch_artist=True, widths=0.5,
                        medianprops=dict(color="#191919", lw=1.5))
        for i, b in enumerate(bp["boxes"]):
            b.set_facecolor(C[i % len(C)]); b.set_alpha(0.55); b.set_edgecolor("#444444")
        for i, d in enumerate(data):
            ax.scatter([i + 1], [d.max()], marker="^", s=30, color="#191919", zorder=3)
            ax.text(i + 1.12, d.max(), f"max {d.max():,}", fontsize=7, va="center")
            ax.text(i + 1.3, np.median(d), f"med {np.median(d):.0f}", fontsize=7, va="center")
        lim = st[(st.kind == kind)]
        ax.set_xticks(range(1, len(sets) + 1)); ax.set_xticklabels([SETLAB.get(t, t) for t in sets], fontsize=8)
        ax.set_yscale("log"); ax.set_title(title + f"\nlimit hit: {int((~lim.optimal).sum())} of {len(lim)} solves", fontsize=9, loc="left")
    axs[0].set_ylabel("B&B nodes (log scale)")
    fig.suptitle(f"B&B effort by uncertainty set ({st.video.nunique()} v3 videos, T=100); box 25-75%, whiskers 5-95%, triangle = max",
                 fontsize=10, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(FIG / "bnb_nodes_by_set.png", dpi=160); plt.close(fig)


if __name__ == "__main__":
    fig_vss_evpi(); fig_chapter(); fig_nodes()
    print("figures in", FIG)
