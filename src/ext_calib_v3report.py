"""ext_calib round 2, task D: mechanism evidence table and figures (reads only CSVs written by the other v3 scripts).

Writes results/ext_calib/v3/param_evidence.csv and figs/ext_calib/v3/fig1..fig5.
"""
import sys, pathlib
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import ext_calib_v3data as D
from model import Params

OUT, FIG = D.OUT, D.FIG
BLUE, ORANGE, AQUA, GRAY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#9c9c9c", "#191919", "#666666"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True})


def verdict(lo, hi, sign):
    """sign = +1 if the report's mechanism predicts a positive coefficient."""
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return "inconclusive"
    if lo > 0 or hi < 0:
        return "supported" if (lo > 0) == (sign > 0) else "contradicted"
    return "inconclusive"


def combine(vs):
    vs = set(vs)
    if len(vs) == 1:
        return vs.pop()
    return "inconclusive (constructions disagree)"


def evidence():
    cf = pd.read_csv(OUT / "choice_fits.csv")
    af = pd.read_csv(OUT / "avoidance_fits.csv")
    P = Params()
    base = (cf.quad_nodes == 9) & (cf.early_drop == 0.16) & (cf.steady == 0.9)

    def ch(sample, cons, chap, model, param):
        r = cf[base & (cf["sample"] == sample) & (cf.construction == cons) & (cf.chapters == chap) &
               (cf.model == model) & (cf.param == param)]
        return r.iloc[0] if len(r) else None

    def av(spec, outcome, term):
        r = af[(af.spec == spec) & (af.outcome == outcome) & (af.term == term)]
        return r.iloc[0] if len(r) else None
    ST = "real + within-video placebos; video FE; real x covariate"
    rows = []

    def ci(r):
        lo, hi = r.get("boot_lo", np.nan), r.get("boot_hi", np.nan)
        if not np.isfinite(lo):
            lo, hi = r.wald_lo, r.wald_hi
        return lo, hi

    # ---- alpha
    vs, notes = [], []
    for cons in ("sym", "mask", "nomask"):
        r = ch("real", cons, "all", "struct_re", "alpha"); lo, hi = ci(r)
        vs.append(verdict(lo, hi, +1)); notes.append(f"struct_re {cons}: {r.estimate:.3f} [{lo:.3f}, {hi:.3f}] (bootstrap B={int(r.n_boot) if np.isfinite(r.get('n_boot', np.nan)) else 0})")
    for cons in ("sym", "mask", "nomask"):
        r = ch("real", cons, "all", "reduced", "ahead_interest"); lo, hi = ci(r)
        notes.append(f"reduced ahead {cons}: {r.estimate:.3f} [{lo:.3f}, {hi:.3f}]")
        vs.append(verdict(lo, hi, +1))
    for cons in ("sym", "mask", "nomask"):
        r = ch("neg", cons, "all", "struct_re", "alpha")
        notes.append(f"negative control struct_re {cons}: {r.estimate:.3f} [{r.wald_lo:.3f}, {r.wald_hi:.3f}] (cluster Wald)")
        r = ch("neg", cons, "all", "reduced", "ahead_interest")
        notes.append(f"negative control reduced ahead {cons}: {r.estimate:.3f} [{r.wald_lo:.3f}, {r.wald_hi:.3f}] (cluster Wald)")
    p = ch("real", "sym", "all", "struct_re", "alpha"); lo, hi = ci(p)
    va = av("real reads; channel FE; separate pre/post levels", "log core level inside read", "log_post")
    vap = av("within-video placebos of (4); channel FE; separate pre/post levels", "log core level inside read", "log_post")
    vax = av("real + within-video placebos; video FE; real x covariate; separate pre/post levels",
             "log core level inside read", "real_x_log_post")
    va_detail = ("dip-based coefficients on post_level are mechanical (post level is in the baseline) and not used. "
                 "The real-read elasticity is NOT placebo-controlled: the same regression on within-video placebo windows "
                 f"gives {vap.coef:.3f} [{vap.ci_lo:.3f}, {vap.ci_hi:.3f}]; stacked with video FE, real x log post = "
                 f"{vax.coef:.3f} [{vax.ci_lo:.3f}, {vax.ci_hi:.3f}] (real reads co-move LESS with the following content than "
                 "placebo windows do; expected mechanically if skipping decouples the inside level from content, so it "
                 "cannot separate a cliffhanger effect from that; verdict stays inconclusive)") if (vap is not None and vax is not None) else \
        "dip-based coefficients on post_level are mechanical (post level is in the baseline) and not used"
    rows.append(dict(mechanism="alpha (cliffhanger: interest of the next minute lowers ad abandonment)", assumed=P.alpha,
                     creator_estimate=p.estimate, creator_lo=lo, creator_hi=hi,
                     creator_source="choice_fits.csv: stage-2 structural with channel random effect on log lam (struct_re), sym feature, all chapters, channel-cluster bootstrap B=500",
                     creator_verdict=combine(vs), creator_detail="; ".join(notes),
                     viewer_estimate=va.coef, viewer_lo=va.ci_lo, viewer_hi=va.ci_hi,
                     viewer_source="avoidance_fits.csv: log core replay level inside the read on log post-read level (45-165 s after), channel FE, cluster SE",
                     viewer_verdict=verdict(va.ci_lo, va.ci_hi, +1),
                     viewer_detail=va_detail))
    # ---- eta
    vs, notes = [], []
    for sample, chap, lab in (("real", "all", "all chapters"), ("real", "excl5", "chapters >5 s from any segment edge"),
                              ("real_nospchap", "all", "videos without a sponsor-titled chapter")):
        r = ch(sample, "sym", chap, "reduced", "chapter"); lo, hi = ci(r)
        vs.append(verdict(lo, hi, +1)); notes.append(f"reduced chapter coef, {lab}: {r.estimate:.3f} [{lo:.3f}, {hi:.3f}]")
        s = ch(sample, "sym", chap, "struct_re", "eta"); slo, shi = ci(s)
        notes.append(f"struct_re eta, {lab}: {s.estimate:.3f} [{slo:.3f}, {shi:.3f}]{' AT BOUND' if s.at_bound else ''}")
    r = ch("neg", "sym", "all", "reduced", "chapter")
    notes.append(f"negative control reduced chapter: {r.estimate:.3f} [{r.wald_lo:.3f}, {r.wald_hi:.3f}] (Wald)")
    p = ch("real", "sym", "excl5", "reduced", "chapter"); lo, hi = ci(p)
    ve = av(ST, "dip", "real_x_chap5")
    rows.append(dict(mechanism="eta (lower abandonment at a chapter boundary)", assumed=P.eta,
                     creator_estimate=p.estimate, creator_lo=lo, creator_hi=hi,
                     creator_source="choice_fits.csv: stage-2 reduced form chapter coefficient (log-odds), chapters >5 s from segment edges, sym, bootstrap B=500",
                     creator_verdict=combine(vs) + " [creator belief / editing habit; chapters are endogenous, no causal claim]",
                     creator_detail="; ".join(notes), viewer_estimate=ve.coef, viewer_lo=ve.ci_lo, viewer_hi=ve.ci_hi,
                     viewer_source="avoidance_fits.csv: dip, real x chapter-within-5-s, video FE vs within-video placebos",
                     viewer_verdict=verdict(ve.ci_lo, ve.ci_hi, +1), viewer_detail=""))
    # ---- rho
    p = ch("real", "sym", "all", "struct_re", "rho"); lo, hi = ci(p)
    notes, vs = [], [verdict(lo, hi, +1)]
    for cons in ("mask", "nomask"):
        r = ch("real", cons, "all", "struct_re", "rho"); l2, h2 = ci(r)
        vs.append(verdict(l2, h2, +1))
        notes.append(f"struct_re {cons}: {r.estimate:.3f} [{l2:.3f}, {h2:.3f}]")
    r = ch("real", "sym", "all", "struct", "rho"); l2, h2 = ci(r)
    notes.append(f"pooled struct (no channel effect; eta at bound 0.99): {r.estimate:.3f} [{l2:.3f}, {h2:.3f}] (cluster Wald)")
    r = ch("neg", "sym", "all", "struct_re", "rho")
    notes.append(f"negative control struct_re sym: {r.estimate:.3f}{' AT BOUND' if r.at_bound else ''} (pseudo-read positions are drawn from the real position distribution, so position terms are not expected to be zero there)")
    vr = av(ST, "dip", "real_x_pos_frac"); vs2 = av(ST, "spike", "real_x_pos_frac")
    rows.append(dict(mechanism="rho (abandonment falls with position in the video)", assumed=P.rho,
                     creator_estimate=p.estimate, creator_lo=lo, creator_hi=hi,
                     creator_source="choice_fits.csv: stage-2 struct_re, sym, channel-cluster bootstrap B=500",
                     creator_verdict=combine(vs) + (" (at bound)" if p.at_bound else ""), creator_detail="; ".join(notes),
                     viewer_estimate=vr.coef, viewer_lo=vr.ci_lo, viewer_hi=vr.ci_hi,
                     viewer_source="avoidance_fits.csv: dip, real x position fraction, video FE vs within-video placebos",
                     viewer_verdict=verdict(vr.ci_lo, vr.ci_hi, +1),
                     viewer_detail=f"landing spike, real x position: {vs2.coef:.3f} [{vs2.ci_lo:.3f}, {vs2.ci_hi:.3f}] "
                                   f"(negative = smaller skip spike later = {verdict(-vs2.ci_hi, -vs2.ci_lo, +1)} on this secondary outcome)"))
    # ---- phi
    pc = pd.read_csv(OUT / "placements_summary.csv")
    g = pc[(pc.group == "consecutive sponsor reads") & (pc.level == "gap<4min")].iloc[0]
    vf = av(ST, "dip", "real_x_recent"); vfs = av(ST, "spike", "real_x_recent")
    rows.append(dict(mechanism="phi (extra abandonment if the previous ad was recent)", assumed=P.phi,
                     creator_estimate=g.share, creator_lo=g.share_lo, creator_hi=g.share_hi,
                     creator_source="placements_summary.csv: share of consecutive sponsor reads < 4 min apart (descriptive; phi is not identified from first-read choices)",
                     creator_verdict="not identified",
                     creator_detail=f"median gap between consecutive reads {g.median_gap_s:.0f} s over {int(g.n_gaps)} gaps",
                     viewer_estimate=vf.coef, viewer_lo=vf.ci_lo, viewer_hi=vf.ci_hi,
                     viewer_source="avoidance_fits.csv: dip, real x (previous segment ended < 4 min before), video FE vs within-video placebos",
                     viewer_verdict=verdict(vf.ci_lo, vf.ci_hi, -1),
                     viewer_detail=f"landing spike, real x recent: {vfs.coef:.3f} [{vfs.ci_lo:.3f}, {vfs.ci_hi:.3f}]"))
    ev = pd.DataFrame(rows)
    ev["units"] = ["alpha: model units (creator), log replay elasticity (viewer)", "creator: log-odds; viewer: log-ratio dip",
                   "rho: model units (creator); viewer: log-ratio dip per unit position", "creator: share; viewer: log-ratio dip"]
    ev.to_csv(OUT / "param_evidence.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 400)
    print(ev.T.to_string())
    return ev


# ---------------------------------------------------------------- figures
def fig1():
    pl = pd.read_csv(OUT / "placements_v3.csv"); reg = pd.read_csv(OUT / "regimes.csv")
    ca = pd.read_csv(OUT / "chapter_alignment.csv")
    first = pl[pl.ordinal == 1]
    fig, ax = plt.subplots(1, 3, figsize=(12.5, 4.2), gridspec_kw=dict(width_ratios=[1.1, 1.3, 0.9]))
    bins = np.linspace(0, 1, 41)
    for r, col, lab in (("pre", ORANGE, "pre-roll (<60 s content before)"), ("mid", BLUE, "mid-video"),
                        ("end", AQUA, "end-roll (<60 s content after)")):
        ax[0].hist(first.frac_content[first.regime == r], bins=bins, color=col, label=lab, edgecolor="white", linewidth=0.5)
    ax[0].set_xlabel("start of first sponsor read (fraction of content time)"); ax[0].set_ylabel("videos")
    ax[0].legend(frameon=False, fontsize=8)
    ax[0].set_title(f"(a) Where the first read starts\nN = {len(first)} videos, {first.channel.nunique()} channels", loc="left")
    g = reg[(reg.group == "genre")].sort_values("share_mid")
    y = np.arange(len(g))
    left = np.zeros(len(g))
    for r, col in (("pre", ORANGE), ("mid", BLUE), ("end", AQUA)):
        ax[1].barh(y, g[f"share_{r}"], left=left, color=col, edgecolor="white", linewidth=1, height=0.8)
        left += g[f"share_{r}"].to_numpy()
    ax[1].set_yticks(y, [f"{a} ({n})" for a, n in zip(g.level, g.n_videos)], fontsize=7)
    ax[1].set_xlim(0, 1); ax[1].set_xlabel("share of first reads (pre / mid / end)"); ax[1].grid(axis="y", visible=False)
    ax[1].set_title("(b) Regime shares by genre (videos)", loc="left")
    c = ca[ca["sample"] == "all reads in videos with chapters"]
    x = np.arange(len(c))
    ax[2].bar(x - 0.18, c.observed, 0.34, color=BLUE, label="observed")
    ax[2].errorbar(x - 0.18, c.observed, yerr=[c.observed - c.obs_lo, c.obs_hi - c.observed], fmt="none", ecolor=INK, lw=1)
    ax[2].bar(x + 0.18, c.chance, 0.34, color=GRAY, label="permutation chance")
    ax[2].set_xticks(x, ["start", "end", "either"]); ax[2].set_ylabel("share of reads with a chapter within 5 s")
    ax[2].legend(frameon=False, fontsize=8)
    ax[2].set_title(f"(c) Chapter alignment\nN = {int(c.n_reads.iloc[0])} reads, {int(c.n_channels.iloc[0])} channels", loc="left")
    fig.tight_layout(); fig.savefig(FIG / "fig1_placements.png", dpi=170); plt.close(fig)


def fig2():
    pr = pd.read_csv(OUT / "avoidance_profile.csv"); ps = pd.read_csv(OUT / "placebo.csv")
    fig, ax = plt.subplots(figsize=(8.5, 4))
    def xpos(d):
        return np.where(d.x_part == "before", d.x / 120, np.where(d.x_part == "inside", d.x, 1 + (d.x - 1) * 165 / 120))
    for k, col, lab in (("real", BLUE, "real sponsor reads"), ("placebo_within", GRAY, "placebo, same video"),
                        ("placebo_noseg", ORANGE, "placebo, matched video without segments")):
        d = pr[pr.kind == k]
        ax.plot(xpos(d), d["mean"], color=col, lw=2, label=f"{lab} (n={int(d.n.iloc[0])})")
    ax.axvspan(0, 1, color="#f2f2f2", zorder=0)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks([-1, -0.5, 0, 1, 1 + 45 / 120, 1 + 165 / 120], ["-120 s", "-60 s", "read start", "read end", "+45 s", "+165 s"])
    ax.set_ylabel("log((replay + 0.05) / (baseline + 0.05))")
    r = ps[(ps.outcome == "dip") & ps.reference.str.startswith("within") & ps["sample"].str.startswith("primary")].iloc[0]
    ax.set_title(f"Replay level around sponsor reads vs placebo windows. Dip, real minus placebo: {r.diff_mean:.3f} "
                 f"[{r.diff_lo:.3f}, {r.diff_hi:.3f}]\nN = {int(r.n_reads)} reads, {int(r.n_videos)} videos, "
                 f"{int(r.n_channels)} channels (channel-cluster bootstrap 95% CI)", loc="left", fontsize=9)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout(); fig.savefig(FIG / "fig2_avoidance_profile.png", dpi=170); plt.close(fig)


def fig3():
    af = pd.read_csv(OUT / "avoidance_fits.csv")
    ST = "real + within-video placebos; video FE; real x covariate"
    items = [(ST, "dip", "real_x_pos_frac", "rho: position (0-1)\n(+ = less skipping later)"),
             (ST, "dip", "real_x_chap5", "eta: chapter within 5 s\n(+ = less skipping)"),
             (ST, "dip", "real_x_recent", "phi: previous read < 4 min\n(- = more skipping)"),
             ("real reads; channel FE; separate pre/post levels", "log core level inside read", "log_post",
              "alpha: log post-read level, real only\n(NOT placebo-controlled)"),
             ("real + within-video placebos; video FE; real x covariate; separate pre/post levels",
              "log core level inside read", "real_x_log_post", "alpha: real x log post-read level\n(vs placebos; see notes)")]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for i, (sp, oc, tm, lab) in enumerate(items):
        r = af[(af.spec == sp) & (af.outcome == oc) & (af.term == tm)].iloc[0]
        ax.errorbar(r.coef, i, xerr=[[r.coef - r.ci_lo], [r.ci_hi - r.coef]], fmt="o", color=BLUE, ms=7, lw=2, capsize=0)
        ax.text(r.ci_hi + 0.02, i, f"{r.coef:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}]", va="center", fontsize=8, color=INK)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(range(len(items)), [x[3] for x in items], fontsize=8); ax.invert_yaxis()
    n = af[(af.spec == ST) & (af.outcome == "dip")].iloc[0]
    ax.set_xlabel("coefficient (channel-clustered 95% CI)")
    ax.set_title(f"Viewer avoidance: mechanism coefficients (all but row 4 are relative to placebo windows)\n{int(n.n_videos)} videos, {int(n.n_clusters)} channels",
                 loc="left", fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / "fig3_avoidance_mechanisms.png", dpi=170); plt.close(fig)


def fig4():
    cf = pd.read_csv(OUT / "choice_fits.csv")
    base = (cf.quad_nodes == 9) & (cf.early_drop == 0.16) & (cf.steady == 0.9)

    def get(sample, cons, chap, model, param):
        r = cf[base & (cf["sample"] == sample) & (cf.construction == cons) & (cf.chapters == chap) & (cf.model == model) & (cf.param == param)].iloc[0]
        lo, hi = (r.boot_lo, r.boot_hi) if np.isfinite(r.get("boot_lo", np.nan)) else (r.wald_lo, r.wald_hi)
        return r.estimate, lo, hi, int(r.n_videos), int(r.n_channels), bool(r.at_bound)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
    rows = []
    for cons in ("mask", "nomask", "sym"):
        rows.append((f"real, {cons}", get("real", cons, "all", "reduced", "ahead_interest"), BLUE))
        rows.append((f"negative control, {cons}", get("neg", cons, "all", "reduced", "ahead_interest"), GRAY))
    for i, (lab, (e, lo, hi, n, nc, ab), col) in enumerate(rows):
        ax[0].errorbar(e, i, xerr=[[e - lo], [hi - e]], fmt="o", color=col, ms=7, lw=2)
        ax[0].text(1.02, i, f"n={n}", transform=ax[0].get_yaxis_transform(), fontsize=7, va="center", color=INK2)
    ax[0].axvline(0, color=INK2, lw=0.8); ax[0].set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=8)
    ax[0].invert_yaxis(); ax[0].set_xlabel("look-ahead interest coefficient (log-odds per unit)")
    ax[0].set_title("(a) Look-ahead interest in creator choices\nreduced form; real: bootstrap 95% CI; control: Wald", loc="left", fontsize=9)
    rows = [("all chapters", get("real", "sym", "all", "reduced", "chapter"), BLUE),
            ("excluding chapters within 5 s of a segment edge", get("real", "sym", "excl5", "reduced", "chapter"), BLUE),
            ("videos without a sponsor-titled chapter", get("real_nospchap", "sym", "all", "reduced", "chapter"), BLUE),
            ("negative control (pseudo-reads)", get("neg", "sym", "all", "reduced", "chapter"), GRAY)]
    for i, (lab, (e, lo, hi, n, nc, ab), col) in enumerate(rows):
        ax[1].errorbar(e, i, xerr=[[e - lo], [hi - e]], fmt="o", color=col, ms=7, lw=2)
        ax[1].text(1.02, i, f"n={n}", transform=ax[1].get_yaxis_transform(), fontsize=7, va="center", color=INK2)
    ax[1].axvline(0, color=INK2, lw=0.8); ax[1].set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=8)
    ax[1].invert_yaxis(); ax[1].set_xlabel("chapter-boundary coefficient (log-odds)")
    ax[1].set_title("(b) Chapter boundary at the slot (sym features)", loc="left", fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / "fig4_choice_mechanisms.png", dpi=170); plt.close(fig)


def fig5():
    cf = pd.read_csv(OUT / "choice_fits.csv")
    s = cf[(cf["sample"] == "real") & (cf.construction == "sym") & (cf.chapters == "all") & (cf.model == "struct_re") &
           (cf.param == "lam*q0") & (cf.quad_nodes == 9)]
    eds, sts = [0.08, 0.16, 0.3], [0.5, 0.9, 1.5]
    Z = np.array([[s[(np.isclose(s.early_drop, e)) & (np.isclose(s.steady, t))].estimate.iloc[0] for t in sts] for e in eds])
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    im = ax.imshow(np.log10(Z), cmap="Blues", aspect="auto")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{Z[i, j]:.2f}", ha="center", va="center", fontsize=9,
                    color="white" if np.log10(Z[i, j]) > np.log10(Z).mean() else INK)
    ax.set_xticks(range(3), [str(x) for x in sts]); ax.set_yticks(range(3), [str(x) for x in eds])
    ax.set_xlabel("steady hazard (guessed; report 0.9)"); ax.set_ylabel("early_drop (guessed; report 0.16)")
    ax.grid(False)
    p = s[np.isclose(s.early_drop, 0.16) & np.isclose(s.steady, 0.9)].iloc[0]
    ax.set_title(f"lam*q0 (channel median, struct_re) vs retention guesses\nprimary {p.estimate:.2f} [{p.boot_lo:.2f}, {p.boot_hi:.2f}]; "
                 f"N = {int(p.n_videos)} videos, {int(p.n_channels)} channels", loc="left", fontsize=9)
    fig.colorbar(im, ax=ax, label="log10(lam*q0)")
    fig.tight_layout(); fig.savefig(FIG / "fig5_lamq0_sensitivity.png", dpi=170); plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    evidence()
    for f in (fig1, fig2, fig3, fig4, fig5):
        f()
    print("figures in", FIG)
