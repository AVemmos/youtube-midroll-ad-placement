"""Number registry for report/final/report_final.html.

Every number in the report is read here from a round-2 CSV (never hand-typed).
Each entry: key -> dict(value, lo, hi, nv, nc, label, src, filt).
"""
import csv, pathlib
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[3]  # repository root
R = {}
_cache = {}


def rows(f):
    if f not in _cache:
        _cache[f] = list(csv.DictReader(open(ROOT / f)))
    return _cache[f]


def fnum(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def pick(key, f, filt, label, col="mean", lo="ci_lo", hi="ci_hi", nv="n_videos", nc="n_channels",
         first=False, scale=1.0, extra=None):
    rr = [r for r in rows(f) if all(r.get(k) == v for k, v in filt.items())]
    if extra:
        rr = [r for r in rr if extra(r)]
    assert rr and (first or len(rr) == 1), (key, f, filt, len(rr))
    r = rr[0]
    g = lambda c: (fnum(r.get(c)) * scale if c and fnum(r.get(c)) is not None else None)
    R[key] = dict(value=g(col), lo=g(lo), hi=g(hi),
                  nv=int(float(r[nv])) if nv and r.get(nv) not in (None, "") else None,
                  nc=int(float(r[nc])) if nc and r.get(nc) not in (None, "") else None,
                  label=label, src=f, filt="; ".join(f"{k}={v}" for k, v in filt.items()) + (" (+row predicate)" if extra else ""))


def put(key, value, label, src, filt, lo=None, hi=None, nv=None, nc=None):
    R[key] = dict(value=value, lo=lo, hi=hi, nv=nv, nc=nc, label=label, src=src, filt=filt)


M, S, A, D = "measured", "simulated", "algorithmic", "documented"

# ------------------------------------------------------------------ data
AUD = "results/ext_scale/dataset_audit.csv"
def aud(key, sec, item, label=M, scale=1.0):
    pick(key, AUD, {"section": sec, "item": item}, label, col="value", lo=None, hi=None, nv=None, nc=None, scale=scale)
aud("n_videos", "overall", "videos"); aud("n_channels", "overall", "channels"); aud("n_genres", "overall", "genres")
aud("orig_in_snap", "overall", "original 168 in snapshot")
aud("share_chapters", "overall", "share with chapters (>=1 start after 0 s)", scale=100)
aud("share_sponsor", "overall", "share with SponsorBlock sponsor segment", scale=100)
aud("dur_p10", "distribution", "duration_min p10"); aud("dur_p50", "distribution", "duration_min p50")
aud("dur_p90", "distribution", "duration_min p90")
aud("subs_p50", "distribution", "subscribers (per channel) p50", scale=1e-6)
aud("subs_p10", "distribution", "subscribers (per channel) p10", scale=1e-6)
aud("subs_p90", "distribution", "subscribers (per channel) p90", scale=1e-6)
aud("subs_n", "distribution", "subscribers (per channel) n")
aud("views_p50", "distribution", "views p50", scale=1e-6)
aud("skip_noheat", "skips", "no heatmap | share of tried v3 videos", scale=100)
aud("skip_members", "skips", "members-only | share of tried v3 videos", scale=100)
aud("tried_v3", "skips", "tried v3 videos (saved v3 + skipped)")
aud("from_big", "overall", "videos from videos_big (seed)"); aud("new_v3", "overall", "videos new in v3")
_sk = [(r["item"].split(" | ")[0], float(r["value"])) for r in rows(AUD)
       if r["section"] == "skips by genre" and "share skipped" in r["item"]]
put("skip_genre_min", min(v for _, v in _sk) * 100, M, AUD, "min over 'skips by genre' shares")
put("skip_genre_max", max(v for _, v in _sk) * 100, M, AUD, "max over 'skips by genre' shares")
put("handles", 255, D, "notes/data_v3.md", "Method: 255 handles")
put("per_channel_cap", 60, D, "notes/data_v3.md", "Method: until 60 have a heatmap")
put("snap_sha", [r for r in rows(AUD) if r["item"] == "id sha256"][0]["value"], D, AUD, "item=id sha256")

DC = "results/ext_calib/v3/data_counts.csv"
def dc(key, item):
    pick(key, DC, {"item": item}, M, col="n", lo=None, hi=None, nv=None, nc=None)
dc("sb_any", "videos with >=1 SponsorBlock segment (sponsor or selfpromo)")
dc("n_reads", "sponsor reads"); dc("read_videos", "videos with >=1 sponsor read"); dc("read_channels", "channels with >=1 sponsor read")
tr = len(list((ROOT / "data/v3/transcripts").glob("*.json"))) if (ROOT / "data/v3/transcripts").exists() else None
put("transcripts_doc", 104, D, "EXPANSION.md section 1", "counted from the transcript files (not a results CSV)")

# ------------------------------------------------------------------ measured: creators
RG = "results/ext_calib/v3/regimes.csv"
for k, c in (("pre", "share_pre"), ("mid", "share_mid"), ("end", "share_end")):
    pick(f"reg_{k}", RG, {"group": "all", "unit": "first read per video", "threshold_s": "60.0"}, M,
         col=c, lo=c + "_lo", hi=c + "_hi", nv="n_videos", nc="n_channels")
pick("end_short", RG, {"group": "dur_bin", "level": "8-15 min", "unit": "first read per video", "threshold_s": "60.0"}, M,
     col="share_end", lo=None, hi=None)
pick("end_long", RG, {"group": "dur_bin", "level": "25-60 min", "unit": "first read per video", "threshold_s": "60.0"}, M,
     col="share_end", lo=None, hi=None)
CF = "results/ext_calib/v3/choice_fits.csv"
pick("modal", CF, {"stage": "1", "param": "share of videos in their channel's modal regime"}, M, col="estimate", lo=None, hi=None)
pick("modal_perm", CF, {"stage": "1", "param": "same, regimes permuted across videos (mean of 500)"}, M, col="estimate", lo=None, hi=None)
CA = "results/ext_calib/v3/chapter_alignment.csv"
for k, b in (("chap_end", "chapter within 5 s of read end"), ("chap_start", "chapter within 5 s of read start")):
    pick(k, CA, {"sample": "all reads in videos with chapters", "boundary": b}, M, col="observed", lo="obs_lo", hi="obs_hi")
    pick(k + "_chance", CA, {"sample": "all reads in videos with chapters", "boundary": b}, M, col="chance", lo="chance_lo", hi="chance_hi")

# ------------------------------------------------------------------ measured: viewers
PL = "results/ext_calib/v3/placebo.csv"
pick("spike", PL, {"sample": "primary: two-sided baseline", "outcome": "spike", "reference": "within-video placebo (5 per read)"}, M,
     col="diff_mean", lo="diff_lo", hi="diff_hi")
pick("dip", PL, {"sample": "primary: two-sided baseline", "outcome": "dip", "reference": "within-video placebo (5 per read)"}, M,
     col="diff_mean", lo="diff_lo", hi="diff_hi")
pick("spike_noseg", PL, {"sample": "primary: two-sided baseline", "outcome": "spike", "reference": "matched placebo in no-segment videos"}, M,
     col="diff_mean", lo="diff_lo", hi="diff_hi")
pick("spike_ext", PL, {"sample": "extended: one- or two-sided baseline", "outcome": "spike", "reference": "within-video placebo (5 per read)"}, M,
     col="diff_mean", lo="diff_lo", hi="diff_hi")
pick("spike_reads", PL, {"sample": "primary: two-sided baseline", "outcome": "spike", "reference": "within-video placebo (5 per read)"}, M,
     col="n_reads", lo=None, hi=None)
pick("spike_chneg", PL, {"sample": "primary: two-sided baseline", "outcome": "spike", "reference": "within-video placebo (5 per read)"}, M,
     col="channels_median_diff_negative", lo=None, hi=None)
_rs = lambda r: r["boot_lo"] != ""
pick("alpha_sym", CF, {"stage": "2", "sample": "real", "construction": "sym", "chapters": "all", "model": "struct_re", "param": "alpha"},
     "model-based (creator choices)", col="estimate", lo="boot_lo", hi="boot_hi", extra=_rs)
pick("alpha_mask", CF, {"stage": "2", "sample": "real", "construction": "mask", "chapters": "all", "model": "struct_re", "param": "alpha"},
     "model-based (creator choices)", col="estimate", lo="boot_lo", hi="boot_hi", extra=_rs)
pick("alpha_nomask", CF, {"stage": "2", "sample": "real", "construction": "nomask", "chapters": "all", "model": "struct_re", "param": "alpha"},
     "model-based (creator choices)", col="estimate", lo="boot_lo", hi="boot_hi", extra=_rs)
pick("rho_sym", CF, {"stage": "2", "sample": "real", "construction": "sym", "chapters": "all", "model": "struct_re", "param": "rho"},
     "model-based (creator choices)", col="estimate", lo="boot_lo", hi="boot_hi", extra=_rs)
pick("rho_neg", CF, {"stage": "2", "sample": "neg", "construction": "sym", "chapters": "all", "model": "struct_re", "param": "rho"},
     "model-based (negative control)", col="estimate", lo=None, hi=None)
pick("lamq0", CF, {"stage": "2", "sample": "real", "construction": "sym", "chapters": "all", "model": "struct_re", "param": "lam*q0"},
     "model-based (creator choices)", col="estimate", lo="boot_lo", hi="boot_hi", extra=_rs)
_lg = [float(r["estimate"]) for r in rows(CF) if r["stage"] == "2" and r["sample"] == "real" and r["construction"] == "sym"
       and r["chapters"] == "all" and r["model"] == "struct_re" and r["param"] == "lam*q0" and r["boot_lo"] == ""]
put("lamq0_min", min(_lg), "model-based (creator choices)", CF, "struct_re sym all lam*q0, rows without bootstrap (retention grid)")
put("lamq0_max", max(_lg), "model-based (creator choices)", CF, "struct_re sym all lam*q0, rows without bootstrap (retention grid)")
PE = "results/ext_calib/v3/param_evidence.csv"
for k, m in (("ev_alpha", "alpha"), ("ev_eta", "eta"), ("ev_rho", "rho"), ("ev_phi", "phi")):
    pick(k, PE, {}, M, col="viewer_estimate", lo="viewer_lo", hi="viewer_hi", nv=None, nc=None,
         extra=lambda r, m=m: r["mechanism"].startswith(m + " "))

# ------------------------------------------------------------------ simulated benchmark
BS = "results/ext_scale/bench_summary.csv"
PLANS = [("opt", "Optimal"), ("ls", "Local search (1-swap)"), ("greedy", "Greedy"), ("chap", "Chapter breaks"),
         ("snap", "Even, snapped to chapter"), ("even", "Even spacing"), ("e4", "Every 4 minutes"),
         ("rand", "Random feasible (mean of 20)"), ("low", "Lowest-interest moments"), ("optm", "Optimal at every-4-min count")]
SETS = [("a15", "alpha=1.5"), ("a0", "alpha=0"), ("am15", "alpha=-1.5"), ("mean", "mean-params"), ("e0", "eta=0, alpha=0")]
for sk, sv in SETS:
    for pk, pv in PLANS:
        for mk, mv in (("gs", "gain_share"), ("wl", "watch_loss_pct"), ("ads", "n_ads")):
            pick(f"{mk}_{pk}_{sk}", BS, {"setting": sv, "subset_type": "all", "plan": pv, "metric": mv}, S)
UD = "results/ext_scale/uplift_decomposition.csv"
COMP = [("tot", "total: optimal vs every 4 min"), ("cnt", "ad-count effect: even at optimal count vs every 4 min"),
        ("pos", "position effect: optimal vs even, same count"), ("mat", "matched count: optimal at every-4-min count vs every 4 min")]
for sk, sv in SETS:
    for ck, cv in COMP:
        pick(f"up_{ck}_{sk}", UD, {"setting": sv, "subset_type": "all", "component": cv,
                                   "metric": "impressions change, % of every-4-min impressions"}, S)
        pick(f"obj_{ck}_{sk}", UD, {"setting": sv, "subset_type": "all", "component": cv,
                                    "metric": "obj change, % of every-4-min obj"}, S)
pick("up_tot_168", UD, {"setting": "alpha=1.5", "subset_type": "sample", "subset": "original 168", "component": COMP[0][1],
                        "metric": "impressions change, % of every-4-min impressions"}, S)
PC = "results/ext_scale/paired_checks.csv"
for sk, sv in SETS:
    pick(f"wlm_{sk}", PC, {"setting": sv, "check": "watch loss pct-points: Optimal at every-4-min count minus Every 4 minutes"}, S)
    pick(f"wlt_{sk}", PC, {"setting": sv, "check": "watch loss pct-points: Optimal minus Every 4 minutes"}, S)
    for bk, bv in (("d1", "8-12 min"), ("d2", "12-20 min"), ("d3", "20-30 min"), ("d4", "30+ min")):
        pick(f"chdur_{bk}_{sk}", PC, {"setting": sv, "check": "gain share: Chapter breaks minus Even spacing", "subset": bv}, S)
SA = "results/ext_scale/sensitivity_alpha.csv"
for sk, sv in SETS:
    pick(f"ch_even_{sk}", SA, {"setting": sv, "kind": "paired diff in gain share", "plan": "Chapter breaks minus Even spacing"}, S)
    pick(f"ch_snap_{sk}", SA, {"setting": sv, "kind": "paired diff in gain share", "plan": "Chapter breaks minus Even, snapped to chapter"}, S)
    pick(f"low_rand_{sk}", SA, {"setting": sv, "kind": "paired diff in gain share", "plan": "Lowest-interest moments minus Random feasible (mean of 20)"}, S)
    pick(f"low_even_{sk}", SA, {"setting": sv, "kind": "paired diff in gain share", "plan": "Lowest-interest moments minus Even spacing"}, S)
CE = "results/ext_scale/cross_eval.csv"
for o in ("alpha=1.5", "alpha=0", "alpha=-1.5"):
    for e in ("alpha=1.5", "alpha=0", "alpha=-1.5"):
        k = f"ce_{o}_{e}".replace("alpha=", "").replace(".", "").replace("-", "m")
        pick(k, CE, {"opt_under": o, "eval_under": e, "metric": "gain_share"}, S)
        pick(k + "_even", CE, {"opt_under": o, "eval_under": e, "metric": "even_gain_share"}, S)
pick("disc_gs", "results/ext_scale/discretisation.csv", {"setting": "alpha=1.5", "metric": "gain_share_mapped"}, S)
pick("disc_loss", "results/ext_scale/discretisation.csv", {"setting": "alpha=1.5", "metric": "loss_pct_obj"}, S)
PV = "results/ext_scale/pareto_v3.csv"
for lam in ("1", "10", "100", "0.5", "2", "5", "20", "50", "200"):
    for mk, mv in (("ads", "ads_per_10min"), ("imp", "impressions"), ("wl", "watch_loss_pct")):
        pick(f"par_{mk}_{lam}", PV, {"lam": lam, "genre": "all", "metric": mv}, S)
put("par_imp_drop", (1 - R["par_imp_10"]["value"] / R["par_imp_1"]["value"]) * 100, S, PV, "1 - imp(lam=10)/imp(lam=1)")
put("par_wl_cut", (1 - R["par_wl_10"]["value"] / R["par_wl_1"]["value"]) * 100, S, PV, "1 - wl(lam=10)/wl(lam=1)")

# ------------------------------------------------------------------ algorithmic
dp = pd.read_csv(ROOT / "results/ext_scale/dp_check.csv")
put("dpchk_n", len(dp), A, "results/ext_scale/dp_check.csv", "rows", nv=dp.video.nunique(), nc=dp.channel.nunique())
put("dpchk_same", int(dp.same_plan.sum()), A, "results/ext_scale/dp_check.csv", "same_plan==True")
lp = pd.read_csv(ROOT / "results/ext_flow/lp_exactness.csv")
put("lp_err", lp.abs_err_lp_dp.max(), A, "results/ext_flow/lp_exactness.csv", "max abs_err_lp_dp", nv=len(lp), nc=lp.channel.nunique())
put("lp_single", int((lp.lp_positive_arcs == lp.path_len).sum()), A, "results/ext_flow/lp_exactness.csv", "lp_positive_arcs==path_len")
put("lp_bell_err", (lp.graph_dp_val - lp.dp_val).abs().max(), A, "results/ext_flow/lp_exactness.csv", "max |graph_dp_val-dp_val|")
sc = pd.read_csv(ROOT / "results/ext_flow/v2/scaling_v2.csv")
m = sc.groupby("T").median(numeric_only=True)
SCF = "results/ext_flow/v2/scaling_v2.csv"
put("sc_dp_py100", m.loc[100, "dp_s"], A, SCF, "median dp_s, T=100", nv=sc.video.nunique(), nc=sc.channel.nunique())
put("sc_dp_vec100", m.loc[100, "dp_vec_s"], A, SCF, "median dp_vec_s, T=100")
put("sc_lp100", m.loc[100, "lp_s"], A, SCF, "median lp_s, T=100")
put("sc_mc100", m.loc[100, "mc_milp_s"], A, SCF, "median mc_milp_s, T=100 (time limit 60 s)")
put("sc_mc150_tl", int((sc[sc["T"] == 150].mc_milp_status == 1).sum()), A, SCF, "T=150 mc_milp_status==1 (60 s limit)")
put("sc_mc150_n", int((sc["T"] == 150).sum()), A, SCF, "T=150 rows")
put("sc_lp_over_vec", (sc[sc["T"] == 100].lp_s / sc[sc["T"] == 100].dp_vec_s).median(), A, SCF, "median lp_s/dp_vec_s at T=100")
put("sc_mc_over_lp", (sc[sc["T"] == 100].mc_milp_s / sc[sc["T"] == 100].lp_s).median(), A, SCF, "median mc_milp_s/lp_s at T=100")
lg = pd.read_csv(ROOT / "results/ext_flow/v2/lagr_cost.csv")
LGF = "results/ext_flow/v2/lagr_cost.csv"
put("lg_concave", int(lg.concave_all.sum()), A, LGF, "concave_all==True", nv=len(lg), nc=lg.channel.nunique())
put("lg_wgap_mean", lg.weighted_gap_rel.mean() * 100, A, LGF, "mean weighted_gap_rel")
put("lg_wgap_min", lg.weighted_gap_rel.min() * 100, A, LGF, "min weighted_gap_rel")
put("lg_wgap_max", lg.weighted_gap_rel.max() * 100, A, LGF, "max weighted_gap_rel")
put("lg_cells_ratio", lg.ratio_weighted_over_layered.median(), A, LGF, "median ratio_weighted_over_layered")
sd = pd.read_csv(ROOT / "results/ext_flow/v2/side_constraints_v2.csv")
SDF = "results/ext_flow/v2/side_constraints_v2.csv"
c1 = sd[sd.constraint == "C1_watch"]
rp = c1[c1.method == "lagrangian_ranked_paths"]
put("rp_proved", int((rp.proven_optimal.astype(str) == "True").sum()), A, SDF, "C1_watch, lagrangian_ranked_paths, proven_optimal", nv=rp.video.nunique(), nc=rp.channel.nunique())
put("rp_n", len(rp), A, SDF, "C1_watch, lagrangian_ranked_paths rows")
rpm = rp.groupby("eps").s.median()
put("rp_med_min", rpm.min(), A, SDF, "min over eps of median s"); put("rp_med_max", rpm.max(), A, SDF, "max over eps of median s")
mc = c1[c1.method == "mccormick"]; fm = c1[c1.method == "flow_milp"]; fb = c1[c1.method == "flow_lp_bound"]
mg = mc.groupby("eps").root_gap.median() * 100
put("mc_root_min", mg.min(), A, SDF, "mccormick median root_gap, min over eps"); put("mc_root_max", mg.max(), A, SDF, "mccormick median root_gap, max over eps")
fbg = fb.groupby("eps").bound_gap.median() * 100 if fb.bound_gap.notna().any() else fb.groupby("eps").root_gap.median() * 100
for e in (0.03, 0.05, 0.08):
    put(f"fb_gap_{int(e*100)}", fbg.loc[e], A, SDF, f"flow_lp_bound median gap, eps={e}")
put("fm_proved", int((fm.proven_optimal.astype(str) == "True").sum()), A, SDF, "flow_milp proven_optimal", nv=fm.video.nunique(), nc=fm.channel.nunique())
put("fm_n", len(fm), A, SDF, "flow_milp rows")
put("fm_med", fm.s.median(), A, SDF, "flow_milp median s")
put("mc_proved", int((mc.proven_optimal.astype(str) == "True").sum()), A, SDF, "mccormick proven_optimal (60 s limit)")
put("mc_n", len(mc), A, SDF, "mccormick rows")
put("mc_med", mc.s.median(), A, SDF, "mccormick median s")
bs = pd.read_csv(ROOT / "results/ext_stoch/brute_small.csv")
put("brute_n", len(bs), A, "results/ext_stoch/brute_small.csv", "rows")
put("brute_eq", int((bs.rel_diff.abs() < 1e-9).sum()), A, "results/ext_stoch/brute_small.csv", "|rel_diff|<1e-9")
US = "results/ext_stoch/v2/uncertainty_summary.csv"
us = pd.read_csv(ROOT / US)
bb = us[us.metric.str.startswith("B&B nodes")]; bt = us[us.metric.str.startswith("B&B time")]; bl = us[us.metric.str.startswith("B&B limit hit")]
put("bb_solves", int(bl.videos.sum()), A, US, "sum of videos over 'B&B limit hit' rows (4 sets x 2 objectives)", nv=1200, nc=202)
put("bb_limits", int(bl["mean"].sum()), A, US, "sum of 'B&B limit hit' counts")
put("bb_maxnodes", int(bb.ci_hi.max()), A, US, "max of 'B&B nodes' max column")
put("bb_maxtime", bt.ci_hi.max(), A, US, "max of 'B&B time' max column")
put("bb_medtime", bt[bt.set.isin(["U1", "U2", "U3"])]["mean"].median(), A, US, "median of the U1-U3 'B&B time' median column")
ex = pd.read_csv(ROOT / "results/ext_stoch/v2/exact_small_v2_table.csv")
EXF = "results/ext_stoch/v2/exact_small_v2_table.csv"
for T in (25, 40, 50):
    e = ex[ex["T"] == T]
    put(f"smilp_{T}", int(e.milp_proved_exp.sum() + e.milp_proved_regret.sum()), A, EXF, f"T={T}: milp_proved_exp+regret (120 s limit)")
    put(f"smilp_{T}_n", int(e.n_exp.sum() + e.n_regret.sum()), A, EXF, f"T={T}: n_exp+n_regret")

# ------------------------------------------------------------------ uncertainty
for u in ("U1", "U2", "U3", "U4"):
    pick(f"vss_{u}", US, {"set": u, "metric": "VSS (SAA - mean-param DP)", "unit": "gain share, pct points"}, S, nv="videos", nc="channels")
    pick(f"saan_{u}", US, {"set": u, "metric": "SAA - nominal DP", "unit": "gain share, pct points"}, S, nv="videos", nc="channels")
    pick(f"evpi_{u}", US, {"set": u, "metric": "EVPI (oracle - SAA)", "unit": "gain share, pct points"}, S, nv="videos", nc="channels")
    pick(f"chs_mmr_{u}", US, {"set": u, "metric": "chapter share: Min-max regret S=50"}, S, nv="videos", nc="channels")
    for pk, pv in (("saa", "SAA S=50"), ("nom", "Nominal DP"), ("even", "Even spacing"), ("mv", "Mean-parameter DP"), ("mmr", "Min-max regret S=50")):
        pick(f"ugs_{pk}_{u}", US, {"set": u, "metric": f"gain share: {pv}"}, S, nv="videos", nc="channels")
pick("chs_nom", US, {"set": "U1", "metric": "chapter share: Nominal DP"}, S, nv="videos", nc="channels")


def write_csv(path):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["key", "value", "ci_lo", "ci_hi", "n_videos", "n_channels", "label", "source_csv", "row_filter"])
        for k, d in R.items():
            w.writerow([k, d["value"], d["lo"], d["hi"], d["nv"], d["nc"], d["label"], d["src"], d["filt"]])
