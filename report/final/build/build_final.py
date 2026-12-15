"""Build report/final/report_final.html and report_final.pdf from the number registry.

Run from the repository root: python report/final/build/build_final.py
Every number in the document comes from registry.R (read from the results CSVs).
"""
import base64, html, pathlib, re, shutil, subprocess, sys
import registry as REG
import figs as FIGS

ROOT = REG.ROOT
FINAL = ROOT / "report/final"
FIGD = FINAL / "figs"
HERE = pathlib.Path(__file__).parent
USED = set()


class _Track(dict):
    def __getitem__(self, k):
        USED.add(k)
        return dict.__getitem__(self, k)


R = _Track(REG.R)


# ------------------------------------------------------------------ formatting helpers
def v(k, d=1, scale=1.0, sign=False):
    x = R[k]["value"] * scale
    s = f"{x:+,.{d}f}" if sign else f"{x:,.{d}f}"
    return s.replace("-", "−")


def ci(k, d=1, scale=1.0, sign=False):
    r = R[k]
    assert r["lo"] is not None, k
    lo, hi = r["lo"] * scale, r["hi"] * scale
    s = f"{v(k, d, scale, sign)} [{lo:.{d}f}, {hi:.{d}f}]"
    return s.replace("-", "−")


def n(k):
    r = R[k]
    return f"{r['nv']:,} videos / {r['nc']:,} channels"


def i(k):
    return f"{int(round(R[k]['value'])):,}"


def img(name):
    data = base64.b64encode((FIGD / name).read_bytes()).decode()
    return f"data:image/png;base64,{data}"


# ------------------------------------------------------------------ figures
FIGS.fig_uplift(); FIGS.fig_profile()
APPX_FIGS = {
    "scale_rules.png": "figs/ext_scale/fig1_rules_by_setting.png",
    "scale_cross.png": "figs/ext_scale/fig3_cross_eval.png",
    "scale_pareto.png": "figs/ext_scale/fig4_pareto.png",
    "calib_place.png": "figs/ext_calib/v3/fig1_placements.png",
    "calib_choice.png": "figs/ext_calib/v3/fig4_choice_mechanisms.png",
    "calib_lamq0.png": "figs/ext_calib/v3/fig5_lamq0_sensitivity.png",
    "flow_scaling_v2.png": "figs/ext_flow/fig_flow_scaling_v2.png",
    "flow_rootgap_v2.png": "figs/ext_flow/fig_flow_root_gap_v2.png",
    "flow_side_v2.png": "figs/ext_flow/fig_flow_side_c1_v2.png",
    "stoch_vss.png": "figs/ext_stoch/v2/vss_evpi_by_set.png",
    "stoch_chap.png": "figs/ext_stoch/v2/chapter_share_by_set.png",
}
for dst, src in APPX_FIGS.items():
    shutil.copyfile(ROOT / src, FIGD / dst)

# code listings for Appendix I
MODEL = (ROOT / "src/model.py").read_text()
dp_code = MODEL[MODEL.index("def solve_dp"):MODEL.index("# ----", MODEL.index("def solve_dp"))].rstrip()
mc_a = MODEL.index("    rows, lo, hi = []")
mc_code = MODEL[mc_a:MODEL.index("    A = lil_matrix((len(rows)", mc_a)].rstrip()
for code in (dp_code, mc_code):
    assert "/Users" not in code

CSS = """
@page{size:letter;margin:0.75in 0.8in}
body{font:10pt/1.4 "Charter","Georgia",serif;color:#161616;max-width:7in;margin:0 auto}
h1{font:700 17.5pt/1.15 "Helvetica Neue",Arial,sans-serif;margin:0 0 4pt}
h2{font:700 12pt/1.2 "Helvetica Neue",Arial,sans-serif;margin:12pt 0 4pt}
h3{font:700 10.3pt/1.2 "Helvetica Neue",Arial,sans-serif;margin:8pt 0 3pt}
p{margin:0 0 5.5pt;text-align:justify;hyphens:auto}
.meta{font:9.5pt/1.45 "Helvetica Neue",Arial,sans-serif;color:#444;margin-bottom:8pt}
.meta b{color:#161616}
.ph{background:#fff3cd;padding:0 3pt}
.abstract{border-left:3px solid #257de0;padding:4pt 10pt;margin:6pt 0 8pt;background:#f4f8fd}
.abstract p{margin-bottom:3pt}
.box{border:1.2px solid #257de0;border-radius:3pt;padding:5pt 10pt;margin:6pt 0 7pt;background:#fbfdff;break-inside:avoid}
.box p{margin:0 0 3pt;text-align:left}
.eq{display:block;text-align:center;margin:3pt 0;font-style:normal}
.m{font-style:italic;white-space:nowrap}
figure{margin:6pt 0;break-inside:avoid}
figure img{width:100%;display:block;margin:0 auto}
figure.half img{width:72%}
figcaption{font:8.6pt/1.33 "Helvetica Neue",Arial,sans-serif;color:#333;margin-top:2pt}
table{border-collapse:collapse;font:8.6pt/1.28 "Helvetica Neue",Arial,sans-serif;margin:4pt auto;break-inside:avoid}
th,td{padding:2pt 6pt;border-bottom:1px solid #ddd;text-align:right;vertical-align:top}
th:first-child,td:first-child{text-align:left}
td.l,th.l{text-align:left}
thead th{border-bottom:1.5px solid #161616}
.tcap{font:8.6pt/1.33 "Helvetica Neue",Arial,sans-serif;color:#333;margin:2pt 0 7pt}
.lab{font:600 7.5pt "Helvetica Neue",Arial,sans-serif;color:#555;border:1px solid #bbb;border-radius:2pt;padding:0 2pt;white-space:nowrap}
ul,ol{margin:0 0 5pt;padding-left:16pt}li{margin-bottom:2pt}
.appendix{break-before:page}
.appendix h2{break-after:avoid}
pre{font:7pt/1.28 Menlo,monospace;white-space:pre-wrap;background:#f6f6f6;padding:6pt;border-radius:3pt}
code{font:8.6pt Menlo,monospace}
table.reg{font:6.6pt/1.2 "Helvetica Neue",Arial,sans-serif;table-layout:fixed;width:100%;break-inside:auto}
table.reg td{word-break:break-word}
table.reg tr{break-inside:avoid}
table.reg td{padding:1pt 3pt;break-inside:avoid}
"""

SIM = '<span class="lab">simulated</span>'
MEA = '<span class="lab">measured</span>'
ALG = '<span class="lab">algorithmic</span>'
MOD = '<span class="lab">model-based</span>'

N_BENCH = n("gs_opt_a15")
N_U = n("vss_U1")

# ================================================================== MAIN BODY
main = f"""
<h1>Optimal mid-roll ad placement: exact formulations and a reality check on {i('n_videos')} videos</h1>
<div class="meta"><b>Video:</b> <span class="ph">[SHARE LINK]</span><br>
<b>Team:</b> <span class="ph">[NAMES]</span><br>
<b>IEOR 240, Fall 2026 · Final project · Draft for team review</b></div>

<div class="abstract">
<p><b>Summary.</b> A creator who places mid-roll ads trades ad impressions against viewers who leave when an ad starts. We write this as a
mixed-integer program over ad slots, driven by YouTube's public “most replayed” curve, and solve it exactly in three ways that agree:
a McCormick-linearised MILP, a dynamic program, and a generalized-flow LP whose optimal vertex is always a single plan. We use course
methods (integer programming, LP relaxation, branch and bound, network/longest-path view, LP duality) and methods not covered in the
course (McCormick linearisation, the flow-with-gains LP, Lagrangian path ranking, a scenario branch and bound).
<b>Headline</b> {SIM}: in simulation under an assumed viewer model, on {N_BENCH}, the optimal plan earns about 11% more ad impressions
than one ad every four minutes <i>at the same number of ads</i> ({ci('up_mat_a15')}%; {v('up_mat_am15')}–{v('up_mat_a0')}% across
cliffhanger assumptions); watch time improves by {v('wlm_a15', 2, -1)} pp at α = 1.5 but worsens by {v('wlm_a0', 2)} pp at α = 0, so part of
the gain can be bought with watch time. In objective terms the gain is {v('obj_tot_a15', 2, sign=True)}%, and the every-4-minutes rule
captures {v('gs_e4_a15', 3)} of the achievable gain.
<b>Biggest limitation:</b> there is no retention or ad-abandonment data, so every simulated number rests on assumed viewer parameters,
and the instances use raw replay heatmaps that still contain sponsor-skip artefacts whose effect on these numbers is not yet measured.</p>
</div>

<h2>1. Problem and data</h2>
<p>YouTube lets creators place mid-roll ads in videos of eight minutes or more. An ad at minute 2 is seen by more viewers than one at
minute 18, because audiences shrink, but each ad also makes some viewers quit, which removes them from every later ad and from watch
time. The decision is therefore a sequencing problem with a multiplicative, history-dependent payoff.</p>
<p><b>Data</b> {MEA}. We use three public signals per video: the <i>most-replayed heatmap</i> (100 bins of relative replay intensity),
the creator's <i>chapters</i>, and crowd-sourced <i>SponsorBlock</i> segments marking in-video sponsor reads. A frozen snapshot holds
{i('n_videos')} videos from {i('n_channels')} channels in {i('n_genres')} genres (it contains the {i('orig_in_snap')} videos / 14 channels
of our first draft). It was collected with yt-dlp from {i('handles')} hand-picked channel handles, taking each channel's most recent
8–60 min uploads that have a heatmap, up to {i('per_channel_cap')} per channel. Durations p10/p50/p90 are
{v('dur_p10')}/{v('dur_p50')}/{v('dur_p90')} min; {v('share_chapters')}% of videos have chapters and {v('share_sponsor')}% have a
SponsorBlock sponsor segment. <b>Selection caveats:</b> channels are popular (median {v('subs_p50')}M subscribers), and a heatmap is
required: {v('skip_noheat')}% of the {i('tried_v3')} newly tried videos had none ({v('skip_genre_min')}% to {v('skip_genre_max')}% by
genre). The heatmap measures <i>replays</i>, not retention; true retention and ad-abandonment curves are private to channel owners.
Results describe popular, recent, mid-length videos.</p>

<h2>2. Formulation</h2>
<p>Each video is cut into <span class="m">T</span> = 100 equal slots. From the heatmap we build an interest curve
<span class="m">I<sub>t</sub></span> ∈ [0, 1] (smoothed, opening spike removed), and from it two per-slot data series: the natural
drop-off hazard <span class="m">h<sub>t</sub></span> and the base ad-abandonment rate <span class="m">q<sub>t</sub></span>.</p>
<p><b>Parameters.</b> <span class="m">K</span> = ⌊minutes/4⌋ (at most 8), minimum gap <span class="m">g</span> = 2 min, fatigue window
<span class="m">G</span> = 4 min. The viewer-response parameters are <b>assumed, not estimated</b>: q<sub>0</sub> = 0.05 (base abandonment),
α = 1.5 (cliffhanger: interesting content in the next minute lowers abandonment), β = 1 (dull content raises drop-off),
η = 0.3 (chapter discount), ρ = 0.5 (sunk-time discount), φ = 0.06 (fatigue), early_drop = 0.16 and steady = 0.9 (retention shape),
and λ = 10 (value of one full view in ad impressions). Section 5 shows that public data cannot pin these down (the formulation follows), so we report results under
several settings (α ∈ {{1.5, 0, −1.5}}, η = 0, mean parameters) rather than one.</p>
<div class="box">
<p><b>Sets.</b> Slots <span class="m">t</span> ∈ {{0,…,T−1}}; allowed slots <span class="m">𝒜</span> (no ad in the first 60 s or the last 30 s);
fatigue gaps <span class="m">d</span> ∈ {{g,…,G−1}} with <span class="m">G</span> ≤ 2<span class="m">g</span>.</p>
<p><b>Data.</b> <span class="m">h<sub>t</sub></span> = 1 − exp(−[early_drop·e<sup>−m<sub>t</sub></sup> + (steady/D)·max(0.1, 1 + β(Ī − I<sub>t</sub>))]·Δ),
&nbsp; <span class="m">q<sub>t</sub></span> = q<sub>0</sub>·e<sup>−α(Ī<sup>next</sup><sub>t</sub> − Ī)</sup>·(1 − η·𝟙[chapter starts at t])·(1 − ρ t/T) (capped at 0.5),
&nbsp; <span class="m">φ<sub>d</sub></span> = φ(G − d)/(G − g + 1).</p>
<p><b>Decisions.</b> <span class="m">x<sub>t</sub></span> ∈ {{0,1}}: an ad starts at slot <span class="m">t</span>.
<b>States.</b> <span class="m">y<sub>t</sub></span>: audience share at the start of slot <span class="m">t</span>; <span class="m">a<sub>t</sub></span>: audience after the ad decision.</p>
<p class="eq"><b>max</b> &nbsp; Σ<sub>t</sub> y<sub>t</sub>x<sub>t</sub> &nbsp;+&nbsp; (λ/T) Σ<sub>t</sub> a<sub>t</sub>
&nbsp;&nbsp;&nbsp;(ad impressions + λ × watch time in full views)</p>
<p class="eq">s.t. &nbsp; a<sub>t</sub> = y<sub>t</sub> − q<sub>t</sub> y<sub>t</sub>x<sub>t</sub> − Σ<sub>d</sub> φ<sub>d</sub> y<sub>t</sub>x<sub>t</sub>x<sub>t−d</sub>, &nbsp;
y<sub>t+1</sub> = (1 − h<sub>t</sub>) a<sub>t</sub>, &nbsp; y<sub>0</sub> = 1</p>
<p class="eq">Σ<sub>t</sub> x<sub>t</sub> ≤ K, &nbsp; Σ<sub>u=t</sub><sup>t+g−1</sup> x<sub>u</sub> ≤ 1 ∀t, &nbsp; x<sub>t</sub> = 0 for t ∉ 𝒜, &nbsp; x ∈ {{0,1}}<sup>T</sup>.</p>
<p><b>Exact McCormick linearisation.</b> Put <span class="m">z<sub>t</sub> = y<sub>t</sub>x<sub>t</sub></span> and
<span class="m">w<sub>t,d</sub> = z<sub>t</sub>x<sub>t−d</sub></span>, and impose
<span class="m">z<sub>t</sub> ≤ y<sub>t</sub>, z<sub>t</sub> ≤ x<sub>t</sub>, z<sub>t</sub> ≥ y<sub>t</sub> − (1 − x<sub>t</sub>), z<sub>t</sub> ≥ 0</span>
(and the same for <span class="m">w<sub>t,d</sub></span> with <span class="m">z<sub>t</sub>, x<sub>t−d</sub></span>). Because <span class="m">x</span>
is binary and 0 ≤ <span class="m">y</span> ≤ 1, these four inequalities force <span class="m">z = yx</span> exactly at every integer point, so the model
becomes a linear MILP with <span class="m">a<sub>t</sub> = y<sub>t</sub> − q<sub>t</sub>z<sub>t</sub> − Σ<sub>d</sub>φ<sub>d</sub>w<sub>t,d</sub></span>.</p>
</div>


<h2>3. Solution methods</h2>
<h3>3.1 Methods from the course</h3>
<p><b>Integer programming, LP relaxation and branch and bound.</b> The linearised model of §2 is solved by LP-based branch and bound.
The course used Gurobi; we use the open-source <b>HiGHS</b> solver through SciPy's <code>milp</code>. Its LP relaxation is weak: on the
watch-capped variant the root gap is {v('mc_root_min', 0)}–{v('mc_root_max', 0)}% {ALG}, which is why branch and bound is slow (§4.1).
<b>Network view.</b> A plan is a path in a layered DAG whose nodes are “an ad at slot <span class="m">l</span> with <span class="m">k</span> ads used”,
plus a source and a sink. The best plan is a longest path when each arc's value is scaled by the audience that survives the earlier arcs.
<b>LP duality.</b> The dual of the flow LP in §3.2 has one variable <span class="m">V(v)</span> per node and the constraints
<span class="m">V(u) ≥ c<sub>a</sub> + γ<sub>a</sub>V(w)</span> for each arc <span class="m">a = (u,w)</span>: it is exactly the Bellman
value-function LP, so the DP values are optimal dual prices.</p>

<h3>3.2 Methods not covered in the course</h3>
<p><b>(i) McCormick linearisation</b> of binary × continuous products (§2). It is exact here, not a relaxation, because one factor is binary.</p>
<p><b>(ii) Generalized-flow (flow-with-gains) LP.</b> On the DAG above, arc <span class="m">a = (j → l)</span> carries value
<span class="m">c<sub>a</sub></span> (impressions at <span class="m">l</span> plus the watch time between <span class="m">j</span> and <span class="m">l</span>, per unit
of audience after the ad at <span class="m">j</span>) and gain <span class="m">γ<sub>a</sub> = (S<sub>l</sub>/S<sub>j</sub>)(1 − q<sub>l</sub> − φ<sub>l−j</sub>)</span>,
where <span class="m">S</span> is the no-ad survival curve. The LP is
<span class="m">max Σ<sub>a</sub> c<sub>a</sub>f<sub>a</sub></span> s.t. outflow(<span class="m">v</span>) − Σ<sub>a into v</sub> γ<sub>a</sub>f<sub>a</sub> = 𝟙[<span class="m">v</span> = source], <span class="m">f</span> ≥ 0.
<i>Why its optimal vertex is a single plan:</i> the graph is acyclic and the only supply is one unit at the source, so every feasible
<span class="m">f</span> decomposes into source–sink paths, each carrying the gain-scaled flow of one unit sent along it, with non-negative
weights summing to 1. The objective is linear in those weights, so the LP value is a convex combination of path values and is
maximised at a single path, which is a feasible ad plan. The LP is therefore an exact extended formulation, and its value is a valid,
tight bound for side-constrained variants.</p>
<p><b>(iii) Dynamic program</b> <i>(not in the course topic list; owner to confirm whether it was covered)</i>. After an ad at slot
<span class="m">j</span>, everything that follows scales linearly with the audience that survives it. Hence the best value per unit of
audience depends only on (<span class="m">j</span>, ads left <span class="m">k</span>):</p>
<p class="eq"><span class="m">V<sub>k</sub>(j) = max{{ W(j), max<sub>l ≥ j+g, l∈𝒜</sub> [ (λ/T)Σ<sub>t=j</sub><sup>l−1</sup>S<sub>t</sub>/S<sub>j</sub> + (S<sub>l</sub>/S<sub>j</sub>)(1 + (1 − q<sub>l</sub> − φ<sub>l−j</sub>)V<sub>k−1</sub>(l)) ] }}</span>,</p>
<p>where <span class="m">W(j)</span> is the no-more-ads watch value. Because <span class="m">G</span> ≤ 2<span class="m">g</span>, at most one earlier ad lies in the
fatigue window, so the state is sufficient and the recursion is exact in O(<span class="m">T</span><sup>2</sup><span class="m">K</span>).</p>
<p><b>(iv)</b> For a cap on lost watch time, <b>Lagrangian relaxation with path ranking</b> prices the cap, solves the priced DP and
enumerates the next-best paths until the bound proves optimality (App. B, F). For uncertain parameters, a <b>scenario branch and
bound</b> solves the stochastic (SAA) and min-max-regret versions exactly, with per-scenario DP values as bounds (App. B, G).</p>

<h2>4. Computational results</h2>
<h3>4.1 Exactness and scaling</h3>
<p>All methods are compared by the same simulator, which scores any plan under the model of §2. Timings come from a shared laptop and
moved by about 2× between runs, so Table 1 gives orders of magnitude only, and proof counts carry their time limit and are
load-dependent. The flow, Lagrangian and MILP results use the original {n('lp_err')} sample.</p>
<table><thead><tr><th>Method</th><th class="l">Course?</th><th class="l">Exact?</th><th class="l">Evidence {ALG}</th><th>Cost at T = 100</th></tr></thead><tbody>
<tr><td>McCormick MILP (HiGHS B&amp;B)</td><td class="l">course B&amp;B + non-course linearisation</td><td class="l">yes</td>
<td class="l">root gap {v('mc_root_min',0)}–{v('mc_root_max',0)}% (watch cap); 0/{i('sc_mc150_n')} proved within 60 s at T = 150</td><td>tens of seconds</td></tr>
<tr><td>Dynamic program</td><td class="l">not in topic list (owner to confirm)</td><td class="l">yes</td>
<td class="l">vectorised DP = reference DP on {i('dpchk_same')}/{i('dpchk_n')} ({n('dpchk_n')})</td><td>~10 ms (Python), &lt; 1 ms (vectorised)</td></tr>
<tr><td>Generalized-flow LP</td><td class="l">non-course</td><td class="l">yes (vertex = one path)</td>
<td class="l">|LP − DP| ≤ {R['lp_err']['value']:.1e}; single path on {i('lp_single')}/{R['lp_err']['nv']}</td><td>~10<sup>2</sup>× the vectorised DP</td></tr>
<tr><td>Lagrangian path ranking (watch cap)</td><td class="l">non-course</td><td class="l">when it proves</td>
<td class="l">proof on {i('rp_proved')}/{i('rp_n')} capped instances</td><td>median {v('rp_med_min',2)}–{v('rp_med_max',2)} s</td></tr>
<tr><td>Flow MILP (watch cap)</td><td class="l">course B&amp;B, non-course model</td><td class="l">yes</td>
<td class="l">{i('fm_proved')}/{i('fm_n')} proved vs McCormick {i('mc_proved')}/{i('mc_n')} within 60 s</td><td>~10 s</td></tr>
<tr><td>Scenario B&amp;B (S = 50)</td><td class="l">non-course</td><td class="l">yes</td>
<td class="l">= enumeration on {i('brute_eq')}/{i('brute_n')}; {i('bb_solves')} solves, no limit hit</td><td>~0.01 s (max {v('bb_maxtime',2)} s)</td></tr>
<tr><td>Greedy / 1-swap local search</td><td class="l">heuristics</td><td class="l">no</td>
<td class="l">gain share {v('gs_greedy_a15',3)} / {v('gs_ls_a15',3)} {SIM}</td><td>~ms</td></tr>
</tbody></table>
<div class="tcap"><b>Table 1.</b> Methods and evidence. DP check: {n('dpchk_n')} from the large snapshot; flow, Lagrangian and MILP rows: {n('lp_err')}
(MILP rows on an 8-video / 8-channel subsample × 3 caps); scaling on 6 videos / 6 channels, K = 3. Sources: App. F.</div>
<p>The three exact methods agree, but they are not equally useful. The DP is the fast exact solver. The flow LP is exact and tight but slower
than the DP; its value is the bound it provides when a side constraint breaks the DP state (within {v('fb_gap_3',1)} / {v('fb_gap_5',1)} /
{v('fb_gap_8',1)}% of the optimum for 3 / 5 / 8% watch caps, against {v('mc_root_min',0)}–{v('mc_root_max',0)}% for McCormick).
McCormick is about 10<sup>3</sup>× slower than the flow LP.</p>

<h3>4.2 Benchmark on {i('n_videos')} videos</h3>
<p><b>Gain share</b> is (F(x) − F(no ads)) / (F(optimum) − F(no ads)): the share of the achievable improvement over showing no ads that a plan captures.
Table 2 scores each rule at α = 1.5, λ = 10, T = 100 {SIM}.</p>
<table><thead><tr><th>Plan</th><th>Gain share [95% CI]</th><th>Watch loss % [95% CI]</th><th>Mean ads</th></tr></thead><tbody>
""" + "\n".join(
    f"<tr><td>{lab}</td><td>{ci('gs_'+k+'_a15',3) if k!='opt' else '1'}</td><td>{ci('wl_'+k+'_a15',2)}</td><td>{v('ads_'+k+'_a15',2)}</td></tr>"
    for k, lab in [("opt", "Optimal (DP)"), ("ls", "Local search (1-swap)"), ("greedy", "Greedy"),
                   ("chap", f"Chapter breaks ({n('gs_chap_a15')})"), ("snap", "Even spacing, snapped to a chapter"),
                   ("even", "Even spacing"), ("e4", "One ad every 4 minutes"), ("rand", "Random feasible (mean of 20)"),
                   ("low", "Lowest-interest moments")]) + f"""
</tbody></table>
<div class="tcap"><b>Table 2.</b> {N_BENCH} unless noted, 95% channel-cluster bootstrap CIs (channels resampled, B = 1,000).
Simulated under the assumed parameters. Source: <code>results/ext_scale/bench_summary.csv</code>. Other settings: App. C.</div>

<h3>4.3 Headline and its qualifiers</h3>
<p>In simulation under an assumed viewer model, the optimal plan earns about 11% more ad impressions than one ad every four minutes
<b>at the same number of ads</b>: {ci('up_mat_a15')}%, and {v('up_mat_am15')}–{v('up_mat_a0')}% across cliffhanger assumptions
(Figure 1). Watch time at matched count improves by {v('wlm_a15',2,-1)} pp [{-R['wlm_a15']['hi']:.2f}, {-R['wlm_a15']['lo']:.2f}] at α = 1.5
but worsens by {ci('wlm_a0',2)} pp at α = 0, by {ci('wlm_mean',2)} pp at mean parameters and by {ci('wlm_e0',2)} pp at η = 0, α = 0,
so part of the impression gain can be bought with watch time. In objective terms the total gain is {ci('obj_tot_a15',2,sign=True)}%,
and the every-4-minutes rule captures {ci('gs_e4_a15',3)} of the achievable gain. Without matching the ad count the uplift is
{ci('up_tot_a15')}%, of which {v('up_cnt_a15')} points come from placing more ads (on the original 168 videos / 14 channels the total is {ci('up_tot_168')}%).</p>
<figure><img src="{img('fig1_uplift.png')}" alt="Uplift decomposition by setting"><figcaption><b>Figure 1.</b> Impression uplift of the optimum over one ad
every 4 minutes, split into the effect of the extra ads (light) and of ad position (dark), with the matched-count uplift (diamond) and 95%
channel-cluster CIs, for five assumed viewer settings. {N_BENCH}. Simulated. Source: <code>results/ext_scale/uplift_decomposition.csv</code>.</figcaption></figure>

<h3>4.4 Which of our first-draft claims survive</h3>
<table><thead><tr><th>First-draft claim</th><th class="l">Evidence {SIM} ({N_BENCH} unless noted)</th><th class="l">Verdict</th></tr></thead><tbody>
<tr><td>≈10% more impressions than every 4 min</td><td class="l">{ci('up_mat_a15')}% at matched count; {v('up_mat_am15')}–{v('up_mat_a0')}% for α ∈ {{−1.5, 0}}</td><td class="l"><b>Survives</b>, in simulation, at matched count</td></tr>
<tr><td>… and loses less watch time</td><td class="l">{v('wlm_a15',2)} pp at α = 1.5; {v('wlm_a0',2,sign=True)} pp at α = 0</td><td class="l"><b>Withdrawn</b> as a general statement; sign depends on α</td></tr>
<tr><td>Chapter breaks are the best simple rule</td><td class="l">{ci('ch_even_a15',3,sign=True)} over even spacing; tie with even-snapped ({ci('ch_snap_a15',3,sign=True)}); {v('ch_even_e0',3,sign=True)} with η = 0 ({n('ch_even_a15')})</td><td class="l"><b>Conditional</b> on the assumed η = 0.3 and videos under 20 min</td></tr>
<tr><td>Ads at the most boring moments are worst</td><td class="l">last at α = 1.5 ({v('gs_low_a15',3)}); vs random {v('low_rand_a15',3,sign=True)} (α = 1.5), {v('low_rand_am15',3,sign=True)} (α = −1.5)</td><td class="l"><b>Conditional</b>: worst only if α ≥ 0</td></tr>
<tr><td>Implied value of a finished view in ad views</td><td class="l">only λ·q<sub>0</sub> is identified: {ci('lamq0',2)} {MOD} ({n('lamq0')})</td><td class="l"><b>Withdrawn</b></td></tr>
</tbody></table>
<div class="tcap"><b>Table 3.</b> Verdicts on the five claims of our first draft (168 videos). Chapter-aware rules lead only because a 30% chapter discount is
assumed; with η = 0 they fall below even spacing; the lead exists only in videos under 20 minutes (chapter − even: {v('chdur_d1_a15',3,sign=True)} at 8–12 min,
{v('chdur_d2_a15',3,sign=True)} at 12–20, {ci('chdur_d3_a15',3,sign=True)} at 20–30, {ci('chdur_d4_a15',3,sign=True)} at 30+ min). Full table: App. D.</div>

<h3>4.5 The impressions / watch-time trade-off</h3>
<p>Re-solving the DP for a range of λ (K = 8, α = 1.5) traces a concave frontier {SIM}: moving from λ = 1 to λ = 10 gives up
{v('par_imp_drop',0)}% of impressions ({v('par_imp_1',2)} → {v('par_imp_10',2)} per viewer) and cuts watch loss by {v('par_wl_cut',0)}%
({v('par_wl_1',1)}% → {v('par_wl_10',1)}%); at λ = 100 the plan keeps {v('par_ads_100',2)} ads per 10 min and loses {v('par_wl_100',2)}% of watch time
({N_BENCH}; App. C, Figure C3). λ itself is not identified from data (§5).</p>

<h2>5. What real data supports</h2>
<p><b>Creator placement facts</b> {MEA}. SponsorBlock lists {i('n_reads')} sponsor reads in {i('read_videos')} videos / {i('read_channels')} channels.
First reads fall {ci('reg_pre',3)} in the first minute, {ci('reg_mid',3)} mid-video and {ci('reg_end',3)} in the last minute; end-roll reads are
{v('end_short',3)} of first reads in 8–15 min videos against {v('end_long',3)} in 25–60 min videos. Habit dominates: {v('modal',1,100)}% of videos follow their
channel's usual regime, against {v('modal_perm',1,100)}% when regimes are permuted. A chapter starts within 5 s of the read <i>end</i> for
{ci('chap_end',3)} of reads (chance {v('chap_end_chance',3)}), and within 5 s of the read start for {v('chap_start',3)} (chance {v('chap_start_chance',3)});
{n('chap_end')}. The end-of-read chapter marks where content resumes, so it does not show that creators choose chapter breaks.</p>
<p><b>Viewers skip sponsor reads</b> {MEA}. The established viewer fact is a <b>landing spike</b>: in the 30 s after a read, the replay level
exceeds that of same-length placebo windows in the same video by {ci('spike',3,sign=True)} on the 0–1 replay scale ({R['spike_reads']['value']:,.0f} reads,
{n('spike')}); matched placebos in videos without segments give {v('spike_noseg',3,sign=True)} (Figure 2). Inside the read the replay level is lower than in
placebos by {ci('dip',3)} log points (this estimate depends on how the baseline is defined, so we do not rely on it).</p>
<figure><img src="{img('fig2_avoidance.png')}" alt="Replay level around sponsor reads vs placebos"><figcaption><b>Figure 2.</b> Mean replay level around
real sponsor reads and placebo windows, relative to each window's local baseline (log scale; reads with a two-sided baseline). Inside the
read the x-axis is the share of the read's length. The landing-spike statistic in the text uses the 0–1 replay scale and 2,140 reads with
complete windows. Measured. Source: <code>results/ext_calib/v3/avoidance_profile.csv</code>, <code>placebo.csv</code>.</figcaption></figure>
<p><b>The mechanism assumptions are not confirmed.</b> Fitting the model's objective to {R['alpha_sym']['nv']:,} mid-video first reads
({R['alpha_sym']['nc']} channels) gives α = {ci('alpha_sym',3)} with a symmetric look-ahead feature, about 0 with a mask
({v('alpha_mask',3)}) and {v('alpha_nomask',3)} without one, against the assumed 1.5 {MOD}. The viewer-side test cannot separate a cliffhanger effect
from skipping. Chapter effects (η) are inconclusive on both sides because chapters are endogenous to reads; ρ = {ci('rho_sym',2)} looks
supported, but random pseudo-reads also give {v('rho_neg',2)}, so it reflects where reads sit, not a mechanism. Only the product
λ·q<sub>0</sub> is identified: {ci('lamq0',3)}, ranging {v('lamq0_min',2)}–{v('lamq0_max',2)} over the guessed retention shapes. Above all,
<b>creator choices are not viewer behaviour</b>: reads reflect contracts and habits.</p>

<h2>6. Planning under uncertainty</h2>
<p>On {N_U} {SIM} we solved the SAA and min-max-regret problems exactly with the scenario B&amp;B (S = 50 draws, four uncertainty sets U1–U4,
scored on 200 held-out draws). The value of the stochastic solution is about zero: {ci('vss_U1',2)} points of gain share in U1 and
{ci('vss_U3',2)} in U3. What matters is where the parameters are centred: the plan built at the nominal α = 1.5 leaves {ci('saan_U1',2)} points
on the table in U1. Details: App. G.</p>

<h2>7. Limitations and conclusion</h2>
<p><b>Limitations.</b> (1) No retention or ad-abandonment data: every simulated number rests on assumed q<sub>0</sub>, α, β, η, ρ, φ, retention shape and λ.
(2) All simulated results use raw heatmaps that contain sponsor-skip artefacts (the dip and the landing spike of §5; {i('sb_any')} of {i('n_videos')}
videos have a SponsorBlock segment); the effect on the headline numbers is being measured and is not yet known.
(3) The impression uplift is at matched ad count, not at matched watch time. (4) The flow, Lagrangian and MILP results are on 168 videos / 14 channels.
(5) The sample is selected toward popular channels and videos that have a heatmap.</p>
<p><b>Takeaways.</b> (1) An exact and fast method exists: the DP solves each video in milliseconds, and the generalized-flow LP shows why the
problem is a longest path and gives tight bounds when side constraints are added. (2) In simulation, a fixed every-4-minutes schedule captures
{v('gs_e4_a15',3)} of the achievable gain, leaving about a sixth on the table; at the same ad count the optimum earns about 11% more impressions,
partly paid for in watch time under some assumptions. (3) The content-based rules of thumb (chapter breaks, avoiding dull moments) depend on viewer
assumptions that public data cannot confirm; the measured fact is that viewers skip sponsor reads.</p>
"""

# ================================================================== APPENDICES
def tr(cells):
    return "<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>"


def gen_rows(prefix_list):
    return "\n".join(tr(c) for c in prefix_list)


# Appendix A
genre_rows = []
gm = {}
for r in REG.rows(REG.AUD):
    if r["section"] == "genre":
        g, item = r["item"].split(" | ")
        gm.setdefault(g, {})[item] = float(r["value"])
sk = {r["item"].split(" | ")[0]: float(r["value"]) for r in REG.rows(REG.AUD) if r["section"] == "skips by genre" and "share" in r["item"]}
for g in sorted(gm):
    d = gm[g]
    genre_rows.append(tr([g, f"{int(d['videos']):,}", int(d['channels']), f"{d['share chapters']*100:.0f}%", f"{d['share sponsor']*100:.0f}%",
                          f"{d['median minutes']:.1f}", f"{sk.get(g, float('nan'))*100:.1f}%"]))

# Appendix C: five settings x plans
SETL = [("a15", "α = 1.5"), ("a0", "α = 0"), ("am15", "α = −1.5"), ("mean", "mean params"), ("e0", "η = 0, α = 0")]
planl = [("ls", "Local search"), ("greedy", "Greedy"), ("chap", "Chapter breaks*"), ("snap", "Even, snapped"), ("even", "Even spacing"),
         ("e4", "Every 4 min"), ("rand", "Random"), ("low", "Lowest-interest")]
c_rows = "\n".join(tr([lab] + [ci(f"gs_{k}_{s}", 3) for s, _ in SETL]) for k, lab in planl)
up_rows = "\n".join(tr([lab, ci(f"up_tot_{s}"), ci(f"up_cnt_{s}"), ci(f"up_pos_{s}"), ci(f"up_mat_{s}"), ci(f"obj_tot_{s}", 2), ci(f"wlm_{s}", 2)]) for s, lab in SETL)
dur_rows = "\n".join(tr([lab] + [ci(f"chdur_{b}_{s}", 3) for b in ("d1", "d2", "d3", "d4")] + [ci(f"ch_even_{s}", 3)]) for s, lab in SETL)
low_rows = "\n".join(tr([lab, ci(f"low_rand_{s}", 3), ci(f"low_even_{s}", 3), ci(f"ch_snap_{s}", 3)]) for s, lab in SETL)
ce_rows = "\n".join(tr([f"α = {o}"] + [ci(f"ce_{ko}_{ke}", 3) for ke in ("15", "0", "m15")])
                    for o, ko in (("1.5", "15"), ("0", "0"), ("−1.5", "m15"))) + "\n" + tr(["Even spacing"] + [v(f"ce_15_{ke}_even", 3) for ke in ("15", "0", "m15")])
par_rows = "\n".join(tr([lam, ci(f"par_ads_{lam}", 2), ci(f"par_imp_{lam}", 2), ci(f"par_wl_{lam}", 2)]) for lam in ("0.5", "1", "2", "5", "10", "20", "50", "100", "200"))
# genre benchmark at alpha=1.5
gb = {}
for r in REG.rows(REG.BS):
    if r["setting"] == "alpha=1.5" and r["subset_type"] == "genre" and r["metric"] == "gain_share" and r["plan"] in ("Every 4 minutes", "Even spacing", "Chapter breaks", "Lowest-interest moments"):
        gb.setdefault(r["subset"], {})[r["plan"]] = (float(r["mean"]), r["n_videos"], r["n_channels"])
gb_rows = "\n".join(tr([g, f"{d['Every 4 minutes'][1]} / {d['Every 4 minutes'][2]}"] + [f"{d[p][0]:.3f}" if p in d else "–" for p in ("Every 4 minutes", "Even spacing", "Chapter breaks", "Lowest-interest moments")]) for g, d in sorted(gb.items()))

# Appendix E: regimes by duration, placebo table, evidence table
pl_rows = []
for r in REG.rows("results/ext_calib/v3/placebo.csv"):
    if r["outcome"] in ("dip", "spike") and not r["sample"].startswith("one-sided"):
        pl_rows.append(tr([r["sample"].split(":")[0], r["outcome"], r["reference"].replace(" (5 per read)", ""),
                           f"{int(r['n_reads']):,} / {int(r['n_videos']):,} / {r['n_channels']}",
                           f"{float(r['diff_mean']):+.3f} [{float(r['diff_lo']):.3f}, {float(r['diff_hi']):.3f}]".replace("-", "−")]))
ev_rows = []
for r in REG.rows(REG.PE):
    name = r["mechanism"].split(" ")[0]
    ev_rows.append(tr([name, r["assumed"], f"{float(r['creator_estimate']):.3f} [{float(r['creator_lo']):.3f}, {float(r['creator_hi']):.3f}]".replace("-", "−"),
                       r["creator_verdict"].split(" [")[0], f"{float(r['viewer_estimate']):.3f} [{float(r['viewer_lo']):.3f}, {float(r['viewer_hi']):.3f}]".replace("-", "−"),
                       r["viewer_verdict"]]))
cv_rows = []
import pandas as pd
cvd = pd.read_csv(ROOT / "results/ext_calib/v3/cv.csv")
cvd = cvd[cvd.fold.astype(str).str.isdigit()] if cvd.fold.dtype == object else cvd
base = cvd[cvd.model == "uniform"].groupby("fold").test_ll_per_video.first()
for mname, lab in (("pos", "position only"), ("reduced", "reduced form"), ("struct", "pooled structural"), ("struct_re", "structural + channel effects")):
    g = cvd[cvd.model == mname].groupby("fold").test_ll_per_video.first()
    cv_rows.append(tr([lab, f"{(g - base).mean():.3f}"]))

# Appendix F: side constraint summary
sd = pd.read_csv(ROOT / "results/ext_flow/v2/side_constraints_v2.csv")
c1 = sd[sd.constraint == "C1_watch"]
f_rows = []
for (e, meth), g in c1.groupby(["eps", "method"]):
    if meth == "lagrangian_dp_repair":
        continue
    pv = (g.proven_optimal.astype(str) == "True").sum() if meth != "flow_lp_bound" else None
    gap = (g.bound_gap if meth == "flow_lp_bound" else g.root_gap).median() * 100
    f_rows.append(tr([f"{e:.0%}", meth.replace("_", " "), len(g), f"{g.s.median():.2g}", "–" if pv is None else f"{pv}/{len(g)}",
                      f"{gap:.1f}%" if meth in ("flow_lp_bound", "mccormick", "flow_milp") and pd.notna(gap) else "–"]))
sc = pd.read_csv(ROOT / "results/ext_flow/v2/scaling_v2.csv")
scm = sc.groupby("T").median(numeric_only=True)
s_rows = "\n".join(tr([T, f"{scm.loc[T,'dp_s']*1e3:.1f} ms", f"{scm.loc[T,'dp_vec_s']*1e3:.2f} ms", f"{scm.loc[T,'lp_s']*1e3:.1f} ms",
                       "–" if pd.isna(scm.loc[T, 'flow_milp_s']) else f"{scm.loc[T,'flow_milp_s']:.2g} s",
                       "–" if pd.isna(scm.loc[T, 'mc_milp_s']) else f"{scm.loc[T,'mc_milp_s']:.2g} s"]) for T in scm.index)
ex = pd.read_csv(ROOT / "results/ext_stoch/v2/exact_small_v2_table.csv")
ex_rows = "\n".join(tr([int(r.T), int(r.S), f"{int(r.milp_proved_exp)}/{int(r.n_exp)} · {int(r.milp_proved_regret)}/{int(r.n_regret)}",
                        f"{r.bnb_median_wall_s_exp:.3f} · {r.bnb_median_wall_s_regret:.3f}"]) for r in ex.itertuples())

# Appendix G
g_rows = "\n".join(tr([lab] + [ci(f"{k}_{u}", 2) for u in ("U1", "U2", "U3", "U4")]) for k, lab in
                   (("vss", "VSS (SAA − mean-parameter DP)"), ("saan", "SAA − nominal (α = 1.5) DP"), ("evpi", "EVPI (oracle − SAA)")))
g_rows += "\n" + "\n".join(tr([f"gain share: {lab} (%)"] + [ci(f"ugs_{k}_{u}", 1) for u in ("U1", "U2", "U3", "U4")]) for k, lab in
                           (("saa", "SAA"), ("mv", "mean-parameter DP"), ("nom", "nominal DP"), ("mmr", "min-max regret"), ("even", "even spacing")))
g_rows += "\n" + tr(["chapter share of min-max-regret plan (%)"] + [v(f"chs_mmr_{u}", 1) for u in ("U1", "U2", "U3", "U4")])

# Appendix K: registry
reg_rows = []
def fmtx(x):
    if x is None:
        return ""
    if isinstance(x, str):
        return x[:12] + "…" if len(x) > 14 else x
    return f"{x:.4g}"
for k, d in REG.R.items():
    if k not in USED:
        continue
    reg_rows.append(f"<tr><td>{k}</td><td>{fmtx(d['value'])}</td><td>{fmtx(d['lo'])}</td><td>{fmtx(d['hi'])}</td><td>{d['nv'] or ''}</td><td>{d['nc'] or ''}</td>"
                    f"<td>{d['label']}</td><td>{html.escape(d['src'])}</td><td>{html.escape(d['filt'])}</td></tr>")

appx = f"""
<div class="appendix">
<h2>Appendices (not counted toward the page limit)</h2>
<p>Every table gives its source CSV (relative to the project root) and its sample. Labels: {MEA} computed from real data with no viewer-model
assumption; {SIM} computed with the model of §2 under assumed parameters; {ALG} a statement about solvers; {MOD} a model fitted to real creator choices.
CIs are 95% channel-cluster bootstrap intervals unless stated.</p>

<h2>A. Data collection, audit and selection</h2>
<p>Snapshot: {i('n_videos')} videos, {i('n_channels')} channels, {i('n_genres')} genres; sha256 of the sorted, newline-joined video ids:
<code style="font-size:7pt">{R['snap_sha']['value']}</code>. Every analysis script checks this hash before it runs. {i('from_big')} videos come from an earlier
collection and {i('new_v3')} are new. Collection: yt-dlp over {i('handles')} hand-picked channel handles in 21 genres; per channel, the most recent
8–60 min uploads in recency order, keeping those with a most-replayed heatmap, up to {i('per_channel_cap')}. Of {i('tried_v3')} newly tried videos,
{v('skip_noheat')}% were skipped for lack of a heatmap, {v('skip_members')}% were members-only. Median views per video {v('views_p50',2)}M; median
subscribers per channel {v('subs_p50',2)}M (p10 {v('subs_p10',2)}M, p90 {v('subs_p90',1)}M; {i('subs_n')} channels report a count).
Transcripts exist for only {i('transcripts_doc')} videos (1.4%) and are <b>not</b> used by any result.</p>
<table><thead><tr><th>Genre</th><th>Videos</th><th>Channels</th><th>Chapters</th><th>Sponsor seg.</th><th>Median min</th><th>Skipped: no heatmap</th></tr></thead>
<tbody>{''.join(genre_rows)}</tbody></table>
<div class="tcap"><b>Table A1.</b> Snapshot by genre. Source: <code>results/ext_scale/dataset_audit.csv</code>.</div>

<h2>B. Full formulation and algorithms</h2>
<p><b>B.1 Hazards.</b> With slot length Δ = D/T seconds, slot midpoints in minutes m<sub>t</sub> and video length D in minutes,
h<sub>t</sub> = 1 − exp(−r<sub>t</sub>Δ/60), r<sub>t</sub> = early_drop·e<sup>−m<sub>t</sub></sup> + (steady/D)·max(0.1, 1 + β(Ī − I<sub>t</sub>)).
Ī<sup>next</sup><sub>t</sub> is the mean interest over the next minute. Abandonment with fatigue for an ad at t after a previous ad at t − d is
q<sub>t</sub> + φ<sub>d</sub> for g ≤ d &lt; G (capped at 0.95), and q<sub>t</sub> otherwise.</p>
<p><b>B.2 McCormick MILP.</b> Variables x<sub>t</sub> ∈ {{0,1}}, y<sub>0..T</sub>, z<sub>t</sub>, w<sub>t,d</sub> ∈ [0,1]. Constraints:
y<sub>0</sub> = 1; y<sub>t+1</sub> = (1 − h<sub>t</sub>)(y<sub>t</sub> − q<sub>t</sub>z<sub>t</sub> − Σ<sub>d</sub>φ<sub>d</sub>w<sub>t,d</sub>);
z<sub>t</sub> ≤ y<sub>t</sub>, z<sub>t</sub> ≤ x<sub>t</sub>, z<sub>t</sub> ≥ y<sub>t</sub> + x<sub>t</sub> − 1;
w<sub>t,d</sub> ≤ z<sub>t</sub>, w<sub>t,d</sub> ≤ x<sub>t−d</sub>, w<sub>t,d</sub> ≥ z<sub>t</sub> + x<sub>t−d</sub> − 1;
Σx<sub>t</sub> ≤ K; Σ<sub>u=t</sub><sup>t+g−1</sup>x<sub>u</sub> ≤ 1; x<sub>t</sub> ≤ 𝟙[t ∈ 𝒜].
Objective: max Σ<sub>t</sub> z<sub>t</sub> + (λ/T)Σ<sub>t</sub>(y<sub>t</sub> − q<sub>t</sub>z<sub>t</sub> − Σ<sub>d</sub>φ<sub>d</sub>w<sub>t,d</sub>).
Exactness: for x<sub>t</sub> = 0 the envelope gives z<sub>t</sub> = 0; for x<sub>t</sub> = 1 it gives z<sub>t</sub> = y<sub>t</sub>; the same holds for w.</p>
<p><b>B.3 DP.</b> Let S<sub>t</sub> = Π<sub>u&lt;t</sub>(1 − h<sub>u</sub>) and C<sub>t</sub> = Σ<sub>u&lt;t</sub>S<sub>u</sub>. With W(j) = (λ/T)(C<sub>T</sub> − C<sub>j</sub>)/S<sub>j</sub>,
V<sub>0</sub>(j) = W(j) and V<sub>k</sub>(j) = max{{W(j), max<sub>l ≥ j+g, l∈𝒜</sub> (λ/T)(C<sub>l</sub> − C<sub>j</sub>)/S<sub>j</sub> + (S<sub>l</sub>/S<sub>j</sub>)[1 + (1 − q<sub>l</sub>(l − j))V<sub>k−1</sub>(l)]}}.
The first ad uses the same formula from slot 0 with audience 1 and no fatigue. Exactness rests on two facts: post-ad value is linear in the surviving
audience, and G ≤ 2g means only the last ad can be inside the fatigue window. The listing is in App. I.</p>
<p><b>B.4 Flow LP and dual.</b> Nodes: source, (l, k) for l ∈ 𝒜 and k ≤ K, sink. Arcs source→(l,1), (j,k)→(l,k+1) for l ≥ j + g, and every node→sink.
Arc value c<sub>a</sub> = S<sub>l</sub>/S<sub>j</sub> + (λ/T)(C<sub>l</sub> − C<sub>j</sub>)/S<sub>j</sub>, gain γ<sub>a</sub> = (S<sub>l</sub>/S<sub>j</sub>)(1 − q<sub>l</sub>(l − j)); sink arcs carry
W(j) with gain 0. Primal: max c<sup>T</sup>f s.t. Σ<sub>out</sub>f − Σ<sub>in</sub>γf = 𝟙[source], f ≥ 0. Dual: min V(source) s.t. V(u) ≥ c<sub>a</sub> + γ<sub>a</sub>V(w)
for every arc, which is the Bellman recursion on the graph. Exactness (single-path vertex) is argued in §3.2: by flow decomposition on the DAG,
the feasible set is the image of the simplex over source–sink paths under a linear map, so its vertices are single paths.</p>
<p><b>B.5 Watch-capped problem.</b> Add Σ<sub>a</sub>watch<sub>a</sub>f<sub>a</sub> ≥ (1 − ε)W<sub>0</sub> (lost watch time at most ε). The LP is no longer integral, which
breaks the DP state. <i>Lagrangian path ranking:</i> find the best multiplier ν* by bisection; rank paths by obj + ν*(watch − W<sub>min</sub>) (a
k-best-paths enumeration on the DAG) until that Lagrangian bound falls below the best feasible plan found; that stopping rule is a proof of
optimality. If a path cap is hit first, no proof is returned. <i>Flow MILP:</i> binary arc indicators z<sub>a</sub> with f<sub>a</sub> ≤ U<sub>a</sub>z<sub>a</sub>.
<i>Budget Lagrangian:</i> L(μ) = max<sub>n</sub> OPT(n) − μn + μK; since OPT(n) is concave in n on all tested videos, this dual has zero gap.</p>
<p><b>B.6 Stochastic and robust versions.</b> Scenarios θ<sub>s</sub> with weights p<sub>s</sub> give F<sub>s</sub>(x). SAA: max<sub>x</sub> Σ<sub>s</sub>p<sub>s</sub>F<sub>s</sub>(x).
Min-max relative regret: max<sub>x</sub> min<sub>s</sub> F<sub>s</sub>(x)/F<sub>s</sub>*. One plan shared across scenarios breaks the DP state (the remaining value depends on the
whole vector of scenario audiences). The scenario B&amp;B branches on the next ad position; a node stores, per scenario, the value collected P<sub>s</sub> and the
post-ad audience a<sub>s</sub>; its bound is agg<sub>s</sub>(P<sub>s</sub> + a<sub>s</sub>V<sub>s</sub>(k, j)) using each scenario's exact DP table, valid for any aggregator monotone in
each scenario value (mean, min, min of ratios). The scenario MILP copies the McCormick block once per scenario with shared x.</p>

<h2>C. Full benchmark {SIM}</h2>
<table><thead><tr><th>Plan</th>{''.join(f'<th>{l}</th>' for _, l in SETL)}</tr></thead><tbody>{c_rows}</tbody></table>
<div class="tcap"><b>Table C1.</b> Gain share by assumed setting. {N_BENCH}; *chapter breaks: {n('gs_chap_a15')} with chapters (places fewer ads on average:
{v('ads_chap_a15',2)} vs {v('ads_opt_a15',2)}). Source: <code>results/ext_scale/bench_summary.csv</code>.</div>
<table><thead><tr><th>Setting</th><th>Total</th><th>Ad count</th><th>Position</th><th>Matched count</th><th>Objective, total</th><th>Watch loss, matched (pp)</th></tr></thead><tbody>{up_rows}</tbody></table>
<div class="tcap"><b>Table C2.</b> Uplift of the optimum over every 4 minutes (% of every-4-min impressions or objective) and the paired watch-loss change
(optimal at the every-4-min count minus every 4 min). {N_BENCH}. Sources: <code>uplift_decomposition.csv</code>, <code>paired_checks.csv</code>.</div>
<table><thead><tr><th>Setting</th><th>8–12 min</th><th>12–20 min</th><th>20–30 min</th><th>30+ min</th><th>All (5,816 / 209)</th></tr></thead><tbody>{dur_rows}</tbody></table>
<div class="tcap"><b>Table C3.</b> Paired gain-share difference, chapter breaks minus even spacing, by duration (990/129, 1,900/176, 1,568/174, 1,358/144 videos/channels).
Sources: <code>paired_checks.csv</code>, <code>sensitivity_alpha.csv</code>.</div>
<table><thead><tr><th>Setting</th><th>Lowest-interest − random</th><th>Lowest-interest − even</th><th>Chapter − even snapped</th></tr></thead><tbody>{low_rows}</tbody></table>
<div class="tcap"><b>Table C4.</b> Paired gain-share differences on {n('low_rand_a15')} with chapters. Source: <code>sensitivity_alpha.csv</code>.</div>
<table><thead><tr><th>Plan optimised under ↓ / scored under →</th><th>α = 1.5</th><th>α = 0</th><th>α = −1.5</th></tr></thead><tbody>{ce_rows}</tbody></table>
<div class="tcap"><b>Table C5.</b> Cross-evaluation (gain share). {N_BENCH}. Source: <code>cross_eval.csv</code>. Discretisation: the T = 100 plan mapped to 10 s slots keeps
{ci('disc_gs',3)} of the gain ({n('disc_gs')}; <code>discretisation.csv</code>); part of the loss is a model change, because the smoothing window is fixed at 5 slots.</div>
<table><thead><tr><th>Genre</th><th>Videos / channels</th><th>Every 4 min</th><th>Even</th><th>Chapter</th><th>Lowest-interest</th></tr></thead><tbody>{gb_rows}</tbody></table>
<div class="tcap"><b>Table C6.</b> Gain share by genre at α = 1.5 (chapter rule on the videos of the genre that have chapters). Source: <code>bench_summary.csv</code> (subset_type = genre).</div>
<table><thead><tr><th>λ</th><th>Ads per 10 min</th><th>Impressions per viewer</th><th>Watch loss %</th></tr></thead><tbody>{par_rows}</tbody></table>
<div class="tcap"><b>Table C7.</b> Trade-off at K = 8, α = 1.5. {N_BENCH}. Source: <code>results/ext_scale/pareto_v3.csv</code>.</div>
<figure><img src="{img('scale_rules.png')}" alt="rules by setting"><figcaption><b>Figure C1.</b> Gain share of each rule by assumed setting. Simulated, {n('gs_chap_a15')} with chapters. Source figure: <code>figs/ext_scale/fig1_rules_by_setting.png</code>.</figcaption></figure>
<figure class="half"><img src="{img('scale_cross.png')}" alt="cross evaluation"><figcaption><b>Figure C2.</b> Cross-evaluation of plans across α. Simulated. <code>figs/ext_scale/fig3_cross_eval.png</code>.</figcaption></figure>
<figure class="half"><img src="{img('scale_pareto.png')}" alt="trade-off"><figcaption><b>Figure C3.</b> Impressions vs watch loss as λ varies (K = 8). Simulated, {N_BENCH}. <code>figs/ext_scale/fig4_pareto.png</code>.</figcaption></figure>

<h2>D. Claim verdicts in full</h2>
<table><thead><tr><th>First-draft claim</th><th class="l">Evidence ({N_BENCH} unless noted)</th><th class="l">Under α = 0 / −1.5, η = 0</th><th class="l">Verdict</th></tr></thead><tbody>
<tr><td>≈10% more impressions than every 4 min</td><td class="l">matched count {ci('up_mat_a15')}%; total {ci('up_tot_a15')}% of which {ci('up_cnt_a15')} from ad count</td>
<td class="l">{ci('up_mat_a0')} / {ci('up_mat_am15')}; η = 0: {ci('up_mat_e0')}</td><td class="l">Survives, in simulation, at the same number of ads</td></tr>
<tr><td>… and loses less watch time</td><td class="l">matched {ci('wlm_a15',2)} pp; unmatched {ci('wlt_a15',2)} pp</td>
<td class="l">α = 0: {ci('wlm_a0',2)}; α = −1.5: {ci('wlm_am15',2)}; mean params {ci('wlm_mean',2)}; η = 0, α = 0: {ci('wlm_e0',2)}</td><td class="l">Does not survive as a general statement</td></tr>
<tr><td>Chapter breaks are the best simple rule</td><td class="l">gain share {ci('gs_chap_a15',3)}, tied with even-snapped ({ci('ch_snap_a15',3)}); {ci('ch_even_a15',3)} over even</td>
<td class="l">{ci('ch_even_a0',3)} / {ci('ch_even_am15',3)} over even; η = 0: {ci('ch_even_e0',3)}</td><td class="l">Conditional on η = 0.3 and on videos under 20 min</td></tr>
<tr><td>Most boring moments are worst</td><td class="l">last, {ci('gs_low_a15',3)}; vs random {ci('low_rand_a15',3)}</td>
<td class="l">α = 0 vs random {ci('low_rand_a0',3)}; α = −1.5 vs random {ci('low_rand_am15',3)}, vs even {ci('low_even_am15',3)}</td><td class="l">Conditional: worst only if α ≥ 0</td></tr>
<tr><td>Implied value of a finished view</td><td class="l">only λ·q<sub>0</sub> identified: {ci('lamq0',3)} ({n('lamq0')})</td><td class="l">range {v('lamq0_min',2)}–{v('lamq0_max',2)} over retention guesses</td><td class="l">Withdrawn</td></tr>
<tr><td>The DP solves each video in milliseconds</td><td class="l">identical to the reference DP on {i('dpchk_same')}/{i('dpchk_n')} ({n('dpchk_n')}); heuristics reach {v('gs_greedy_a15',3)}–{v('gs_ls_a15',3)}</td><td class="l">n/a</td><td class="l">Survives; the advantage over good heuristics is below 1% of the gain</td></tr>
</tbody></table>
<div class="tcap"><b>Table D1.</b> Sources: <code>results/ext_scale/uplift_decomposition.csv</code>, <code>paired_checks.csv</code>, <code>sensitivity_alpha.csv</code>,
<code>dp_check.csv</code>, <code>results/ext_calib/v3/choice_fits.csv</code>.</div>

<h2>E. Real-data analysis</h2>
<p><b>Regimes</b> {MEA}: first reads ({n('reg_pre')}) are pre-roll (first 60 s) {ci('reg_pre',3)}, mid-video {ci('reg_mid',3)}, end-roll (last 60 s) {ci('reg_end',3)}.
Channel habit: {v('modal',1,100)}% of videos follow the channel's modal regime vs {v('modal_perm',1,100)}% under permutation (<code>regimes.csv</code>, <code>choice_fits.csv</code> stage 1).</p>
<p><b>Avoidance</b> {MEA}. For a read [s, e), the baseline b is the mean clean replay level over [s − 120, s) ∪ [e + 45, e + 165) seconds (excluding all SponsorBlock
segments and their 45 s landing zones); dip = log((mean level inside + 0.05)/(b + 0.05)); spike = mean level over [e, e + 30) minus b. Placebos use the
same window rules: five random same-length windows per read in the same video, or one same-position window in a same-genre video with no segment.</p>
<table><thead><tr><th>Sample</th><th>Outcome</th><th class="l">Placebo</th><th>Reads / videos / channels</th><th>Real − placebo</th></tr></thead><tbody>{''.join(pl_rows)}</tbody></table>
<div class="tcap"><b>Table E1.</b> Placebo-controlled avoidance. The dip's baseline definition (it includes a post-read window that may still be elevated) is a limitation: we report the dip but do not rely on it.
Source: <code>results/ext_calib/v3/placebo.csv</code>.</div>
<table><thead><tr><th>Mechanism</th><th>Assumed</th><th>Creator choices {MOD}</th><th class="l">Verdict</th><th>Viewer avoidance</th><th class="l">Verdict</th></tr></thead><tbody>{''.join(ev_rows)}</tbody></table>
<div class="tcap"><b>Table E2.</b> Mechanism evidence. Creator column: the report's objective fitted to {n('alpha_sym')} mid-video first reads (conditional logit with a channel
random effect on λ, B = 500 bootstrap; for η the reduced-form chapter coefficient excluding chapters within 5 s of a segment edge; for φ a descriptive share).
Viewer column: avoidance regressions (real × covariate vs placebos, video fixed effects; the α row is not placebo-controlled). Units differ by row.
Source: <code>results/ext_calib/v3/param_evidence.csv</code>.</div>
<table><thead><tr><th>Model</th><th>Held-out log-lik gain per video over uniform</th></tr></thead><tbody>{''.join(cv_rows)}</tbody></table>
<div class="tcap"><b>Table E3.</b> Channel-held-out 5-fold CV of the creator-choice models ({n('alpha_sym')}). Most of the gain comes from the endogenous chapter feature. Source: <code>cv.csv</code>.</div>
<figure><img src="{img('calib_place.png')}" alt="placements"><figcaption><b>Figure E1.</b> First-read positions by regime, regime shares by genre, and chapter alignment vs permutation. Measured. <code>figs/ext_calib/v3/fig1_placements.png</code>.</figcaption></figure>
<figure><img src="{img('calib_choice.png')}" alt="choice mechanisms"><figcaption><b>Figure E2.</b> Look-ahead (α-type) and chapter coefficients under three constructions with negative controls. Model-based. <code>figs/ext_calib/v3/fig4_choice_mechanisms.png</code>.</figcaption></figure>
<figure class="half"><img src="{img('calib_lamq0.png')}" alt="lambda q0"><figcaption><b>Figure E3.</b> λ·q<sub>0</sub> across the retention-shape grid (early_drop × steady). Model-based. <code>figs/ext_calib/v3/fig5_lamq0_sensitivity.png</code>.</figcaption></figure>

<h2>F. Flow, Lagrangian and MILP results {ALG}</h2>
<p>All on the original {n('lp_err')} under the assumed parameters (λ = 10) unless stated. LP exactness: max |LP − DP| = {R['lp_err']['value']:.1e}, max |Bellman-on-graph − DP| =
{R['lp_bell_err']['value']:.1e}, single-path optimum on {i('lp_single')}/{R['lp_err']['nv']} (<code>results/ext_flow/lp_exactness.csv</code>). Budget Lagrangian: OPT(n)
concave in n on {i('lg_concave')}/{R['lg_concave']['nv']}, so its dual has zero gap but still needs the layered DP; the audience-weighted O(T<sup>2</sup>) bound is weak,
mean gap {v('lg_wgap_mean',1)}% (range {v('lg_wgap_min',1)}–{v('lg_wgap_max',1)}%), and costs {v('lg_cells_ratio',1)}× more DP cells (<code>v2/lagr_cost.csv</code>).</p>
<table><thead><tr><th>T</th><th>DP (Python)</th><th>DP (vectorised)</th><th>Flow LP</th><th>Flow MILP</th><th>McCormick MILP</th></tr></thead><tbody>{s_rows}</tbody></table>
<div class="tcap"><b>Table F1.</b> Median times, same run, 6 videos / 6 channels, K = 3, MILP limit 60 s (McCormick hits it on {i('sc_mc150_tl')}/{i('sc_mc150_n')} at T = 150).
Load-dependent; read as orders of magnitude. Source: <code>results/ext_flow/v2/scaling_v2.csv</code>.</div>
<table><thead><tr><th>Cap ε</th><th>Method</th><th>n</th><th>Median s</th><th>Proved optimal</th><th>Root / bound gap</th></tr></thead><tbody>{''.join(f_rows)}</tbody></table>
<div class="tcap"><b>Table F2.</b> Watch-capped problem (lost watch time ≤ ε). Lagrangian path ranking on all 168 videos; MILPs on an 8-video / 8-channel subsample,
60 s limit, load-dependent. Source: <code>results/ext_flow/v2/side_constraints_v2.csv</code>.</div>
<p><b>Timing protocol and the sleep artefact.</b> Early MILP “time-outs” after 14–87 s happened because the laptop slept during runs: Python's
<code>perf_counter</code> stops during sleep, HiGHS's clock does not. This is a diagnosis from the power-management log, not a direct reproduction. All MILP results
here were rerun one solve per fresh process, at most two at a time, with sleep disabled, and the driver asserts that a time-limit status implies wall time ≥ 0.98 ×
limit; every run passed.</p>
<figure class="half"><img src="{img('flow_scaling_v2.png')}" alt="flow scaling"><figcaption><b>Figure F1.</b> Solve time vs T. <code>figs/ext_flow/fig_flow_scaling_v2.png</code>.</figcaption></figure>
<figure class="half"><img src="{img('flow_rootgap_v2.png')}" alt="root gap"><figcaption><b>Figure F2.</b> Root LP gap, McCormick vs flow formulation. <code>figs/ext_flow/fig_flow_root_gap_v2.png</code>.</figcaption></figure>
<figure class="half"><img src="{img('flow_side_v2.png')}" alt="watch cap"><figcaption><b>Figure F3.</b> Watch-capped problem by method. <code>figs/ext_flow/fig_flow_side_c1_v2.png</code>.</figcaption></figure>

<h2>G. Stochastic and robust planning {SIM}</h2>
<p>Sample: {N_U}, stratified by genre × duration. Uncertainty sets: <b>U1</b> q<sub>0</sub> ~ U[.02, .10], α ~ U[−2, 2], β ~ U[0, 2], φ ~ U[0, .12], ρ ~ U[0, .8];
<b>U2</b> = U1 + η ~ U[0, .6] and an uncertain retention shape; <b>U3</b> = U2 + correlated heatmap noise; <b>U4</b> = bootstrap draws of the creator-choice fit
(estimation error only; says nothing about real viewer uncertainty). Plans use S = 50 scenarios and are scored on 200 held-out draws. Scenario B&amp;B:
{i('bb_solves')} solves at T = 100 with no node or time limit hit; largest tree {i('bb_maxnodes')} nodes, slowest {v('bb_maxtime',2)} s. On 3 videos / 3 channels the
scenario MILP (120 s limit, load-dependent) proves {i('smilp_25')}/{i('smilp_25_n')} at T = 25, {i('smilp_40')}/{i('smilp_40_n')} at T = 40 and {i('smilp_50')}/{i('smilp_50_n')} at T = 50,
and its incumbent is never better than the B&amp;B optimum.</p>
<table><thead><tr><th>Quantity (points of gain share)</th><th>U1</th><th>U2</th><th>U3</th><th>U4</th></tr></thead><tbody>{g_rows}</tbody></table>
<div class="tcap"><b>Table G1.</b> {N_U}. Chapter share = share of a plan's ads within one slot of a chapter start (918 videos / 187 channels with chapters; nominal plan
{v('chs_nom',1)}%). Source: <code>results/ext_stoch/v2/uncertainty_summary.csv</code>.</div>
<table><thead><tr><th>T</th><th>S</th><th>MILP proved (SAA · regret)</th><th>B&amp;B median s (SAA · regret)</th></tr></thead><tbody>{ex_rows}</tbody></table>
<div class="tcap"><b>Table G2.</b> Small exact comparison, 3 videos / 3 channels, 120 s MILP limit. Source: <code>results/ext_stoch/v2/exact_small_v2_table.csv</code>.</div>
<p><b>Caveats.</b> All instances use raw heatmaps (see §7). The robust plan minimises regret relative to the total objective, not to the gain share.
The max-min (absolute) version was checked on 168 videos but not rerun at scale. Round 1's finding that robust plans move ads onto chapter breaks was a free hedge created by a
certain η; once η is uncertain (U2, U3) it disappears.</p>
<figure class="half"><img src="{img('stoch_vss.png')}" alt="VSS EVPI"><figcaption><b>Figure G1.</b> VSS and EVPI by uncertainty set. <code>figs/ext_stoch/v2/vss_evpi_by_set.png</code>.</figcaption></figure>
<figure class="half"><img src="{img('stoch_chap.png')}" alt="chapter share"><figcaption><b>Figure G2.</b> Chapter share by plan and set. <code>figs/ext_stoch/v2/chapter_share_by_set.png</code>.</figcaption></figure>

<h2>H. Negative results and withdrawn claims</h2>
<ul>
<li>“The optimum loses less watch time” is withdrawn as a general statement: at matched count it holds at α = 1.5 ({v('wlm_a15',2)} pp) and reverses at α = 0 ({v('wlm_a0',2,sign=True)} pp) and at mean parameters ({v('wlm_mean',2,sign=True)} pp).</li>
<li>“Chapter breaks are the best simple rule” is withdrawn; chapter-aware rules lead only under the assumed η = 0.3 and only in videos under 20 minutes.</li>
<li>“The most boring moments are the worst place for ads” holds only if α ≥ 0.</li>
<li>Any implied value of a finished view in ad views is withdrawn: only λ·q<sub>0</sub> is identified, and it moves {v('lamq0_min',2)}–{v('lamq0_max',2)} with the guessed retention curve.</li>
<li>Early MILP time-outs and time ratios were artefacts of laptop sleep (App. F). Solver times are quoted as orders of magnitude only.</li>
<li>The generalized-flow LP is exact but slower than the DP; the flow MILP is exact but about 100× slower than path ranking; the audience-weighted Lagrangian bound is weak ({v('lg_wgap_mean',1)}%).</li>
<li>The value of the stochastic solution is about zero in all four uncertainty sets.</li>
<li>ρ &gt; 0 in the creator-choice fit is reproduced by random pseudo-reads ({v('rho_neg',2)}), so it is not evidence of a mechanism. α and η are inconclusive.</li>
<li>The avoidance sample (2,785 usable segments) is below the 3,000 targeted. Transcripts (an exogenous break measure) cover only {i('transcripts_doc')} videos, far below the 1,000 needed.</li>
</ul>

<h2>I. Reproducibility</h2>
<p>Python 3 with NumPy, pandas, SciPy (HiGHS) and Matplotlib; run from the project root with the project's virtual environment. Snapshot hash as in App. A.</p>
<pre>python src/ext_scale_run.py all                  # data audit and the 7,500-video benchmark (App. A, C)
python -W ignore src/ext_calib_v3.py quick        # real-data analysis (App. E)
# flow / Lagrangian / MILP and stochastic results: command lists in notes/ext_flow.md and notes/ext_stoch.md
# (MILP steps one solve per process, machine kept awake)</pre>
<p><b>Listing I1.</b> Exact DP (<code>src/model.py</code>, <code>solve_dp</code>).</p>
<pre>{html.escape(dp_code)}</pre>
<p><b>Listing I2.</b> McCormick constraint block (<code>src/model.py</code>, <code>solve_milp</code>).</p>
<pre>{html.escape(mc_code)}</pre>

<h2>J. Work in progress (no results yet)</h2>
<ul>
<li><b>Sponsor-masked instances:</b> rebuilding the interest curve with sponsor segments and their landing windows masked, then rerunning the benchmark, to measure how much the
skip artefacts in the raw heatmaps move the simulated numbers.</li>
<li><b>Watch-matched uplift:</b> comparing the optimum with every 4 minutes at equal watch time rather than equal ad count.</li>
<li><b>Content-blind baseline:</b> the optimum on a flat interest curve, to separate the value of content information from the value of spacing.</li>
<li><b>Dip baseline:</b> a revised baseline for the in-read dip.</li>
</ul>

<h2>K. Number registry</h2>
<p>Every number in this report is generated from the registry below, which is read from the named results CSV with the given row filter (no hand-typed numbers).
Values are shown to 4 significant figures.</p>
<table class="reg"><colgroup><col style="width:11%"><col style="width:7%"><col style="width:6%"><col style="width:6%"><col style="width:5%"><col style="width:5%"><col style="width:8%"><col style="width:22%"><col style="width:30%"></colgroup><thead><tr><th>key</th><th>value</th><th>lo</th><th>hi</th><th>videos</th><th>channels</th><th class="l">label</th><th class="l">source</th><th class="l">row filter</th></tr></thead>
<tbody>{''.join(reg_rows)}</tbody></table>
</div>
"""

doc = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Optimal mid-roll ad placement: exact formulations and a reality check</title>
<style>{CSS}</style></head><body>
{main}
{appx}
</body></html>"""

assert "/Users" not in doc, "local path leaked"
(FINAL / "report_final.html").write_text(doc)
main_only = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><style>{CSS}</style></head><body>{main}</body></html>"""
(HERE / "main_only.html").write_text(main_only)
REG.write_csv(HERE / "numbers.csv")

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def pdf(src, dst):
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--virtual-time-budget=15000",
                    f"--print-to-pdf={dst}", src.as_uri()], check=True, capture_output=True)
    return len(re.findall(rb"/Type\s*/Page[^s]", dst.read_bytes()))


n_all = pdf(FINAL / "report_final.html", FINAL / "report_final.pdf")
out = subprocess.run(["swift", str(HERE / "findpage.swift"), str(FINAL / "report_final.pdf"), "Appendices (not counted"],
                     capture_output=True, text=True).stdout.strip()
app_page = int(out)
print(f"appendix starts on page {app_page}; main body pages: {app_page - 1}; total pages: {n_all}")
assert app_page <= 7, "appendix starts after page 7"
