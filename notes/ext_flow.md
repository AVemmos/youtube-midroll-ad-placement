# flow: generalized-flow formulation, Lagrangian bounds and side constraints (round 1 + round-2 fixes)

Track files: `src/ext_flow.py` (library), `src/ext_flow_run.py` (round-1 experiments), `src/ext_flow_summary.py`,
`src/ext_flow_figs.py` (round 1), plus for round 2 `src/ext_flow_v2.py` (fixes and reruns) and `src/ext_flow_figs_v2.py`
(figures and `summary_v2.md`). The MILP runner is shared with `src/ext_stoch_milp.py`. Results are in `results/ext_flow/`
(round 1) and `results/ext_flow/v2/`; figures are in `figs/ext_flow/*_v2.png`. Nothing in `src/model.py` or
`src/experiments.py` was modified.

**Data.** The 168 videos of `data/videos.jsonl` (14 channels), as in round 1. This track was not moved to v3. Every number is
**simulated under the report's assumed parameters** (`Params()`, λ = 10). These are statements about algorithms, not
about YouTube. Where a number comes from a subsample, its N videos and N channels are given.

## Reproduce

```bash
# run from the repository root
# round 1 inputs (not rerun in round 2): lp_exactness.csv, lagrangian_budget.csv come from
#   .venv/bin/python src/ext_flow_run.py exact && .venv/bin/python src/ext_flow_run.py lagr
# and side_fast.csv from the first, serial half of `ext_flow_run.py side` (its MILP half is superseded below).
# round 2 (about 27 min for the MILPs, 2 at a time; everything else < 2 min)
.venv/bin/python src/ext_flow_v2.py milps    # 110 MILPs, fresh process each, caffeinated -> v2/milp_runs_v2.csv
.venv/bin/python src/ext_flow_v2.py fast     # same-run DP / LP / Bellman timings -> v2/scaling_fast_v2.csv
.venv/bin/python src/ext_flow_v2.py lagr     # -> v2/lagr_cost.csv
.venv/bin/python src/ext_flow_v2.py c2       # -> v2/c2_sensitivity*.csv
.venv/bin/python src/ext_flow_v2.py merge    # -> v2/side_constraints_v2.csv
.venv/bin/python src/ext_flow_figs_v2.py     # -> v2/summary_v2.md, v2/scaling_v2.csv, figs/ext_flow/*_v2.png
```

The round-1 `side` step (the MILP part of `ext_flow_run.py side`) was interrupted in round 1 and is superseded by
`ext_flow_v2.py milps` + `merge`. The round-2 commands were all run end to end twice on 2026-12-13. The second run (06:14-07:20, by the round-2 worker) reproduced every
non-timing output exactly (LP/DP values, C2 sensitivity, cell counts, proofs from ranked paths) and replaced the timing columns; the tables below are
from that second run. Where the two runs differ, both are given, because the difference itself shows how load-sensitive MILP times are.

## 1. Question

The report solves the placement problem with a DP and a McCormick MILP. Is there an LP formulation that is exact (an
integral LP), and does it help with constraints the DP cannot handle directly? Two such constraints are tested:
(C1) a cap on watch-time loss, and (C2) a creator sponsor read placed inside a window.

## 2. Formulation

Layered DAG: a node is "an ad at slot $l$ with $k$ ads used". Arc $a=(j\to l)$ has value
$c_a = S_l/S_j + \lambda\,(\mathrm{cumS}_l-\mathrm{cumS}_j)/(S_j T)$ and gain $\gamma_a = (S_l/S_j)\,(1-q_{jl})$; sink arcs carry the remaining watch time.
The generalized-flow LP is

$$\max \sum_a c_a f_a\quad\text{s.t.}\quad \sum_{a\in\delta^+(v)} f_a-\sum_{a\in\delta^-(v)}\gamma_a f_a = [v=\text{source}],\ f\ge 0 .$$

Its dual is the Bellman recursion $V(v)=\max_{a=(v,w)}\,c_a+\gamma_a V(w)$. C1 adds $\sum_a \mathrm{watch}_a f_a\ge(1-\varepsilon)W_0$.
The flow MILP adds a unit flow $z\in\{0,1\}$ with $f_a\le U_a z_a$. C2 adds layers for "sponsor read done", with abandonment multiplier $m$ at the read.

Lagrangian of the budget: $L(\mu)=\max_n \mathrm{OPT}(n)-\mu n+\mu K$. Audience-weighted variant: relax $\sum_t y_tx_t\le K$, which needs
one $O(T^2)$ unbudgeted DP per $\mu$. C1 exact method: compute $\nu^\*$ by bisection, then rank paths by
$\mathrm{obj}+\nu^\*(\mathrm{watch}-W_{\min})$ until the bound drops below the best feasible value. That stopping rule is a proof of optimality.

## 3. Results

### 3.1 LP exactness (round 1, `results/ext_flow/lp_exactness.csv`; 168 videos, 14 channels, T=100, K=budget)

* max |LP − `solve_dp`| = 3.6e-15; max |LP − evaluate(LP path)| = 8.9e-15. The Bellman recursion on the graph matches `solve_dp` to 3.6e-15.
* The LP's optimal vertex is a single path on 168/168 videos and gives the same plan as `solve_dp` on 168/168. The graph has median 377 nodes and 10,753 arcs.

### 3.2 Scaling with same-run timings (`v2/scaling_v2.csv`; 6 videos, 6 channels, K=3)

Each MILP ran in its own fresh process, at most 2 at a time, under `caffeinate`, with a 60 s limit. All 110 round-2 MILP runs passed the check that a time-out
ran ≥ 0.98 × limit; 22 hit the limit (30 in the first run). Measured sleep during any solve: 0.000 s. 1-min load average at solve start: median 4.5, max 6.0
on 10 cores (first run: median 7.1). DP, LP and Bellman times are the median of 5 repetitions, serial, in one session at load about 6.3 (other workers).

| T | arcs | max abs err LP vs DP | DP (pure Python) s | DP (numpy) s | Bellman on graph s | flow LP s | flow MILP s (time-outs) | McCormick MILP s (time-outs) |
|---|---|---|---|---|---|---|---|---|
| 25 | 447 | 2.7e-15 | 0.0007 | 0.00005 | 0.00016 | 0.0020 | 0.16 (0/6) | 0.15 (0/6) |
| 50 | 1,697 | 3.6e-15 | 0.0025 | 0.00008 | 0.00031 | 0.0047 | 1.23 (0/6) | 0.97 (0/6) |
| 100 | 6,766 | 5.3e-15 | 0.0097 | 0.00017 | 0.00072 | 0.0149 | 1.17 (0/6) | 31.1 (1/6) |
| 150 | 15,026 | 8.9e-15 | 0.0222 | 0.00032 | 0.00132 | 0.0343 | 1.38 (0/6) | 60.0 (6/6) |
| 200 | 26,775 | 3.6e-15 | 0.0401 | 0.00051 | 0.00199 | 0.0638 | 1.99 (0/6) | not run |
| 400 | 106,192 | 1.2e-14 | 0.158 | 0.0020 | 0.0060 | 0.319 | not run | not run |

Same-run ratios at T=100 (median over 6 videos):
* McCormick MILP / flow LP = **2,249×** (range 1,744–3,461×; 1 of 6 McCormick runs is censored at 60 s, so the ratio is a lower bound for that video).
  The first run gave 4,952× (range 2,253–6,385×). Even a same-run ratio moved by a factor of about 2 between two runs under different load,
  so only its order of magnitude (10^3) should be quoted.
  Caveat (verifier): "same-run" here means the same round-2 pass, not the same process or load. The McCormick times come from
  `milp_runs_v2.csv` (fresh processes, load median 4.5) and the flow-LP times from the serial `fast` session (`scaling_fast_v2.csv`, load
  about 6.3). A verifier rerun of `fast` at load 3.6 gave flow LP / numpy DP = 70x, flow LP / pure-Python DP = 1.23x, flow LP / Bellman =
  17.4x, and, against the same saved McCormick times, McCormick / flow LP = 2,823x. Same conclusion: about 10^3 and about 10^2.
* Flow LP / numpy DP = **85×** (first run 72×); flow LP / pure-Python DP = 1.53× (1.26×); flow LP / Bellman on the same graph = 20.7× (16.9×).
* The flow MILP matches the DP on 30/30 runs. McCormick matches it within HiGHS's 1e-4 gap on 17/17 finished runs, and on 16/17 within 1e-6.

The round-1 figure title "~1000× faster than McCormick" mixed runs from different sessions and loads; it is withdrawn. The flow LP is
**slower than the DP at every T**. Its value is that the bound is tight (0% gap, 168/168 integral), not speed.
Round 1's T=200 flow-MILP "time-out" after 6.8 s was the system-sleep artefact explained in `results/ext_stoch/v2/milp_diagnosis.md`.

### 3.3 Lagrangian relaxation of the ad budget (`v2/lagr_cost.csv`; 168 videos, 14 channels)

* **Empirical finding: OPT(n) is concave in n** on 168/168 videos, both for n = 0..8 and for n = 0..n_max. Because of that, the Lagrangian dual
  equals OPT(K) exactly (zero duality gap, relative < 1e-9) on 168/168, and the budget binds on 168/168.
* **No algorithmic saving.** Evaluating this dual needs OPT(n) for every n, which is the layered DP itself.
  Round 1's "speedup" compared pure-Python `solve_dp` (about 100 ms then) with a numpy DP. That is an implementation difference, and it is withdrawn.
  In algorithmic cost (DP cell updates, i.e. candidate transitions j→l evaluated), the layered DP for K costs a median of 20,118 cells.
  The audience-weighted Lagrangian bound, which needs 66 unbudgeted $O(T^2)$ DPs, costs 270,468 cells: **13.4× more** (range 8.4–33.5×).
  In the same numpy implementation, the layered DP for K takes 0.25 ms and one unbudgeted DP for one μ takes 0.60 ms (second run; first run 0.28 and 0.79 ms).
* **Negative result: the audience-weighted bound is loose.** Its relative gap is mean 9.4%, median 9.0%, range 4.3–21.5%.

### 3.4 C1: watch-time cap, T=100, K=budget (`v2/side_constraints_v2.csv`)

All 168 videos × ε ∈ {3%, 5%, 8%} for the fast methods; the MILPs ran on a subsample of 8 videos (8 channels) × 3 ε.
**"Proven optimal" now requires a proof**: a ranked-path stopping certificate, or MILP status 0 (HiGHS relative gap ≤ 1e-4)
from a correctly timed run. A reference optimum exists for 486 of 504 instances, all from ranked-path proofs. The other 18
(path cap reached, outside the MILP subsample) have **no proof** and are not counted as optimal.

| ε | binding | method | n | median s | max s | proven optimal | equals reference | median gap |
|---|---|---|---|---|---|---|---|---|
| 3% | 164/168 | flow LP bound | 168 | 0.130 | 1.50 | – | – | 1.02% (bound) |
| 3% | | Lagrangian DP + repair | 168 | 0.059 | 0.27 | 4/168 | 28/167 | 2.07% (dual − primal) |
| 3% | | **Lagrangian + path ranking** | 168 | 0.151 | 4.03 | **167/168** | 167/167 | – |
| 3% | | flow MILP | 8 | 15.4 | 30.3 | 8/8 | 7/8 | 1.48% (root) |
| 3% | | McCormick MILP | 8 | 4.0 | 19.0 | 8/8 | 8/8 | 28.1% (root) |
| 5% | 142/168 | flow LP bound | 168 | 0.124 | 1.33 | – | – | 0.31% |
| 5% | | Lagrangian DP + repair | 168 | 0.058 | 0.34 | 26/168 | 56/163 | 0.63% |
| 5% | | **Lagrangian + path ranking** | 168 | 0.127 | 4.25 | **163/168** | 163/163 | – |
| 5% | | flow MILP | 8 | 12.9 | 42.1 | 8/8 | 8/8 | 0.25% (root) |
| 5% | | McCormick MILP | 8 | 32.3 | 60.0 | 7/8 | 8/8 | 29.9% (root) |
| 8% | 83/168 | flow LP bound | 168 | 0.099 | 0.99 | – | – | 0.00% |
| 8% | | Lagrangian DP + repair | 168 | 0.009 | 0.20 | 85/168 | 104/156 | 0.00% |
| 8% | | **Lagrangian + path ranking** | 168 | 0.055 | 5.61 | **156/168** | 156/156 | – |
| 8% | | flow MILP | 8 | 14.1 | 57.3 | 8/8 | 8/8 | 0.04% (root) |
| 8% | | McCormick MILP | 8 | 60.0 | 60.0 | 0/8 | 2/8 | 37.3% (root) |

On the MILP subsample (8 videos × 3 ε = 24):

| method | median s | proven optimal | equals reference | time-outs |
|---|---|---|---|---|
| Lagrangian + path ranking | 0.14 | 24/24 | 24/24 | – |
| flow MILP | 14.7 | 24/24 | 23/24 | 0 |
| McCormick MILP | 32.3 | 15/24 | 18/24 | 9 |
| Lagrangian DP + repair | 0.07 | 2/24 | 8/24 | – |

The one flow-MILP run with status 0 that does not equal the reference (VTLnDqjfRZQ, ε = 3%) is within its 2e-5 MIP gap.
First run, at higher load: flow MILP median 28.2 s, 20/24 proved, 4 time-outs; McCormick median 59.6 s, 12/24 proved, 12 time-outs.

Findings:
* **Lagrangian + ranked paths is the practical exact method.** It gives a proof on 486/504 instances in a median of 0.06–0.15 s.
* **The flow MILP is not the practical route.** It is about 105× slower than path ranking on the subsample (median 14.7 s vs 0.14 s; first run about 200×, with 4 of 24 time-outs).
  In the second run it proved all 24, so it is exact but slow, not failing.
  The binary-arc linking $f\le Uz$ adds nothing at the root: the flow-MILP root LP equals the plain flow LP with the watch row
  (max relative difference 6.6e-16 on 24 instances). All of its strength comes from the flow LP, and the rest is branching on about 2 × 10k arc variables.
* **Correction to round 1:** with honest timing, the flow MILP *beats* McCormick on C1 (24/24 vs 15/24 proved, median 15 vs 32 s; first run 20/24 vs 12/24).
  Its root gap is also far smaller (0.04–1.5% vs 28–37%). On the unconstrained problem at T = 25 and 50, McCormick is still slightly faster (above).
* The round-1 success criterion "flow-MILP clearly beats McCormick" is met on C1 only in this corrected, narrower sense. Neither MILP is competitive with path ranking.

### 3.5 C2: sponsor read in a window. A **formulation demo**; its numbers have no empirical meaning

The abandonment multiplier at a sponsor read, the value of sponsor reach (counted like one ad impression) and the window are all
**arbitrary choices**. The point is that the flow graph absorbs this joint decision exactly: the flow LP is integral and equals
`evaluate_joint` on 125/125 sponsor videos (13 channels). The McCormick version of the same model, on 8 videos, timed out on 6/8,
proved 2/8 optimal (first run 7/8 and 1/8), and has a median root gap of 37.6%. Sensitivity (`v2/c2_sensitivity_summary.csv`, 125 videos, 13 channels; exact graph DP; LP = DP to 0.0):

| window | multiplier m | mean gain from moving the read vs creator's slot | max gain | reads moved | mean shift (slots) |
|---|---|---|---|---|---|
| ±1 min | 1.0 | 0.54% | 3.6% | 88.8% | 2.5 |
| ±1 min | 1.5 | 0.79% | 5.5% | 91.2% | 2.9 |
| ±1 min | 2.0 | 1.06% | 7.4% | 92.8% | 3.0 |
| ±3 min | 1.0 | 0.80% | 5.4% | 92.8% | 6.2 |
| ±3 min | 1.5 | 1.24% | 8.6% | 94.4% | 5.8 |
| ±3 min | 2.0 | 1.70% | 11.9% | 96.0% | 6.6 |

The "gain" roughly triples across these arbitrary settings (0.54% to 1.70%), which is why it must not be quoted as a finding.

Figures (`figs/ext_flow/`):
* `fig_flow_scaling_v2.png`: same-run times; the ratios in the title are computed from the data.
* `fig_flow_side_c1_v2.png`: C1 times and the share proven optimal.
* `fig_flow_root_gap_v2.png`: root relaxation gaps.
* The round-1 `ext_flow_figs.py` title was changed so it no longer claims a hard-coded speed ratio. Its figures were never written to `figs/ext_flow/` in round 1.

## 4. Limitations

* 168 videos / 14 channels, assumed parameters. The flow formulation was not run on v3 in this round.
* Six scaling videos, and an 8-video MILP subsample (24 C1 instances, 8 C2). These are smaller than round 1's planned 20, to keep the MILP time-outs within budget.
* The machine was shared (load 4.5-7 on 10 cores). Absolute seconds are pessimistic. Ratios are same-run, but two runs differed by about 2×, so quote orders of magnitude.
* 18 of 504 C1 instances have no optimality proof (path cap of 16,384 reached).
* The optional label-setting DP with dominance on (audience, objective, watch) was not implemented.

## 5. Paragraph for the report (≈250 words)

The placement DP is a longest-path problem on a layered DAG with multiplicative arc gains. Written as a
generalized-flow LP, it is exact: on all 168 videos the LP optimum is a single path whose value equals the DP to
1e-14. The LP is not a faster solver, though. Timed in the same run, it is 70-85 times slower than a vectorised DP and
about as fast as the pure-Python DP. Its value is a tight relaxation. With a watch-time cap added, the flow LP bound
is within 1.0%, 0.3% and 0.0% of the optimum for caps of 3%, 5% and 8%. The McCormick MILP's root relaxation is 28-37%
above the optimum. Even so, a flow MILP with binary arcs is not the practical route: its root LP is identical to the
flow LP, and on 24 capped instances it took a median of 15-28 s depending on machine load (0-4 time-outs at 60 s), about 100-200 times slower than the method below. The exact method that works is
Lagrangian path ranking. It dualises the cap, then enumerates paths in decreasing Lagrangian value until the bound
falls below the best feasible plan. That proves optimality on 486 of 504 capped instances in a median of about 0.1 s.
For the ad budget, OPT(K) was concave in K on every video, so the budget's Lagrangian dual has no gap. Computing it
still needs the layered DP, however, and the only O(T²) Lagrangian bound we found is 9% loose on average. A joint
mid-roll and sponsor-read model fits the same graph and stays integral; its numerical gains depend on arbitrary
modelling choices. All results are simulated under the report's assumed parameters.

## 6. For the video script (2–3 sentences)

"Our ad-placement DP is secretly a shortest-path problem, and written as a network-flow LP it is exact: the LP
always lands on a single plan. That buys a much tighter bound than the textbook MILP, not speed. And when we added a
watch-time cap, ranking paths with a Lagrangian price proved the optimum in about a tenth of a second."

## 7. Verification log

* 2026-12-13 (independent verifier): reran `ext_flow_v2.py fast`, `lagr` and `c2` into a scratch directory. All non-timing columns of
  `scaling_fast_v2.csv`, `lagr_cost.csv`, `c2_sensitivity.csv` and `c2_sensitivity_summary.csv` were identical (cell ratio 13.4x,
  concavity 168/168, weighted-gap mean 9.4%, C2 table unchanged). From the saved `milp_runs_v2.csv`: 110 runs, 22 at status 1, none below
  0.98 x limit, max sleep 1.7e-5 s; flow MILP equals the DP on 30/30 status-0 scaling runs, McCormick on 17/17 within 1e-4 and 16/17 within 1e-6.
  The 110 flow MILPs themselves were not rerun (about 27 min); their counts (24/24 vs 15/24 proved) are as saved and load-dependent
  (first pass 20/24 vs 12/24).
