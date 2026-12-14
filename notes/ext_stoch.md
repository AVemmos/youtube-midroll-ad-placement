# stoch: stochastic and robust ad placement under uncertain viewer behaviour (rounds 1 and 2)

Track files: `src/ext_stoch.py` (solvers), `src/ext_stoch_run.py` (round-1 experiments), `src/ext_stoch_figs.py`
(round-1 figures), and for round 2 `src/ext_stoch_milp.py` (MILP repair), `src/ext_stoch_v2.py` (uncertainty
sets, gain share, v3 scale) and `src/ext_stoch_figs_v2.py`. Outputs go to `results/ext_stoch/` (round 1, left
unchanged), `results/ext_stoch/v2/` and `figs/ext_stoch/v2/`. Nothing in `src/model.py`, `src/experiments.py`,
the report or `data/` was modified. The only change to round-1 code is an optional `videos=` argument in
`ext_stoch.Scen`; round-1 behaviour is unchanged. The stray `notes/ext_ext_stoch.md` was deleted.

**Every result states the sample.** Round 1 and the continuity runs use the 168 videos / 14 channels of
`data/videos.jsonl`. Round 2 at scale uses a 1,200-video / 202-channel / 21-genre stratified sample of the frozen
snapshot `data/v3/snapshot_r2.jsonl`. The snapshot has 7,500 videos and 214 channels, with id sha256
`788866f0…3729`, verified on load. The sample's id list and its own sha256 (`9b01386c…b370`) are in
`results/ext_stoch/v2/sample_ids.txt`. Every number below is **simulated under assumed viewer parameters**.
None of them is a measurement of YouTube.

## Reproduce

Round 2. All of it ran end to end on 2026-12-13. Re-run in full by the round-2 worker on 2026-12-13 between 05:53 and 07:45: every non-timing output was bit-identical to the first round-2 run (row order aside); only wall-clock columns changed. The MILP step takes about 38 min, because 31 of its 54 runs go to the 120 s limit, 2 at a time. Everything else takes about 8 min of compute on 2 processes. Keep the machine awake (`caffeinate -i -s`) for the non-MILP steps too: the laptop slept for 16 min during the second run of `run v3`, which only delayed it (per-solve times use `perf_counter`, which excludes sleep).

```bash
# run from the repository root
.venv/bin/python src/ext_stoch_milp.py exact        # A: 54 MILPs, fresh process each, 2 at a time, caffeinated -> v2/exact_small_v2.csv
.venv/bin/python src/ext_stoch_exact_table.py      # A: corrected exactness table -> v2/exact_small_v2_table.csv
.venv/bin/python src/ext_stoch_milp.py diagnose     # A: root-cause evidence -> v2/milp_diagnosis_evidence.txt, sleep_events_round1.csv
.venv/bin/python src/ext_stoch_v2.py bnbtime        # A: serial B&B re-timing (168 videos, T=100, S=50) -> v2/bnb_timing_quiet*.csv
.venv/bin/python src/ext_stoch_v2.py gainshare      # B: round-1 table in gain-share units + clustered CIs -> v2/oos_gainshare*.csv
.venv/bin/python src/ext_stoch_v2.py sample         # D: stratified v3 sample -> v2/sample_ids.txt, sample_meta.csv
STOCH_NPROC=2 .venv/bin/python src/ext_stoch_v2.py run v3   # C/D: U1-U3 on 1,200 v3 videos -> v2/uncertainty_sets.csv, solver_stats_v2.csv
STOCH_NPROC=2 .venv/bin/python src/ext_stoch_v2.py run r1   # C: same on the 168 round-1 videos -> v2/*_r1.csv
STOCH_NPROC=2 .venv/bin/python src/ext_stoch_v2.py run v3 U4  # C: U4 (creator-revealed) -> v2/*_U4.csv, v2/u4_source.txt
STOCH_NPROC=2 .venv/bin/python src/ext_stoch_v2.py run r1 U4  # C: U4 on the 168 round-1 videos -> v2/*_r1_U4.csv
.venv/bin/python src/ext_stoch_v2.py summary        # -> v2/uncertainty_summary*.csv, key_numbers_v2*.csv
.venv/bin/python src/ext_stoch_figs_v2.py           # -> figs/ext_stoch/v2/*.png
```

U4 needs `results/ext_calib/v3/bootstrap_params.csv` (written by ext_calib at 06:51 on 2026-12-13; 500 rows, sha256
`601b02c3…f066`, recorded in `v2/u4_source.txt`). The U4 runs took 64 s on 2 processes. If ext_calib rewrites that file, U4 numbers will change.

Round 1 (unchanged): `.venv/bin/python src/ext_stoch_run.py all && .venv/bin/python src/ext_stoch_figs.py`.

---

## R2. Round 2: repaired MILP baseline, gain-share metrics, realistic uncertainty, 1,200 v3 videos

### R2.0 Answers in one place

* **MILP anomaly.** The round-1 "time-outs" after 14-87 s were caused by the laptop **sleeping** during the run.
  Python's `perf_counter` does not count sleep, while HiGHS's clock does (details in R2.1). With every solve in a
  fresh process under `caffeinate`, all 31 time-outs ran the full 120 s.
  The scenario MILP proves optimality on 18/18 runs at T=25, 5/18 at T=40 and 0/18 at T=50. Where it times out, the
  B&B optimum beats its incumbent by 0.23% on average and by up to 2.03%.
* **Does VSS become non-trivial once η, the retention shape and the heatmap are uncertain? No.**
  VSS = SAA minus the DP at mean parameters, in percentage points of the achievable gain, on 1,200 v3 videos and
  202 channels: U1 0.05 [0.03, 0.08], U2 0.05 [0.03, 0.08], U3 −0.02 [−0.05, 0.01].
  **EVPI does grow**, from 3.69 to 4.76 to 4.89 points. The extra uncertainty is real, but one fixed plan cannot exploit it.
  Under U4 (ext_calib's creator-revealed bootstrap draws) VSS is −0.0002 [−0.0004, −0.0000] and EVPI only 0.008 points: the
  bootstrap is so tight that the problem is nearly deterministic.
* **Does the chapter hedge disappear? Only for the robust plan.** The share of ads within one slot of a chapter start
  for min-max regret falls from 71.2% (U1) to 62.5% (U2) and 63.7% (U3). That is back to the nominal plan's 64.2%.
  So in round 1 the robust plan's move to chapter breaks was a free hedge created by a certain η.
  SAA and the mean-parameter DP stay at about 74%, because the *mean* chapter discount (η = 0.3) is unchanged.
* **Does the B&B stay fast when per-scenario plans diverge? Yes.** The median number of distinct per-scenario
  optimal plans among the 50 training scenarios rises from 24 to 28 to 31. Even so, the B&B never hit a limit in
  9,600 solves (U1-U4, both objectives). The largest tree had 25,132 nodes and the slowest solve took 0.98 s (median 0.015-0.016 s).
* **Does the round-1 conclusion survive?** "A DP solved at well-centred parameters is already near-robust" holds on
  1,200 v3 videos under every set tested. What does not hold is that the nominal (α = 1.5) plan is near-robust: it
  gives up 2.3-2.4 points of gain against SAA in U1-U3 and 1.58 [1.44, 1.72] points under U4.

### R2.1 Task A: MILP baseline repair

**Root cause** (`results/ext_stoch/v2/milp_diagnosis.md`, `milp_diagnosis_evidence.txt`, `sleep_events_round1.csv`).
The round-1 re-run has 24 of 54 runs with status 1 and a recorded time below 117.6 s. Their recorded times cluster
at 14 s (6 runs), 27, 46, 72 (8 runs) and 86-87 s (8 runs).

`pmset -g log` shows the Mac entering sleep six times during that run: 22:04 (136 s), 22:13 (47 s), 22:14 (14 s),
22:18 (461 s), 22:27 (399 s) and 22:35 (126 s), with DarkWakes in between. The CSV was written at 22:41.
`time.perf_counter` is `mach_absolute_time()` and stops while the machine sleeps. HiGHS times itself with
`std::chrono` (`system_clock` and `steady_clock`), and those keep running.

After a wake-up, every running solve saw more than 120 s on its own clock and stopped at the same moment. Their
recorded times are the awake time before the sleep.

The directive's hypothesis was a time budget leaking between solves in one process. It was tested and rejected:
two consecutive 10 s solves in one process each took 10.02 s. The cause was not reproduced directly, since that
would mean putting a shared machine to sleep. The same mechanism explains ext_flow's 6.8 s "time-out".

**Protocol.** One solve per fresh subprocess, at most 2 at a time, under `caffeinate -i -s`. Each run records wall
time, `res.status`, `res.message`, gap, dual bound, nodes, load average and measured sleep, and the driver asserts
that status 1 implies wall time ≥ 0.98 × limit. All 54 runs passed with no reruns. The maximum sleep during a solve
was 1.5e-5 s. The table below is from the second, cleaner run (2026-12-13, 06:15-06:53): 1-min load at solve start median 6.4, maximum 8.3
on 10 cores (the first round-2 run had median 7.4, maximum 25.1). With HiGHS single-threaded and 2 solves at a time this
leaves spare cores, but the machine was still shared, so MILP times are upper bounds for a dedicated machine. No time-out is truncated.
Between the two runs one T=25 S=20 regret solve went from a 120 s time-out to proved optimal in 42 s; nothing else changed qualitatively.

**Corrected exactness table** (`results/ext_stoch/v2/exact_small_v2.csv`; 3 videos from 3 channels of the 168-video
set, the same instances and seeds as round 1, 120 s limit):

| T | S | objective | MILP median wall s | MILP proved optimal | median final MIP gap | B&B median s (incl. DPs) | B&B max nodes |
|---|---|---|---|---|---|---|---|
| 25 | 5 | exp / regret | 3.5 / 5.5 | 3/3 / 3/3 | 0.01% / 0.01% | 0.003 / 0.004 | 14 / 24 |
| 25 | 10 | exp / regret | 7.7 / 11.9 | 3/3 / 3/3 | 0.01% / 0.01% | 0.005 / 0.004 | 15 / 11 |
| 25 | 20 | exp / regret | 16.6 / 42.4 | 3/3 / 3/3 | 0.01% / 0.01% | 0.005 / 0.005 | 19 / 17 |
| 40 | 5 | exp / regret | 57.4 / 120.0 | 2/3 / 1/3 | 0.01% / 3.1% | 0.008 / 0.006 | 23 / 64 |
| 40 | 10 | exp / regret | 120.0 / 120.0 | 1/3 / 0/3 | 2.7% / 2.1% | 0.007 / 0.006 | 24 / 18 |
| 40 | 20 | exp / regret | 120.0 / 120.0 | 1/3 / 0/3 | 5.1% / 6.0% | 0.008 / 0.008 | 32 / 61 |
| 50 | 5 | exp / regret | 120.0 / 120.0 | 0/3 / 0/3 | 8.9% / 3.4% | 0.008 / 0.008 | 21 / 26 |
| 50 | 10 | exp / regret | 120.0 / 120.0 | 0/3 / 0/3 | 13% / 4.6% | 0.011 / 0.008 | 47 / 122 |
| 50 | 20 | exp / regret | 120.0 / 120.0 | 0/3 / 0/3 | 17% / 5.7% | 0.010 / 0.009 | 37 / 28 |

Summary script: `src/ext_stoch_exact_table.py` -> `exact_small_v2_table.csv`.

* MILP proved optimal on **23 of 54** runs: T=25 18/18, T=40 5/18, T=50 0/18. On all 23, the B&B gives the same objective (relative difference 0) and the same plan.
* On all 31 time-outs (each ran ≥ 120.005 s), the B&B value is ≥ the MILP incumbent: 0.23% better on average, 2.03% at most.
* The B&B proved optimality on all 54, with 0.007 s median and 0.013 s max wall time including the per-scenario DPs. Started from the empty plan, it reaches the same value on 54/54.
* The round-1 numbers this replaces ("13 of 54", "at T=50 every run timed out" counted from truncated runs, "incumbent up to 2.1% / 5.3% worse", and the medians of truncated times) are withdrawn. The qualitative ordering stands; it is now measured correctly.

**B&B re-timing at T=100** (`bnb_timing_quiet.csv`, `bnb_timing_quiet_summary.csv`; 168 videos, 14 channels, the round-1 S=50 training set, solved serially, 1 process, wall time including scenario build and DPs). Re-timed on 2026-12-13 at 05:53 on a near-quiet machine: 1-min load median 1.57 on 10 cores, nothing else from this track running, maximum measured sleep during a solve 4.4e-6 s. The earlier run at load 6.9 with 2 MILPs alongside gave the same node counts and medians within 0.001 s (0.0127 / 0.0122 / 0.0127 s).

| objective | median s | p95 s | max s | nodes median / p95 / max | proved optimal |
|---|---|---|---|---|---|
| SAA (exp) | 0.013 | 0.026 | 0.065 | 12 / 151 / 1,334 | 168/168 |
| min-max regret | 0.014 | 0.040 | 0.367 | 25 / 792 / 11,876 | 168/168 |
| max-min | 0.013 | 0.040 | 0.298 | 8 / 665 / 10,205 | 168/168 |

### R2.2 Task B: the round-1 table in gain-share units with clustered CIs

Most of the objective does not depend on placement. On the same 200 held-out draws per video, the **no-ads plan
already scores 71.3% of the oracle** on average (`oos_gainshare_summary.csv`). We therefore also report the
**gain share**, $(E F(x)-E F(\varnothing))/(E F^\*-E F(\varnothing))$, per video. Regret in gain-share units on a
draw is $(F^\*_s-F_s(x))/(F^\*_s-F_s(\varnothing))$. The script asserts that recomputation reproduces round 1's
`oos_mean` for every plan. 168 videos, 14 channels; CIs from a channel-cluster bootstrap with B = 1000.

| Plan | % of E[oracle] (round 1) | gain share % [95% CI] | mean p95 regret, gain-share pts | mean max regret, gain-share pts |
|---|---|---|---|---|
| SAA S=100 | 98.84 | 96.11 [95.70, 96.49] | 13.4 | 22.2 |
| **SAA S=50** | **98.82** | **96.05 [95.62, 96.44]** | 13.6 | 22.3 |
| Viewer-type SAA (3 types) | 98.82 | 96.04 [95.61, 96.41] | 14.3 | 23.8 |
| Mean-parameter DP | 98.81 | 96.01 [95.53, 96.45] | 14.8 | 24.6 |
| Viewer-type min-max regret | 98.70 | 95.62 [95.14, 96.06] | 13.2 | 21.3 |
| Min-max regret S=50 | 98.27 | 94.20 [93.53, 94.81] | **12.3** | **18.1** |
| Nominal DP | 98.11 | 93.67 [92.99, 94.36] | 22.9 | 36.8 |
| Max-min S=50 | 97.84 | 92.72 [91.83, 93.51] | 14.1 | 19.9 |
| Even spacing | 95.52 | 84.14 [83.27, 85.10] | 28.1 | 38.8 |

Key differences (`oos_gainshare_key.csv`; mean over videos, 95% channel-cluster CI):

| quantity | gain-share pct points | % of E[oracle] |
|---|---|---|
| VSS = SAA50 − mean-parameter DP | 0.03 [−0.04, 0.13] | 0.006 [−0.017, 0.035] |
| SAA50 − nominal DP | 2.38 [1.98, 2.78] | 0.71 [0.57, 0.86] |
| EVPI = oracle − SAA50 | 3.95 [3.58, 4.43] | 1.18 [1.00, 1.39] |
| Price of robustness, min-max regret S=50 | 1.84 [1.56, 2.17] | 0.55 [0.45, 0.66] |
| Price of robustness, max-min S=50 | 3.32 [2.86, 3.85] | 0.98 [0.80, 1.21] |
| SAA50 − even spacing | 11.90 [10.55, 13.06] | 3.29 [2.97, 3.62] |

So round 1's "98.8% vs 98.1% of oracle" reads, in gain-share terms, as "SAA captures 96.1% of the achievable gain,
the nominal plan 93.7%". Round 1 called VSS "statistically zero" without a test. It is now shown to be
indistinguishable from zero: the CI of [−0.04, 0.13] points includes 0.

### R2.3 Formulation of the uncertainty sets

Scenario $s$ is a parameter vector $\theta_s$ plus, in U3, a perturbed heatmap. The slot grid, $K$, $g$, $G$ and the
allowed mask do not depend on $\theta_s$. For U3 this is asserted for every video, because the noise touches only the
heatmap values. Everything else is as in §2 below.

* **U1** (round-1 box): $q_0\sim U[.02,.10]$, $\alpha\sim U[-2,2]$, $\beta\sim U[0,2]$, $\phi\sim U[0,.12]$, $\rho\sim U[0,.8]$.
* **U2** = U1 plus $\eta\sim U[0,0.6]$ (chapter discount), `steady` $\sim U[0.5,1.5]$, `early_drop` $\sim U[0.08,0.3]$ (retention shape).
* **U3** = U2 plus measurement noise on the heatmap: $\tilde m_b = m_b\,e^{z_b}$, $z\sim\mathcal{GP}\big(0,\;0.3^2\exp(-(b-b')^2/(2\cdot5^2))\big)$ over heatmap bins $b$, applied before `build()`.
* **U4** (creator-revealed): rows resampled from ext_calib's 500 channel-cluster bootstrap draws of the stage-2 structural model
  (`results/ext_calib/v3/bootstrap_params.csv`; means α = 0.041, η = 0.237, ρ = 0.730). $(\alpha,\eta,\rho)$ come from the draw.
  $q_0$ (only λ·q0 is identified), φ, `steady` and `early_drop` (the fit conditions on 0.9 / 0.16) stay at nominal. β also stays at nominal (1.0),
  because ext_calib's β is negative in every draw and is documented there as a creator-choice artefact with no viewer meaning
  (the round-2 code first drafted it as max(β, 0) = 0; that variant was never run). Mean-parameter point for U4: the bootstrap means.
  These draws are **creator-revealed preferences**, not viewer parameters, and they carry only estimation error, not model uncertainty.

Mean-parameter point: U1 $q_0=.06,\alpha=0,\beta=1,\phi=.06,\rho=.4$; for U2 and U3 add $\eta=.3$, `steady` $=1.0$, `early_drop` $=.19$, with the heatmap noiseless.
Plans per video and set: nominal DP (`Params()`), mean-parameter DP, SAA with $S=50$, min-max relative regret with $S=50$ (both solved exactly by the B&B, node limit 300k and 30 s), even spacing ($K$ ads), and the per-draw oracle.
All are scored on **200 held-out draws from the same set** (independent seeds keyed by video id and set).
Metrics: gain share per video, as above. VSS = gs(SAA) − gs(MV); EVPI = 1 − gs(SAA); price of robustness = gs(SAA) − gs(min-max regret).
Tail regret: the per-video p95 and maximum over draws, in gain-share points. Chapter share: the share of a plan's ads within one slot of a chapter start, over videos with chapters.
Means over videos come with 95% channel-cluster bootstrap CIs (B = 1000).

**Data.** 1,200 videos drawn from `snapshot_r2.jsonl` by proportional allocation over genre × duration bin
(8-15 / 15-30 / 30-60 min: 354 / 565 / 281 videos), seed 2026. That gives 202 of the 214 channels and all 21 genres.
918 of the videos (187 channels) have chapters. Mean budget K = 4.87. The 168 round-1 videos were rerun for continuity
(`*_r1.csv`). Run time was 388 s for 1,200 videos × 3 sets on 2 processes in the first pass (`run_v3.log`); the second pass took 1,170 s of wall time because the laptop slept for 16 min mid-run (results identical). U4 took 55 s.

### R2.4 Results on 1,200 v3 videos / 202 channels (`uncertainty_summary.csv`, `key_numbers_v2.csv`)

Values are means over videos, in percentage points of the achievable gain, with [95% channel-cluster CI]:

| quantity | U1 (round-1 box) | U2 (+η, retention) | U3 (+heatmap noise) | U4 (creator-revealed) |
|---|---|---|---|---|
| **VSS** (SAA − mean-param DP) | **0.05 [0.03, 0.08]** | **0.05 [0.03, 0.08]** | **−0.02 [−0.05, 0.01]** | **−0.0002 [−0.0004, −0.0000]** |
| VSS in % of E[oracle] | 0.016 [0.008, 0.023] | 0.016 [0.008, 0.024] | −0.005 [−0.012, 0.003] | −0.00006 |
| videos with VSS > +1 pt / < −1 pt | 2.9% / 1.3% | 3.9% / 1.4% | 2.4% / 3.0% | 0% / 0% |
| SAA − nominal DP | 2.43 [2.23, 2.62] | 2.38 [2.19, 2.58] | 2.29 [2.09, 2.48] | 1.58 [1.44, 1.72] |
| **EVPI** (oracle − SAA) | **3.69 [3.55, 3.83]** | **4.76 [4.64, 4.89]** | **4.89 [4.76, 5.01]** | **0.008 [0.007, 0.009]** |
| EVPI in % of E[oracle] | 1.03 [0.96, 1.09] | 1.33 [1.27, 1.41] | 1.36 [1.29, 1.44] | 0.002 |
| price of robustness (SAA − min-max regret) | 1.97 [1.86, 2.08] | 2.54 [2.42, 2.66] | 2.73 [2.62, 2.85] | 0.003 [0.002, 0.005] |
| SAA − even spacing | 12.66 [12.28, 13.02] | 13.33 [12.95, 13.71] | 13.23 [12.85, 13.62] | 10.90 [10.60, 11.18] |
| gain share: SAA / MV / nominal / regret / even (%) | 96.3 / 96.3 / 93.9 / 94.3 / 83.7 | 95.2 / 95.2 / 92.9 / 92.7 / 81.9 | 95.1 / 95.1 / 92.8 / 92.4 / 81.9 | 99.99 / 99.99 / 98.4 / 99.99 / 89.1 |
| mean per-video p95 regret: SAA / MV / nominal / regret | 13.1 / 14.0 / 22.1 / 12.0 | 16.3 / 17.3 / 24.0 / 16.5 | 16.8 / 17.5 / 23.6 / 17.6 | 0.04 / 0.04 / 1.76 / 0.04 |
| mean per-video max regret: SAA / MV / nominal / regret | 22.0 / 23.7 / 36.2 / 17.8 | 30.5 / 32.7 / 42.3 / 27.7 | 34.8 / 37.0 / 46.9 / 32.3 | 0.10 / 0.10 / 1.89 / 0.10 |
| MV plan identical to SAA plan (% of videos) | 66.5 | 63.3 | 63.4 | 98.7 |
| no-ads plan, % of E[oracle] | 73.3 | 72.9 | 72.9 | 72.5 |

**Chapter share** (% of ads within one slot of a chapter start; 918 videos with chapters, 187 channels):

| plan | U1 | U2 | U3 | U4 |
|---|---|---|---|---|
| Nominal DP | 64.2 [61.8, 66.5] | 64.2 | 64.2 | 64.2 |
| Mean-parameter DP | 76.6 [74.2, 78.8] | 74.0 [71.7, 76.3] | 74.0 [71.7, 76.3] | 56.6 [54.3, 59.0] |
| SAA S=50 | 75.7 [73.3, 78.0] | 73.6 [71.4, 75.8] | 74.1 [71.8, 76.2] | 56.6 [54.2, 58.9] |
| **Min-max regret S=50** | **71.2 [69.0, 73.2]** | **62.5 [60.5, 64.7]** | **63.7 [61.7, 65.7]** | 57.5 [55.1, 59.9] |
| Even spacing | 26.7 [24.9, 28.3] | 26.7 | 26.7 | 26.7 |

**Solver** (`solver_stats_v2.csv`, `solver_stats_v2_U4.csv`; 1,200 videos × 4 sets × 2 objectives = 9,600 B&B solves, T=100, S=50):

| | U1 | U2 | U3 | U4 |
|---|---|---|---|---|
| distinct per-scenario optimal plans among 50 (median / p95 / max) | 24 / 36 / 43 | 28 / 39 / 46 | 31 / 43 / 48 | 1 / 4 / 7 |
| SAA nodes (median / p95 / max) | 9 / 106 / 2,223 | 11 / 112 / 1,272 | 11 / 109 / 912 | 0 / 7 / 14 |
| min-max regret nodes (median / p95 / max) | 16 / 582 / 25,132 | 26 / 691 / 5,842 | 21 / 459 / 4,924 | 0 / 7 / 18 |
| solve time incl. the 50 DPs, SAA / regret (s): median | 0.015 / 0.016 | 0.015 / 0.016 | 0.015 / 0.016 | 0.010 / 0.010 |
| same, p95 | 0.033 / 0.041 | 0.034 / 0.049 | 0.034 / 0.044 | 0.018 / 0.018 |
| same, max | 0.14 / 0.98 | 0.09 / 0.26 | 0.10 / 0.27 | 0.020 / 0.020 |
| node or time limit hit | 0 of 2,400 | 0 of 2,400 | 0 of 2,400 | 0 of 2,400 |

(Node count 0 means the root bound was already attained by the incumbent.)

**Continuity on the 168 round-1 videos / 14 channels** (`uncertainty_summary_r1.csv`). VSS is 0.06 [−0.01, 0.16],
0.01 [−0.06, 0.07] and −0.05 [−0.13, 0.02] for U1, U2 and U3. EVPI is 3.90, 4.96 and 5.11. SAA − nominal is 2.39, 2.33 and 2.26.
The min-max-regret chapter share is 73.0, 64.9 and 66.2%, against 60.8% for the nominal plan. The pattern matches the v3 sample. U4 on the 168 videos: VSS −0.0001 [−0.0003, −0.0000], EVPI 0.008 [0.005, 0.011], SAA − nominal 1.44 [1.24, 1.69].

Figures (`figs/ext_stoch/v2/`):
* `vss_evpi_by_set.png`: VSS, SAA − nominal, EVPI and price of robustness by set (U1-U4), with cluster CIs.
* `chapter_share_by_set.png`: chapter share by plan and set.
* `bnb_nodes_by_set.png`: distribution of B&B nodes by set and objective.

### R2.5 Interpretation (honest)

1. **VSS stays at zero.** Making η, the retention shape and the heatmap itself uncertain raises EVPI by a third (3.7 → 4.9 points).
   That is extra value a *video-specific* plan could capture if it knew the truth. One fixed plan chosen by SAA captures none of it beyond the mean-parameter DP.
   In U1 and U2 the VSS is statistically positive with 1,200 videos, but tiny (0.05 points of the gain, 0.016% of the objective). In U3 it is slightly negative and not significant.
   A negative VSS means the 50-scenario SAA plan overfits noise that the mean-parameter plan ignores.
2. **Why.** Round 1's explanation still holds: the Jensen gap is nearly plan-independent. The added uncertainty mostly
   shifts *every* plan's value (a different retention level, a different interest curve) rather than reordering plans.
3. **The robust plan's chapter hedge was an artefact.** With η certain, min-max regret raised the chapter share to 71%. With η uncertain, it falls to 63%, the same as the nominal plan.
   SAA keeps about 74% because the expected discount is unchanged. Neither result is evidence about real chapters: η's range is assumed.
4. **Robustness gets more expensive and less useful.** The price of robustness rises from 2.0 to 2.7 points. Meanwhile the
   min-max-regret plan's p95 regret advantage over SAA disappears: 12.0 vs 13.1 in U1, but 16.5 vs 16.3 in U2 and 17.6 vs 16.8 in U3. Only its mean
   worst draw stays lower (32.3 vs 34.8 in U3). Max-min was not rerun in round 2, so the round-1 verdict on it is not extended.
5. **The B&B does not degrade.** Per-scenario optimal plans diverge more (median 24 → 31 distinct plans out of 50), but the tree does not grow:
   the p95 node count is flat and the maximum falls. The bound $P_s+a_sV_s(k,j)$ stays tight because the expected value is dominated by
   a few common ad positions.
6. **What the round-1 conclusion means now.** On 1,200 v3 videos and under every set tested, "solve the DP at well-centred
   parameters" is within 0.05 points of the stochastic optimum. The *nominal* α = 1.5 plan is not: it leaves 2.3-2.4 points of
   achievable gain, with CIs excluding 0, in U1-U3, and 1.58 [1.44, 1.72] points under the creator-revealed U4.
7. **U4 (creator-revealed) adds little about uncertainty but a lot about centring.** ext_calib's bootstrap is tight (α ≈ 0.04 ± 0.015,
   η ≈ 0.24, ρ ≈ 0.73), so 50 scenarios usually share one optimal plan (median 1 distinct), EVPI is 0.008 points and VSS is zero to four
   decimals (its CI just excludes 0 on the negative side, i.e. SAA is microscopically worse, an SAA sampling effect). This bootstrap
   carries estimation error only, not doubt about the model, so U4 is **not** evidence that real uncertainty is small.
   What U4 does show: if the creator-revealed parameters (α near 0, not 1.5) were right, the report's nominal plan would leave
   1.6 points of the gain on the table, and the chapter share of the optimal plan falls to 57%, below the nominal plan's 64%.
   A plausible reading is that the lower chapter discount (η = 0.24 vs 0.3) makes chapter starts less attractive; we did not decompose this.
   The first ad stays early in every set (mean position 0.07-0.08 of the video for SAA).

### R2.6 Round-2 limitations

* **U4 is creator-revealed, not viewer behaviour**, and it depends on ext_calib's modelling choices (sym feature, struct_re, retention fixed at
  0.9 / 0.16; ext_calib calls alpha and eta 'inconclusive'). β was held at nominal by our choice. Its narrow spread reflects estimation
  error from about 2,250 videos, not model uncertainty.
* All sets are assumed ranges. The parameters are independent and uniform. GP noise (sd 0.3, length 5 bins) is a guess at heatmap measurement error, not an estimate.
* λ = 10 and the gap rules are fixed. Max-min and SAA at other S were not rerun at scale.
* Per-draw gain-share regret can exceed 100 points on draws where the achievable gain is tiny (a plan worse than no ads).
  That is why per-video gain share uses the ratio of means, and why pooled worst draws (`key_numbers_v2.csv`) should be read with care.
* The B&B re-timing (R2.1) and the 7,200 v3 solves were taken at load about 1.6-2.3 on 10 cores (near quiet, 2 worker processes for the v3 run). The MILP runs in `exact_small_v2.csv` were taken under the protocol in R2.1 (one solve per caffeinated process, 2 at a time); see R2.1 for their load. Time-outs are verified genuine.

---

## 1. Question (round 1)

Report §5.5 only does *ex-post* robustness: it plans with the nominal parameters, then scores the plan under random
parameter draws. Its future-work list says "make the model stochastic and solve it as a robust or two-stage problem".
Here we do that: choose **one** placement before the viewer parameters are known. The objective is the expected
value (SAA), the worst case, or the worst relative regret. We ask three questions. (i) Can this be solved exactly at
$T=100$? (ii) How much does it beat the nominal plan out of sample (VSS, EVPI, tail regret)? (iii) What does
robustness cost?

## 2. Formulation

Scenarios $s=1..S$ are parameter vectors $\theta_s=(q_0,\alpha,\beta,\phi,\rho)_s$ with weights $p_s$. In round 2 they also include $\eta$, `steady`,
`early_drop` and heatmap noise. Each scenario gives its own hazards $h^s_t$, abandonment $q^s_t$ and fatigue $\phi^s_d$. The slot grid, $K$, $g$, $G$ and the
allowed mask do not depend on $\theta$. For a placement $x\in\mathcal X$ (at most $K$ ads, gap $\ge g$, allowed slots),

$$F_s(x)=\sum_t y^s_t x_t+\frac{\lambda}{T}\sum_t a^s_t,\qquad a^s_t=y^s_t\big(1-q^s_t(x)\,x_t\big),\qquad y^s_{t+1}=(1-h^s_t)\,a^s_t,\quad y^s_0=1 .$$

* Stochastic (SAA): $\displaystyle\max_{x\in\mathcal X}\ \sum_s p_s F_s(x)$
* Robust, absolute: $\displaystyle\max_{x\in\mathcal X}\ \min_s F_s(x)$
* Robust, relative regret: $\displaystyle\max_{x\in\mathcal X}\ \min_s \frac{F_s(x)}{F_s^\*}$, $F_s^\*=\max_{x}F_s(x)$, i.e. $\min_x\max_s\big(1-F_s(x)/F^\*_s\big)$.

The two robust versions are written with an epigraph variable $\tau$: $\max\tau$ s.t. $\tau\le F_s(x)$ (or $\tau\le F_s(x)/F_s^\*$) for all $s$.
Gain share (round 2): $\mathrm{gs}(x)=\big(\bar F(x)-\bar F(\varnothing)\big)/\big(\bar F^\*-\bar F(\varnothing)\big)$, where the bars are means over held-out draws.

**Why `solve_dp` no longer works.** In one scenario, everything after an ad at $j$ scales with the surviving audience
$a_j$. The value is $a_j V(j,k)$, so the state $(j,k)$ suffices. With a *shared* plan, the value of the remaining
plan $\pi$ is $\sum_s p_s\, a^s_j\, W_s(j,k,\pi)$. The best $\pi$ now depends on the whole audience vector
$(a^1_j,\dots,a^S_j)$: different scenarios favour different suffixes, and their relative weight is
$p_s a^s_j$. The exact DP state becomes $(j,k,a^1_j,\dots,a^S_j)$, which is $S$-dimensional and continuous.

## 3. Methods

**B1, scenario McCormick MILP** (`solve_milp_scen`). This copies the structure of `model.solve_milp` once per scenario,
with the binaries $x_t$ shared. For each $s$ it has $y^s_{0..T}$, $z^s_t=y^s_tx_t$, $w^s_{t,d}=z^s_tx_{t-d}$ ($g\le d<G$) and

$$y^s_{t+1}=(1-h^s_t)\Big(y^s_t-q^s_tz^s_t-\sum_d\phi^s_dw^s_{t,d}\Big),\quad z^s_t\le y^s_t,\ z^s_t\le x_t,\ z^s_t\ge y^s_t-(1-x_t),\ \text{(same for } w^s_{t,d}\text{ with } z^s_t, x_{t-d}).$$

The objective $F_s(x)=\sum_t z^s_t+\frac{\lambda}{T}\sum_t\big(y^s_t-q^s_tz^s_t-\sum_d\phi^s_dw^s_{t,d}\big)$ is linear. HiGHS (SciPy `milp`) solves it under a 120 s limit.
Round 2 runs each solve in a fresh process under `caffeinate` (R2.1).

**B2, exact branch and bound at T=100** (`bnb`). It branches over placements in time order. A node is a prefix whose last ad
is at $j$, with $k$ ads left; for every scenario it carries the value collected so far, $P_s$, and the post-ad audience $a^s_j$.
The bound is the per-scenario wait-and-see value of the best completion *given the prefix*:

$$\mathrm{UB}(\text{node})=\mathrm{agg}_s\big(P_s+a^s_j\,V_s(k,j)\big),$$

where $V_s$ is the exact single-scenario value-to-go table from the per-scenario DP (`scenario_dp`). The bound is valid for every
aggregator that is monotone in each scenario value: mean, min, and min of ratios. At the root it equals the
wait-and-see bound $\sum_sp_sF_s^\*$. The tree is searched depth-first, best bound first, and the children are bounded in one
vectorised step. An empty stack proves optimality; a node or time limit returns a certified gap. No limit was ever hit,
neither in round 1 nor in the 7,200 round-2 solves.

## 4. Experimental design (round 1)

* All **168 videos** (14 channels), $T=100$, $\lambda=10$, $K=$`budget(inst)` (the same rule as `experiments.budget`).
* Uncertainty U1 (above). Held-out test set: **200 fresh draws per video** (seed `[7, video]`). Training sets are drawn independently (seed `[11, video, S, rep]`).
* Plans: nominal DP, mean-parameter DP, even spacing ($K$ ads), SAA with $S\in\{5,10,20,50,100\}$, max-min ($S=50$), min-max relative regret
  ($S=50$ and $S=10$), and 3 viewer types ($\alpha\in\{1.5,0,-1.5\}$), each solved as SAA and as min-max regret. Reference: the per-draw oracle.
* SAA convergence, Mak-Morton-Wood style: $S\in\{1,\dots,200\}$, 20 replications per video.
* Validation: B&B vs brute force (`brute`); B&B vs scenario MILP (`exact`, superseded by `exact_small_v2.csv`).

## 5. Results (round 1; percentages of E[oracle] unless marked; gain-share versions in R2.2)

### 5.1 Exactness and speed

| Check | Result | Source |
|---|---|---|
| B&B vs full enumeration, 96 problems (8 videos, T∈{25,40}, S∈{5,20}, K≤4, 3 objectives, up to 42,613 plans each) | max \|rel. diff\| 2.2e-16 | `results/ext_stoch/brute_small.csv` |
| Scenario MILP vs B&B, 54 small instances | **superseded**: see R2.1 (`v2/exact_small_v2.csv`). Round-1 times and time-out counts were corrupted by system sleep | `v2/milp_diagnosis.md` |
| T=100 B&B solves proved optimal (168 videos × 143 logged solves) | 100% | `solver_stats.csv` |
| T=100 B&B times | **superseded**: see the R2.1 re-timing (S=50: median 0.013 s, max 0.35 s). Round-1 times were taken at load 50-60 and may include sleep | `v2/bnb_timing_quiet.csv` |

### 5.2 Out-of-sample comparison (168 videos × 200 held-out draws)

| Plan | % of E[oracle] | gain share % (R2.2) | mean regret % | mean p95 regret % | mean max regret % | pooled p95 / max % |
|---|---|---|---|---|---|---|
| Per-draw oracle | 100.00 | 100 | 0 | 0 | 0 | 0 / 0 |
| **SAA, S=50** | **98.82** | **96.05** | **1.19** | 3.79 | 6.01 | 4.22 / 19.8 |
| SAA, S=100 | 98.84 | 96.11 | 1.17 | 3.75 | 5.98 | 4.16 / 22.2 |
| SAA, S=5 | 98.64 | 95.43 | 1.37 | 4.22 | 6.57 | 4.84 / 26.8 |
| Mean-parameter DP | 98.81 | 96.01 | 1.20 | 4.07 | 6.49 | 4.47 / 23.5 |
| Viewer-type SAA (3 types) | 98.82 | 96.04 | 1.20 | 3.91 | 6.24 | 4.35 / 17.3 |
| Viewer-type min-max regret | 98.70 | 95.62 | 1.31 | 3.63 | 5.63 | 4.21 / 14.7 |
| Min-max regret, S=50 | 98.27 | 94.20 | 1.72 | **3.50** | **5.01** | 4.48 / 13.3 |
| Min-max regret, S=10 | 98.34 | 94.38 | 1.67 | 3.97 | 5.97 | 4.72 / 20.3 |
| Max-min (absolute), S=50 | 97.84 | 92.72 | 2.13 | 4.28 | 6.17 | 5.78 / **13.1** |
| Nominal DP (report's plan) | 98.11 | 93.67 | 1.91 | 6.32 | 9.54 | 7.20 / 34.9 |
| Even spacing (K ads) | 95.52 | 84.14 | 4.49 | 7.49 | 9.97 | 8.37 / 22.5 |

Sources: `results/ext_stoch/summary.csv` and, for gain share, `v2/oos_gainshare_summary.csv`. Round 1's key numbers in % of E[oracle]
(`key_numbers.csv`) were: VSS 0.006%, with the identical plan in 62% of videos; SAA − nominal 0.71%; EVPI 1.18%; min-max-regret expected loss 0.55%,
with p95 −0.29 points and max −0.99 points; max-min expected loss 0.98%, with p95 +0.49 points. The clustered CIs and gain-share
versions of these are in R2.2.

**SAA convergence** (`saa_convergence_summary.csv`): the MMW gap is 2.46% at S=1, 0.47 at S=5, 0.23 at S=10, 0.10 at S=20, 0.06 at S=50 and
0.01 at S=100. The held-out value of the SAA plan reaches 98.83% at S=50 and 98.85% at S=200.

**Viewer types** (`viewer_types_summary.csv`, worst-type regret, mean over videos): the nominal plan scores 3.08%, viewer-type SAA 1.20%,
viewer-type min-max regret 0.96% and even spacing 5.04%.

**Plan structure** (`summary.csv`; share of ads ≤ 1 slot from a chapter start, over the 114 videos with chapters): nominal 0.61,
mean-parameter DP 0.77, SAA 0.76, min-max regret 0.75, max-min 0.81, even 0.26. Next-minute interest above the mean at the ads:
nominal +0.105, SAA +0.007.

**Why VSS ≈ 0** (`jensen.csv`): the Jensen gap $E[F(x)]-F_{\bar\theta}(x)$ is −0.14% of $E[F]$. Its across-plan sd is 0.11× that of $E[F]$, and the median
across-plan correlation of $F_{\bar\theta}$ with $E[F]$ is 0.995.

Round-1 figures: `figs/ext_stoch/regret_by_method.png`, `saa_convergence.png`, `robustness_tradeoff.png`.

## 6. Interpretation (round 1, corrected)

1. **Exact at T=100.** The B&B proves optimality in milliseconds and agrees with enumeration on 96 problems. It also agrees with the MILP on
   all 23 of 54 runs where a correctly timed 120 s MILP proves optimality. The scenario MILP proves optimality on 18/18 runs at T=25, 5/18 at T=40 and 0/18 at
   T=50. Where it times out, the B&B optimum is 0.23% better than its incumbent on average and 2.03% at most (R2.1).
2. **Planning for uncertainty beats the nominal plan, but only because of where the parameters are centred.** SAA captures 96.1% of the achievable gain, against
   93.7% for the nominal plan (+2.38 points [1.98, 2.78]), and cuts its mean p95 regret from 22.9 to 13.6 gain points. VSS against the mean-parameter
   plan is 0.03 points [−0.04, 0.13], indistinguishable from zero. On 1,200 v3 videos, and under the wider sets U2 and U3, it stays at 0.05 points or less (R2.4).
3. **EVPI** is 3.95 points of the achievable gain (1.18% of the objective) on the 168 videos. It rises to 4.9 points under U3 on v3.
4. **SAA converges fast**: 20-50 scenarios suffice.
5. **Price of robustness.** Min-max relative regret gives up 1.84 points of gain [1.56, 2.17] for the lowest mean p95 and max regret.
   Max-min on absolute value loses 3.32 points [2.86, 3.85] in expectation and has a worse p95 than SAA, though it has the lowest pooled worst draw (13.1%).
6. **Structure.** Uncertainty-aware plans move about half the ads from "just before an interest peak" to chapter breaks. In round 2 this hedge
   disappears for the robust plan once η is uncertain (R2.5 point 3).

## 7. Limitations

* All conclusions are **within the model** and **simulated under assumed parameters**. "Out of sample" means fresh draws from the same assumed
  distribution. There is no real viewer data in this track.
* Round 1 fixed η, the retention shape and the heatmap. Round 2 relaxes these (U2, U3), but the ranges are still assumed. U4 uses creator-revealed draws, not viewer data.
* The B&B has worst-case exponential complexity. It is fast here because the bound is tight; that was observed, not proved.
* No distributionally robust variant. The MMW bounds use 200 test draws, so differences below about 0.03% are noise.
* All timings come from a shared machine (round 1 at load 50-60 with system sleep; round 2 B&B at load about 1.6 without sleep; round-2 MILPs as stated in R2.1).

## 8. Paragraph for the report (≈250 words, e.g. §5.6 "Planning for uncertain viewers")

We choose one placement before the viewer parameters are known: $\max_x \sum_s p_s F_s(x)$ (SAA) or $\max_x\min_s F_s(x)/F^\*_s$ (minimum worst relative
regret). With a shared plan the single-scenario DP no longer applies. A scenario McCormick MILP is exact but, correctly timed, proves optimality on only 5 of 18
runs at $T=40$ and none at $T=50$ within 120 s. A branch and bound whose bound is the per-scenario DP value of the best
completion solves every instance exactly at $T=100$, in a median of 0.015 s. We report results as a share of the
achievable gain (oracle minus no ads). In simulation under
assumed parameters on 1,200 videos from 202 channels, the stochastic plan captures 96.3% of that gain, against 93.9% for
the nominal plan: 2.4 points [2.2, 2.6], 95% channel-clustered CI. The value of the stochastic solution over re-solving
the DP at the *mean* parameters is only 0.05 points [0.03, 0.08]. It does not grow when the chapter discount, the
retention shape and the heatmap itself are also uncertain (−0.02 [−0.05, 0.01]), although the value of perfect
information rises from 3.7 to 4.9 points. Min-max regret trades 2.0-2.7 points of expected gain for lower tail regret, and
its preference for chapter breaks vanishes once the chapter effect is uncertain. On the original 168 videos, max-min
loses 0.98% in expectation and has a worse p95 than SAA, though it has the lowest pooled worst case. Drawing parameters
from the creator-revealed estimates of the calibration track (α near 0) leaves almost no uncertainty, but the nominal
α = 1.5 plan still gives up 1.6 points [1.4, 1.7]. Within this model, what matters is where the parameters are centred,
not hedging around them.

## 9. For the video script (2–3 sentences)

"What if we don't know how viewers react to ads? We solved the placement exactly over 50 viewer scenarios for each of
1,200 videos, in about a hundredth of a second each. Even when we also made chapter effects, retention and the
audience heatmap uncertain, planning for the average viewer was as good as the full stochastic program. The real
mistake, in our simulation, is betting on one extreme viewer type: it costs about 2.4 points of the achievable gain."

## 10. Verification log

* 2026-12-12 (round 1): independent re-run was bit-identical in all optimisation results; only wall-clock times and MILP time-out counts changed.
  Those times are now explained by system sleep (R2.1).
* 2026-12-13 (round 2): `ext_stoch_v2.py gainshare` asserts that recomputed held-out means equal round-1 `oos.csv` for every plan and video (168 × 13).
  `exact_small_v2.csv`: 54/54 runs passed the time-out assertion. U3: the slot grid, gaps and allowed mask were asserted unchanged for all 1,200 + 168 videos.
* 2026-12-13 (round 2, second pass, 05:53-07:45): the whole round-2 pipeline (both tracks) was rerun end to end with exit code 0.
  All non-timing outputs (sample ids, gain-share tables, uncertainty_sets*, uncertainty_summary* non-time rows, key_numbers*,
  solver node counts, C2 sensitivity) were identical to the first pass after sorting rows. Timing columns and the MILP table were replaced by the
  second-pass values given above. U4 was added after ext_calib published `bootstrap_params.csv`.
* 2026-12-13 (round 2, independent verifier, 09:00-09:50): reran `sample`, `gainshare`, `bnbtime`, `run v3`, `run r1`, `run v3 U4`,
  `run r1 U4` and `summary` into a scratch directory, plus `ext_stoch_exact_table.py` on the saved MILP CSV. Every non-timing output
  (sample ids, `oos_gainshare*`, `uncertainty_sets*`, `solver_stats_v2*` node counts, `uncertainty_summary*`, `key_numbers_v2*`,
  `u4_source.txt`) matched the files here exactly (max abs difference 3e-14 in the summaries, 0 elsewhere). B&B node counts in
  `bnb_timing_quiet.csv` were identical; the verifier's times were about 1.5x slower (load about 3.5, and a duplicate run overlapped),
  so the absolute B&B seconds above are machine-state dependent. Four scenario MILPs were rerun in fresh caffeinated processes
  (v85 T25 S20 exp, v141 T40 S5 exp, v106 T50 S5 exp, v106 T40 S5 regret): same status in all four (2 proved, 2 genuine 120 s
  time-outs, measured sleep 2e-6 s), proved runs about 2x faster than in the table (8.2 s vs 16.6 s, 13.1 s vs 25.5 s), and one
  time-out found a different incumbent (on v106 T50 the MILP incumbent now equals the B&B optimum). The "0.23% mean / 2.03% max"
  incumbent gap is therefore run-dependent; quote it as "the MILP incumbent is never better than the B&B optimum".
  **Bug fixed:** `run` with no set list included U4 whenever the calib draws existed, so rerunning the documented command
  sequence after 06:51 would have put U4 into both `uncertainty_sets.csv` and `uncertainty_sets_U4.csv`, and `summary` would
  have failed on duplicate pivot rows. The default is now U1-U3; U4 is run only via `run v3 U4` / `run r1 U4`. Existing outputs
  were not affected (they were produced before the draws existed).
* Caveat added by the verifier: the 168-video (round-1) CIs rest on only 14 channel clusters, so the percentile cluster bootstrap there is
  rough; the v3 CIs (202 clusters) are the ones to quote.
