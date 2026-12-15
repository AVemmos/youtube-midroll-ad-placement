# EXPANSION: what the enlarged study shows (2026-12-13)

The project ran in two passes. **Round 1** is our first version (168 videos, 14 channels). **Round 2** re-ran every analysis on the 7,500-video snapshot and re-checked the round-1 claims. The notes in `notes/` use the same terms; a "track" is one line of work (scale benchmark, real-data calibration, stochastic planning, flow formulation).

This file is organised by kind of evidence, not by track. Each number gives its source CSV, the sample
(N videos / N channels) and a label:
**[measured]** means computed from real data with no viewer-model assumption.
**[simulated]** means it comes from `src/model.py` under assumed viewer parameters and is not a measurement of YouTube.
Unless a section says otherwise, brackets are 95% channel-cluster bootstrap CIs (channels resampled, B = 1000).
Every number here was re-checked by an independent rerun in round 2, and the key CSVs were re-read with a script;
the transcript count in section 1 comes from that script. Track notes with full detail:
`notes/ext_scale.md`, `notes/ext_calib.md`, `notes/ext_stoch.md`, `notes/ext_flow.md`, `notes/data_v3.md`.

---

## 1. Data

**Snapshot.** `data/v3/snapshot_r2.jsonl`, frozen for round 2: **7,500 videos, 214 channels, 21 genres**. The sha256
of the sorted ids joined by newlines is `788866f0665b33dd5b79739024b002374bf388fa26c0f22be385d1094e703729`
(`snapshot_r2.meta.json`). Every round-2 loader asserts this hash. No analysis read the live `videos_v3.jsonl`.
The snapshot contains the original report's 168 videos (14 channels). 3,466 videos come from `videos_big`, and 4,034 are new in v3
(`results/ext_scale/dataset_audit.csv`).

**Collection** (`notes/data_v3.md`). yt-dlp over 255 hand-picked channel handles in 21 genres (222 listed OK).
For each channel the collector takes the most recent 8-60 min uploads in recency order and keeps those with a "most replayed" heatmap, up to 60.
Sponsor segments come from SponsorBlock and chapters from the video metadata.

**Selection caveats** (`dataset_audit.csv`):
* The channels are hand-picked and popular. Median subscribers per channel is 3.9M (p10 0.86M, p90 18.4M; 210 channels have a count).
* A heatmap is required. 14.5% of the 4,925 v3 videos tried were skipped for lack of one, and the skip rate varies from 3.2% (Finance)
  to 34.0% (Education & how-to) by genre. A further 3.3% were members-only and 0.3% age-restricted.
* Durations: p10 / p50 / p90 = 10.2 / 20.3 / 40.9 min. 77.5% of videos have chapters, and 50.4% have a SponsorBlock sponsor segment.
* The results therefore describe popular, recent, mid-length videos from large channels.

**Transcripts, actual coverage.** 104 of the 7,500 snapshot videos (1.4%) have a transcript file in
`data/v3/transcripts/`. This was counted with a script. The audit's "6.1% with a transcript field" (458 videos) counts
408 records whose field only says `deferred`. That is far below the 1,000 needed before a transcript (topic-boundary) track
can start. No round-2 result depends on transcripts, and transcripts are not redistributed in this repository.

---

## 2. What is measured from real data

All of section 2 is **[measured]** on the 7,500 / 214 snapshot (`results/ext_calib/v3/`). It describes two different
things, kept apart below. Neither measures ad abandonment in the sense of the model's $q_t$.

### 2a. Creator behaviour: where creators put sponsor reads (beliefs, contracts, habits)

* 5,626 sponsor reads in 3,780 videos from 178 channels (`data_counts.csv`).
* Regime of the first read (`regimes.csv`, 3,780 / 178): pre-roll (first 60 s) **0.197 [0.142, 0.256]**, mid-video
  **0.595 [0.529, 0.664]**, end-roll (last 60 s) **0.208 [0.147, 0.271]**. End-roll share is 0.365 in 8-15 min videos
  against 0.101 in 25-60 min videos.
* Channel habit dominates: 82.1% of videos follow their channel's modal regime, against 60.1% when regimes are permuted
  within the same channel sizes (`choice_fits.csv`, stage 1).
* Chapter alignment (`chapter_alignment.csv`, 4,311 reads / 2,884 videos / 167 channels): a chapter starts within 5 s of
  the read **end** for 0.353 [0.291, 0.420] of reads (chance from the permutation: 0.053), and within 5 s of the read
  **start** for 0.155 (chance 0.058). The end-of-read chapter is the marker creators add where content resumes, so
  it is endogenous to the read and cannot show that "creators pick chapter breaks".

### 2b. Viewer behaviour: placebo-controlled avoidance of sponsor reads

The only viewer-side signal we have is the replay heatmap, normalised per video, with bins of duration/100. It measures
replays, not retention.

* **Dip** inside the read relative to its local baseline, minus the same quantity for 5 random same-length windows in
  the same video: **−0.146 [−0.198, −0.093]** log points. Sample: 2,140 reads, 2,069 videos, 152 channels
  (`placebo.csv`). 100 of 152 channels have a channel-median difference below 0 (sign test p = 0.0001).
  Against position-matched placebos in videos without segments the dip is −0.132 [−0.184, −0.082]. In the extended
  sample (2,785 reads, 161 channels) it is −0.228.
* **Landing spike** in the first 30 s after the read: **+0.287 [0.265, 0.307]** on the 0-1 replay scale.
* Reading: viewers seek past sponsor reads. This is a clear, replicated, placebo-controlled fact.
* The brief's target of ≥ 3,000 segments was **not met**. The minimum-length rule (≥ 20 s and ≥ 2 bins) leaves 2,785 usable segments.

### 2c. Mechanism evidence table

`results/ext_calib/v3/param_evidence.csv`. The creator column is **model-based**: the report's objective fitted to
2,250 mid-video first reads from 153 channels, with B = 500 channel bootstrap. It depends on the guessed retention curve.
The viewer column comes from avoidance regressions on 1,938 videos and 149 channels (reads with a missing pre-read slope are dropped).

| mechanism | report assumes | creator choices (model-based) | viewer avoidance (measured) | verdict |
|---|---|---|---|---|
| α, cliffhanger | 1.5 | 0.042 [0.014, 0.070] with the symmetric feature; about 0 with mask; 0.454 with no mask | real-reads elasticity 0.057 [−0.008, 0.121], **not** placebo-controlled; placebo windows 0.022; real − placebo −0.186 [−0.266, −0.107] (skipping alone produces this) | **inconclusive** on both sides. Every creator construction is far below 1.5 |
| η, chapter discount | 0.3 | reduced-form chapter coefficient 2.67 (all chapters), −0.86 (excluding chapters within 5 s of a segment edge, biased down by construction), 2.43 (no sponsor-titled chapter) | −0.003 [−0.110, 0.104] | **inconclusive**. The chapters are endogenous, and an exogenous boundary measure is needed |
| ρ, sunk-time discount | 0.5 | 0.729 [0.594, 0.856], > 0 under all 3 constructions | −0.184 [−0.425, 0.057] | creator side "supported" only formally: the negative control with random pseudo-reads also reaches ρ = 0.99, so ρ reflects the position distribution, not a mechanism. Viewer side inconclusive |
| φ, fatigue | 0.06 | not identified from first reads | recent read < 4 min: 0.028 [−0.083, 0.140]; each earlier segment (sponsor or selfpromo) deepens the dip by 0.061 [0.008, 0.114] | **inconclusive**. There is weak evidence of fatigue by count, not by recency |

* **Only λ·q0 is identified**, not λ. Its channel median is 0.884 [0.846, 0.931]. Across the retention-shape grid
  (early_drop × steady) it ranges from 0.48 to 1.56, driven almost entirely by the guessed `steady`.
  The report's "one finished view is worth about 80 ad views" came from clamped end-roll choices and an assumed q0, and it is **withdrawn**.
* Channel-held-out 5-fold CV, held-out log-lik gain per video over uniform (`cv.csv`, 2,250 / 153): position-only 0.182,
  reduced form 0.740, pooled structural 0.603, structural with channel random effects 0.567. Most of the gain comes from the endogenous chapter feature.

---

## 3. What is simulated under the model

All of section 3 is **[simulated]** under `model.py` with assumed parameters. Each plan is scored by
`model.evaluate`. **Gain share** = (F(x) − F(no ads)) / (F(opt) − F(no ads)). It removes the large part of the
objective that no placement can change.

### 3a. Benchmark at scale (7,500 videos / 214 channels, α = 1.5, λ = 10, T = 100; `results/ext_scale/bench_summary.csv`)

| plan (n* ads unless noted) | gain share [95% CI] | watch loss % |
|---|---|---|
| Optimal (DP) | 1 | 7.22 [6.93, 7.50] |
| Local search (1-swap) / greedy | 0.995 / 0.993 | 7.04 / 6.82 |
| Chapter breaks (5,816 / 209; places 4.36 ads on average against n* = 4.86) | 0.879 [0.868, 0.889] | 6.61 |
| Even spacing snapped to a chapter | 0.874 [0.872, 0.876] | 8.21 |
| Even spacing | 0.856 [0.854, 0.859] | 8.65 |
| Every 4 minutes (own count, 4.74 ads) | 0.837 [0.831, 0.843] | 7.84 [7.33, 8.34] |
| Random feasible | 0.827 [0.826, 0.829] | 9.75 |
| Lowest-interest moments | 0.763 [0.760, 0.767] | 10.39 |

**Impression uplift of the optimum over "every 4 minutes"** (`uplift_decomposition.csv`, 7,500 / 214, % of every-4-min impressions):

| setting | total | of which ad-count | of which position | **matched ad count** |
|---|---|---|---|---|
| α = 1.5 | 12.8 [11.9, 13.8] | 2.9 [2.2, 3.7] | 9.9 [9.6, 10.3] | **10.8 [10.2, 11.6]** |
| α = 0 | 13.5 [12.6, 14.5] | 2.9 [2.2, 3.6] | 10.6 [10.3, 11.0] | **11.5 [10.8, 12.3]** |
| α = −1.5 | 12.6 [11.8, 13.6] | 2.9 [2.1, 3.6] | 9.8 [9.4, 10.2] | **10.7 [10.0, 11.4]** |

On the original 168 videos (14 channels), α = 1.5, the total is 10.5 [8.3, 13.2]. This reproduces the report's figure.

### 3b. Verdicts on the original headline claims

| original claim | v3 evidence (7,500 / 214 unless noted) | survives α ≤ 0? | verdict |
|---|---|---|---|
| "Optimal gives about 10% more ad impressions than one ad every 4 minutes" | +10.8% [10.2, 11.6] at **matched ad count**; +12.8% total, of which 2.9 points come from placing more ads | yes: +11.5% (α = 0), +10.7% (α = −1.5) | **Survives, in simulation.** Restate it as "about 11% more impressions at the same number of ads, under the assumed viewer model" |
| "... and loses less watch time" | paired optimal − every-4-min: −0.62 pp [−0.85, −0.38] at α = 1.5 (`paired_checks.csv`) | α = −1.5: −0.64 [−0.88, −0.38]; **α = 0: +0.71 [0.53, 0.89]**; mean parameters: +0.37 [0.14, 0.60] | **Does not survive** as a general statement. The sign depends on the parameters |
| "Chapter breaks are the best simple rule" | first at α = 1.5 (0.879) but **tied** with even-snapped (+0.006 [−0.006, 0.016]); +0.028 [0.016, 0.039] over even spacing (5,816 / 209, `sensitivity_alpha.csv`) | α = 0: +0.020 over even; α = −1.5: +0.013 [−0.001, 0.026]. With **η = 0: −0.051** | **Does not survive as stated.** "Chapter-aware rules beat chapter-blind ones" holds only because η = 0.3 is assumed (and η is inconclusive in real data, §2c). The lead exists only in videos under 20 min: paired chapter − even is +0.089 (8-12 min), +0.067 (12-20), +0.002 [−0.017, 0.018] (20-30), −0.040 [−0.060, −0.024] (30+) |
| "Ads in the most boring moments are the worst" | last at α = 1.5: 0.763, −0.064 vs random | α = 0: still last; α = −1.5: beats random by 0.029 and ties even spacing (−0.003 [−0.006, 0.001]) | **Does not survive α < 0.** It follows from assuming α > 0, and real data give no support for α = 1.5 (§2c) |
| "One finished view is worth about 80 ad views" (§5.4) | only λ·q0 is identified: 0.884 [0.846, 0.931], range 0.48-1.56 over the retention guesses (2,250 / 153) | n/a | **Withdrawn** |
| "The DP solves each video in milliseconds" | vectorised DP identical to `model.solve_dp` on 384 videos / 166 channels (max diff 0.0, 384/384 identical plans); greedy and local search reach 0.993-0.995 of the gain | n/a | **Survives**. The exactness advantage over good heuristics is below 1% of the gain |

**Hedging against the α sign** (`cross_eval.csv`, 7,500 / 214): the α = 1.5 plan scored under α = −1.5 keeps
0.905 [0.900, 0.909] of the gain, against 0.855 for even spacing. The α = 0 plan keeps ≥ 0.969 under all three α.
**Grid** (`discretisation.csv`, 501 videos / 191 channels): the T = 100 plan mapped to 10 s slots keeps 0.977
[0.975, 0.980] of the gain (objective loss 0.74%). Part of that loss is a model change rather than a grid effect, because the smoothing window is fixed at 5 slots.

### 3c. Trade-off curve (K = 8, α = 1.5; `pareto_v3.csv`, 7,500 / 214)

| λ | ads per 10 min | impressions per viewer | watch loss % |
|---|---|---|---|
| 1 | 3.60 [3.49, 3.71] | 3.66 | 19.95 [19.58, 20.32] |
| 10 | 3.52 [3.41, 3.62] | 3.47 | 11.36 [11.21, 11.50] |
| 100 | 1.58 [1.56, 1.60] | 1.46 | 1.23 [1.18, 1.29] |

The frontier is concave. Going from λ = 1 to λ = 10 gives up 5% of impressions and cuts watch loss by 43%. All 21 genres follow the same shape.

---

## 4. Methods (all on assumed parameters; algorithmic statements)

* **Dynamic program.** This is the exact method of the report. The vectorised version matches `model.solve_dp` exactly (above). Its speed-up over
  the reference is an implementation effect (numpy versus Python loops, the same O(T²K) recursion), not an algorithmic one.
* **McCormick MILP** (report §4.1). It is exact but has a weak relaxation: its root gap on the watch-capped problem is 28-37% (`results/ext_flow/v2/side_constraints_v2.csv`).
* **Generalised-flow LP** (`notes/ext_flow.md`, 168 videos / 14 channels). It is exact: max |LP − DP| = 3.6e-15, and the optimal vertex is a single path on
  168/168. It is **tight, not fast**. It is slower than the DP at every T, about 70-85× slower than the vectorised DP at T = 100 depending on load.
  McCormick is about 10³× slower than the LP, but that ratio uses times from two sessions at different load, so only the order of magnitude is quoted.
  With a watch-time cap, the flow-LP bound is within 1.0 / 0.3 / 0.0% of the optimum for ε = 3 / 5 / 8%.
* **Lagrangian results** (`v2/lagr_cost.csv`, 168 / 14). OPT(K) is **concave in K on 168/168 videos**, so the budget's Lagrangian dual has
  zero gap. Computing it still needs the layered DP, so there is no saving. The O(T²) audience-weighted bound is **weak**: mean gap 9.4% (4.3-21.5%), and it costs
  13.4× more DP cells than the layered DP. For the watch-time cap, **Lagrangian path ranking** is the practical exact method. It returns a proof of
  optimality on 486 of 504 capped instances in a median of 0.06-0.15 s. The other 18 hit the path cap and have no proof.
* **Flow MILP** with binary arcs: its root LP equals the flow LP to 6.6e-16. It proved 24/24 capped instances (8 videos / 8 channels) at a median of 14.7 s,
  about 100× slower than path ranking. It is exact but impractical. McCormick proved 15/24 on the same instances.
* **Stochastic branch and bound** (`notes/ext_stoch.md`). It optimises one plan over S scenarios (SAA, max-min, min-max regret). The bound is the
  per-scenario DP value of the best completion. It matches full enumeration on 96 problems. On 1,200 v3 videos / 202 channels
  × 4 sets × 2 objectives = 9,600 solves (T = 100, S = 50) it never hit a limit. The largest tree had 25,132 nodes and the slowest solve took 0.98 s.
  Serially, at a 1-min load of 1.6, its median is 0.013-0.014 s (168 videos).
* **MILP timing anomaly, resolved.** Round 1's MILP "time-outs" after 14-87 s happened because the laptop slept: `perf_counter` stops during
  sleep and HiGHS's clock does not. This is a diagnosis from the pmset log, not a direct reproduction. Under the protocol (one solve per fresh process, ≤ 2 at a time,
  `caffeinate`, assert that status 1 implies wall time ≥ 0.98 × limit), all 54 scenario-MILP runs and all 110 flow/McCormick runs passed.
  The scenario MILP proves 18/18 at T = 25, 5/18 at T = 40 and 0/18 at T = 50 within 120 s (3 videos / 3 channels, `v2/exact_small_v2.csv`).
  The only robust statement about incumbents is that **the MILP incumbent is never better than the B&B optimum**. The size of the gap depends on the run.

---

## 5. Uncertainty: VSS and EVPI by uncertainty set (**[simulated]**)

1,200 v3 videos / 202 channels, a stratified sample with its own sha `9b01386c…b370`. Each plan is scored on 200 held-out draws from the same set.
Values are in percentage points of the achievable gain (`results/ext_stoch/v2/uncertainty_summary.csv`).

| quantity | U1 (round-1 box) | U2 (+η, retention shape) | U3 (+heatmap noise) | U4 (ext_calib's creator-revealed bootstrap) |
|---|---|---|---|---|
| **VSS** (SAA − mean-parameter DP) | 0.05 [0.03, 0.08] | 0.05 [0.03, 0.08] | −0.02 [−0.05, 0.01] | −0.0002 [−0.0004, −0.0000] |
| SAA − nominal (α = 1.5) DP | 2.43 [2.23, 2.62] | 2.38 [2.19, 2.58] | 2.29 [2.09, 2.48] | 1.58 [1.44, 1.72] |
| **EVPI** (oracle − SAA) | 3.69 [3.55, 3.83] | 4.76 [4.64, 4.89] | 4.89 [4.76, 5.01] | 0.008 [0.007, 0.009] |
| min-max-regret chapter share (nominal: 64.2%) | 71.2% | 62.5% | 63.7% | 57.5% |

* VSS is essentially zero in every set. Wider uncertainty raises EVPI, which is value only a video-specific, perfectly informed plan could capture,
  but one fixed SAA plan gains nothing over re-solving the DP at the mean parameters. The oracle differs by set, so EVPI is compared in each set's own units.
* What matters is where the parameters are **centred**: the nominal α = 1.5 plan leaves 1.6-2.4 points of the gain.
* Round 1's finding that robust plans move ads to chapter breaks was a free hedge created by a certain η. Once η is uncertain, it disappears.
* U4 carries only estimation error from a creator-choice model, so its near-zero EVPI says nothing about real viewer uncertainty.

---

## 6. Limitations and negative results

* **No real retention or ad-abandonment data.** Every number in sections 3-5 is a simulation under guessed q0, α, β, η, ρ, φ, early_drop and steady.
* **The heatmap measures replays**, normalised per video, not retention. The avoidance model gives signs and relative sizes, not abandonment rates.
* **Only λ·q0 is identified** from creator choices, and it moves 3.3× with the guessed `steady`. λ itself is not identified.
* **Creator choices are not viewer behaviour.** Sponsor reads reflect contracts and habits. A ρ > 0 from the choice model is reproduced by random pseudo-reads.
* **α and η are inconclusive** in real data on both sides. The model's chapter advantage rests entirely on the assumed η = 0.3. The chapters we observe
  are endogenous to the reads, and an exogenous boundary measure (transcript topic shifts) needs ≥ 1,000 transcripts. There are 104.
* **VSS ≈ 0** in all four uncertainty sets, so stochastic planning adds nothing over a well-centred DP in this model.
* **The flow MILP is impractical** (root LP = flow LP, about 100× slower than path ranking), and the flow LP is slower than the DP. The audience-weighted Lagrangian bound is weak (9.4%).
* The round-1 claim that "optimal loses less watch time" fails at α = 0 and at mean parameters.
* The avoidance sample (2,785 segments) is below the 3,000 target.
* MILP timings come from a shared machine (1-min load median 4.5-6.4 on 10 cores) and moved by about 2× between runs. Quote orders of magnitude only.
  Proof counts (for example the flow MILP's 24/24 against McCormick's 15/24, which was 20/24 against 12/24 in the first pass) depend on load.
* The 168-video CIs rest on only 14 channel clusters. Prefer the v3 CIs.
* The chapter rule sometimes places fewer than n* ads (8 of 5,816 videos get none), so its all-video comparison is not at matched count.
  A full-count subset of 4,145 videos is in `sensitivity_alpha.csv`.
* The channel bootstrap ignores dependence within genres. The sample is selected toward popular channels and videos that have a heatmap.

## Reproduce

```
# run from the repository root
.venv/bin/python src/ext_scale_run.py all                    # sections 1, 3 (about 3-5 min, 4 processes)
.venv/bin/python -W ignore src/ext_calib_v3.py quick          # section 2 (about 275 s; the full run adds a 39 min bootstrap)
# sections 4-5: see the command list in notes/ext_stoch.md and notes/ext_flow.md (MILP steps under caffeinate, about 65 min)
.venv/bin/python report/build.py                             # report.html / report.pdf
```
