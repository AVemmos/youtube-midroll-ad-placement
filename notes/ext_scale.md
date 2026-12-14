# Scale track (round 2): the headline results on the v3 dataset

Owner files: `src/ext_scale.py` (solver, plans, per-video jobs), `src/ext_scale_run.py` (stages, bootstrap, summaries),
`src/ext_scale_figs.py`; outputs in `results/ext_scale/` and `figs/ext_scale/`.
Every number below was read from the CSV named next to it. **Everything in sections 4-7 is simulated under the
model's assumed viewer parameters.** Nothing here is a measurement of YouTube viewer behaviour.

## 1. Question

Do the report's three headline claims hold on 7,500 videos rather than 168, with fair baselines, channel-clustered
uncertainty and explicit sensitivity to the guessed viewer parameters? The three claims are:
(i) optimal placement gives about 10% more ad views than one ad every 4 minutes;
(ii) chapter breaks are the best simple rule;
(iii) the lowest-interest moments are the worst place for ads.

## 2. Data: frozen snapshot (Task A)

Source: `data/v3/snapshot_r2.jsonl` only. `videos_v3.jsonl` was never read because the collector is still writing it.
The id list is in `results/ext_scale/v3_snapshot_ids.txt`: sorted ids, sha256 of the ids joined by newlines
= `788866f0665b33dd5b79739024b002374bf388fa26c0f22be385d1094e703729`. This matches `snapshot_r2.meta.json`, and the code asserts the match on every load.
Audit: `results/ext_scale/dataset_audit.csv`.

| item | value |
|---|---|
| videos / channels / genres | 7,500 / 214 / 21 |
| seeded from videos_big / new in v3 | 3,466 / 4,034 |
| original 168 report videos contained | 168 (14 channels) |
| share with >=1 chapter start after 0 s | 77.5% (5,816 videos) |
| share with a SponsorBlock sponsor segment | 50.4% |
| share with a transcript field | 6.1% |
| duration, min p10 / p50 / p90 (range) | 10.2 / 20.3 / 40.9 (7.2-60.0) |
| views p10 / p50 / p90 | 184k / 1.05M / 8.5M |
| subscribers per channel p10 / p50 / p90 (210 channels with a count) | 0.86M / 3.9M / 18.4M |
| videos per channel p10 / p50 / max | 12 / 35 / 60 |
| duration bins 8-12 / 12-20 / 20-30 / 30+ min | 1,316 / 2,356 / 2,062 / 1,766 |
| build() failures (all 5 parameter settings) | 0 of 7,500 |
| v3 videos tried (saved + skipped, skips up to the snapshot time 08:41:38 UTC) | 4,925 |
| skipped: no heatmap / members-only / age-restricted | 14.5% / 3.3% / 0.3% |
| no-heatmap skip rate by genre | 3.2% (Finance) to 34.0% (Education & how-to); 24-27% for Beauty, History, Music analysis |
| channel listings that failed (404 or no videos tab) | 33 |

**Selection.** Channels are hand-picked and popular (median channel has 3.9M subscribers). Videos are the most recent
8-60 minute uploads (the seeded videos_big records go down to 7.2 min). Only videos that have a "most replayed" heatmap are kept, and
YouTube shows one only when a video has enough views. About 15% of tried videos were dropped for this reason, and the rate
varies more than tenfold by genre. Results therefore describe popular, recent, mid-length videos from large channels.
One channel's subscriber count is 4 (the audit p0). This is a scraping artefact. It does not enter any result.

## 3. Formulation and method

Model (unchanged `src/model.py`): T slots, x_t ∈ {0,1}, audience a_t = y_t(1 − q_t(x) x_t), y_{t+1} = (1 − h_t) a_t, y_0 = 1,

  max_x  F(x) = Σ_t y_t x_t + (λ/T) Σ_t a_t   s.t. Σ_t x_t ≤ K, gap ≥ g slots, x_t = 0 outside the allowed mask,

with q_t = q0·exp(−α(I^{next min}_t − Ī))·(1 − η·[chapter at t])·(1 − ρ t/T) + fatigue φ_d. As in experiments.py,
K = min(8, max(1, ⌊duration/240 s⌋)), λ = 10 and T = 100. Every plan is scored with `model.evaluate`.

**Fast exact DP (Task B).** This is the same recursion as `model.solve_dp`, V_k(j) = max(base_j, max_{l ≥ j+g, allowed} [A_{jl} + R_{jl}(1 + (1 − Q_{jl})V_{k−1}(l))]).
V_k depends only on V_{k−1}, so each k is one vectorised T×T max. The code builds the tables once for k ≤ K, which gives the optimal plan for every
k ≤ K, including the plan at the every-4-min ad count. Check (`results/ext_scale/dp_check.csv`): 384 random videos from 166 channels,
48 at each K = 1…8, λ ∈ {1, 10, 100}, α ∈ {1.5, 0, −1.5}. The largest difference in DP value was 0.0 and in evaluate() objective was 0.0. The plans were
identical in 384/384 cases and all were feasible. Median time in the final reproduce run was 22.1 ms for the reference and 0.47 ms for the fast version, on a shared machine at load about 12-17; an earlier run measured 9.6 ms and 0.18 ms. Timings vary with load and are indicative only. This is an
*implementation* speed-up (numpy versus Python loops, same O(T²K) algorithm), not an algorithmic one.

**Plans (Task C).** The optimal plan uses n* ≤ K ads. Baselines: *every 4 minutes* (the default rule, with its own count n4); and at the same count n*:
even spacing, chapter breaks (videos with chapters only; this rule can place fewer than n* ads), lowest-interest moments, greedy (same rule as
model.greedy with batch evaluation; checked to give identical plans), random feasible (random-order fill, mean of 20 draws),
even spacing snapped to the nearest chapter start within 30 s if feasible, and best-improvement 1-swap local search from even
spacing. For the decomposition the code also builds the optimal plan at n4 and even spacing at n4.

**Metrics.** Objective, impressions, watch loss = 100(1 − watch/watch_no-ads), and
**gain share** = (F(x) − F(∅)) / (F(x*) − F(∅)). The gain share removes the large part of F that no placement can change.

**Uplift decomposition** (impressions, ratio of sums over videos, % of every-4-min impressions):
total = [imp(opt) − imp(e4)]/imp(e4) = ad-count effect [imp(even@n*) − imp(e4)]/imp(e4) + position effect [imp(opt) − imp(even@n*)]/imp(e4).
The matched-count comparison [imp(opt@n4) − imp(e4)]/imp(e4) is reported separately.

**Uncertainty.** Channel-cluster bootstrap: resample the 214 channels with replacement, B = 1000, seed 0. Each statistic is a ratio of
channel sums, and the 95% CI is the percentile interval. For subsets (genre, duration and so on) the code resamples all channels and computes the statistic on the subset.

**Settings (Task D).** α = 1.5 (report default), α = 0, α = −1.5, and mean parameters (q0 = 0.06, α = 0, β = 1, φ = 0.06, ρ = 0.4).
I also added a fifth setting, η = 0 with α = 0, which removes the built-in discount on abandonment at chapter boundaries. The brief did not ask for it; section 5 explains why it was needed.
Runtime of the final end-to-end run (4 processes): bench (5 settings × 7,500 videos) 239 s, whole pipeline 280 s.

## 4. Results: the benchmark at α = 1.5 (Task C)

N = 7,500 videos, 214 channels (chapter rule: 5,816 videos, 209 channels). Source: `bench_summary.csv` (subset_type = all).

| plan (count = n* unless noted) | gain share [95% CI] | watch loss % [95% CI] |
|---|---|---|
| Optimal (DP) | 1.000 | 7.22 [6.93, 7.50] |
| Local search (1-swap) | 0.995 [0.994, 0.995] | 7.04 |
| Greedy | 0.993 [0.993, 0.994] | 6.82 |
| Chapter breaks (avg 4.36 ads vs n* 4.86) | 0.879 [0.868, 0.889] | 6.61 [6.24, 6.94] |
| Even, snapped to chapter | 0.874 [0.872, 0.876] | 8.21 |
| Even spacing | 0.856 [0.854, 0.859] | 8.65 [8.26, 9.00] |
| Every 4 minutes (own count n4, avg 4.74) | 0.837 [0.831, 0.843] | 7.84 [7.33, 8.34] |
| Random feasible (mean of 20) | 0.827 [0.826, 0.829] | 9.75 |
| Lowest-interest moments | 0.763 [0.760, 0.767] | 10.39 [9.81, 10.90] |

**Uplift over every 4 minutes** (`uplift_decomposition.csv`, impressions, % of every-4-min impressions; 7,500 / 214):

| setting | total | ad-count effect | position effect (same count) | optimal at n4 (matched count) | objective uplift, total |
|---|---|---|---|---|---|
| α = 1.5 | 12.8 [11.9, 13.8] | 2.9 [2.2, 3.7] | 9.9 [9.6, 10.3] | 10.8 [10.2, 11.6] | 4.46 [4.38, 4.54] |
| α = 0 | 13.5 [12.6, 14.5] | 2.9 [2.2, 3.6] | 10.6 [10.3, 11.0] | 11.5 [10.8, 12.3] | 3.67 [3.60, 3.75] |
| α = −1.5 | 12.6 [11.8, 13.6] | 2.9 [2.1, 3.6] | 9.8 [9.4, 10.2] | 10.7 [10.0, 11.4] | 4.41 [4.31, 4.52] |
| mean params | 12.8 [11.9, 13.8] | 2.9 [2.2, 3.6] | 9.9 [9.6, 10.3] | 10.9 [10.2, 11.7] | 3.71 [3.62, 3.80] |
| η = 0, α = 0 | 14.8 [13.8, 15.8] | 2.9 [2.1, 3.6] | 11.9 [11.6, 12.4] | 12.9 [12.2, 13.7] | 2.84 [2.78, 2.91] |

On the original 168 videos (14 channels), α = 1.5: total 10.5 [8.3, 13.2], matched count 9.5 [7.6, 11.8]. This reproduces the report's "about 10%".
On average the optimal plan uses 4.86 ads [4.62, 5.08] and every-4-min uses 4.74 [4.50, 4.97]. Respacing every-4-min evenly at its own count
changes impressions by only +0.5% [0.03, 0.96], so its positions are essentially "even".

**Breakdowns** (α = 1.5, gain share, `bench_summary.csv`):
- *Duration.* The chapter rule leads only in short videos: 0.915 for 8-12 min and 0.915 for 12-20 min, against 0.83 and 0.85 for even spacing. It ties even spacing at 20-30 min (0.858 vs 0.861) and loses at 30+ min (0.827 [0.809, 0.843] vs 0.874). Paired chapter-minus-even differences (videos with chapters, `paired_checks.csv`) are: 8-12 min +0.089 [0.077, 0.098] (990 videos / 129 channels); 12-20 min +0.067 [0.057, 0.076] (1,900 / 176); 20-30 min +0.002 [−0.017, 0.018] (1,568 / 174); 30+ min −0.040 [−0.060, −0.024] (1,358 / 144). The sign pattern is the same at α = 0 and α = −1.5.
  Every 4 minutes is weakest in 8-12 min videos (0.759 [0.741, 0.774]), where it often places fewer ads than n*.
- *Original 168 vs new.* The original 168 videos (14 channels) give chapter 0.900 [0.861, 0.929], even 0.861, valleys 0.755. The 7,332 new videos (212 channels) give chapter 0.879, even 0.856, valleys 0.763. The original sample was not unusual.
- *Genre.* The chapter rule ranges from 0.825 (Fitness) to 0.910 (Tech) and the lowest-interest rule from 0.733 (Travel) to 0.779 (Fitness). All 21 genres are in the CSV with CIs.

Figures: `figs/ext_scale/fig1_rules_by_setting.png`, `figs/ext_scale/fig2_uplift_decomposition.png`.

## 5. Results: sensitivity to the assumptions (Task D)

**Ranking of simple rules** (videos with chapters, 5,816 / 209; gain share; `sensitivity_alpha.csv`, kind = "gain share (videos with chapters)"):

| setting | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| α = 1.5 | Chapter 0.879 | Snapped 0.874 | Even 0.851 | Random 0.822 | Lowest-interest 0.758 |
| α = 0 | Snapped 0.892 | Chapter 0.888 | Even 0.869 | Random 0.838 | Lowest-interest 0.817 |
| α = −1.5 | Snapped 0.874 | Chapter 0.863 | Even 0.850 | Lowest-interest 0.847 | Random 0.818 |
| mean params | Chapter 0.897 | Snapped 0.888 | Even 0.857 | Random 0.827 | Lowest-interest 0.809 |
| η = 0, α = 0 | Even 0.900 | Snapped 0.898 | Random 0.867 | Chapter 0.849 | Lowest-interest 0.848 |

**Paired differences** (same videos, gain share, 95% cluster CI):

| setting | chapter − even | chapter − snapped | chapter − even, chapter plan at full count (4,145 / 205) | lowest-interest − random | lowest-interest − even |
|---|---|---|---|---|---|
| α = 1.5 | +0.028 [0.016, 0.039] | +0.006 [−0.006, 0.016] | +0.094 [0.091, 0.097] | −0.064 [−0.067, −0.062] | −0.093 [−0.098, −0.089] |
| α = 0 | +0.020 [0.006, 0.031] | −0.003 [−0.016, 0.008] | +0.090 [0.087, 0.093] | −0.021 [−0.024, −0.019] | −0.052 [−0.055, −0.048] |
| α = −1.5 | +0.013 [−0.001, 0.026] | −0.011 [−0.025, 0.000] | +0.084 [0.080, 0.088] | +0.029 [0.025, 0.033] | −0.003 [−0.006, 0.001] |
| mean params | +0.039 [0.026, 0.051] | +0.009 [−0.003, 0.020] | +0.109 [0.106, 0.111] | −0.018 [−0.020, −0.016] | −0.049 [−0.052, −0.045] |
| η = 0, α = 0 | −0.051 [−0.064, −0.039] | −0.049 [−0.062, −0.038] | +0.017 [0.014, 0.021] | −0.020 [−0.022, −0.017] | −0.052 [−0.055, −0.048] |

Why the full-count column matters: when the video has fewer chapter starts than n*, the chapter rule places fewer ads. It then loses impressions and keeps watch time, which pulls its average down.
When it does place n* ads, its lead over even spacing is large under every α. That lead comes almost entirely from the
assumed chapter discount η = 0.3. With η = 0 the full-count lead shrinks to +0.017 and the all-video chapter rule falls below even spacing and random.

**Cross-evaluation** (plan optimised under one α, scored under another; gain share in the scoring model's units; 7,500 / 214; `cross_eval.csv`, fig3):

| optimised under \ scored under | α = 1.5 | α = 0 | α = −1.5 |
|---|---|---|---|
| α = 1.5 | 1 | 0.983 [0.982, 0.984] | **0.905 [0.900, 0.909]** |
| α = 0 | 0.982 [0.981, 0.983] | 1 | 0.969 [0.967, 0.971] |
| α = −1.5 | 0.927 [0.924, 0.930] | 0.982 [0.981, 0.982] | 1 |
| even spacing at n* (reference) | 0.856 | 0.876 | 0.855 |

Choosing α with the wrong sign costs 7-10% of the achievable gain, but the misspecified plan still beats even spacing. The α = 0 plan is the
hedge: it keeps at least 0.969 of the achievable gain in all three settings.

**Discretisation** (stratified by genre × duration bin, 501 videos, 191 channels, seed 2; `discretisation.csv`). Coarse grid T = 100; fine grid 10-second slots,
T = round(duration/10), mean 140 and max 359. The T = 100 plan mapped to the nearest fine slot is feasible in 501/501 videos (3 cases lost an ad in the repair).
It reaches gain share 0.977 [0.975, 0.980] at α = 1.5 (objective loss 0.74% [0.65, 0.84], p95 2.8%, max 5.5%) and 0.978 [0.976, 0.980] at α = 0.
The coarse optimum lands on average 17.7 s (α = 1.5) away from the nearest fine-grid optimal ad. **T = 100 leaves about 2% of the achievable gain**
on the table, which is small next to the gaps between rules (12-24%) but not zero.

## 6. Results: trade-off at scale (Task E)

K = 8, α = 1.5, 7,500 videos / 214 channels (`pareto_v3.csv`; per video in `pareto_v3_videos.csv`; fig4).

| λ | ads per 10 min | impressions per view | watch loss % |
|---|---|---|---|
| 1 | 3.60 [3.49, 3.71] | 3.66 [3.58, 3.74] | 19.95 [19.58, 20.32] |
| 10 | 3.52 [3.41, 3.62] | 3.47 [3.39, 3.55] | 11.36 [11.21, 11.50] |
| 100 | 1.58 [1.56, 1.60] | 1.46 [1.40, 1.52] | 1.23 [1.18, 1.29] |

The frontier is concave. Going from λ = 1 to λ = 10 gives up 5% of impressions and cuts watch loss by 43%. Below λ ≈ 5 the cap K = 8 or the 2-minute gap binds,
so ads per 10 minutes plateau at 3.6. All 21 genres follow the same shape (grey lines in fig4). Genre values with CIs are in the CSV.

## 7. Which report claims survive

| claim (report / video script) | v3 number, α = 1.5 (7,500 videos / 214 channels) | survives α ≤ 0? | verdict |
|---|---|---|---|
| "Optimal gets about 10% more ad views than one ad every 4 minutes" | total +12.8% [11.9, 13.8]; at matched count +10.8% [10.2, 11.6]; ad-count part only +2.9%; objective +4.5% | yes: matched count +11.5% (α = 0), +10.7% (α = −1.5) | **Survives, as a simulation.** Say "about 11% more ad impressions at the same number of ads, in simulation under the assumed viewer model". Gain share of every-4-min is 0.837. |
| "and it loses less watch time" | optimal 7.22% vs every-4-min 7.84% at α = 1.5. Paired on the same videos, optimal loses 0.62 percentage points less [0.38, 0.85] (`paired_checks.csv`), so at α = 1.5 the claim holds. | mixed: at α = −1.5 it still holds (−0.64 pp [−0.88, −0.38]). At α = 0 it reverses: optimal loses 8.40% vs 7.69%, +0.71 pp [0.53, 0.89]. Under mean params it also reverses, +0.37 pp [0.14, 0.60]. | **Does not survive as a general statement.** Its sign depends on the assumed parameters. (The verifier corrected an earlier version of this row, which argued from overlapping marginal CIs. The paired test is the right one.) |
| "Chapter breaks are the best simple rule" | first at α = 1.5 (0.879) but tied with even-snapped-to-chapter (+0.006 [−0.006, 0.016]); +0.028 over even spacing | α = 0: tied with snapped, +0.020 over even; α = −1.5: second, +0.013 [−0.001, 0.026] over even (not significant) | **Weakened.** "Chapter-aware rules beat chapter-blind rules" survives α ≤ 0, but **only because η = 0.3 is assumed**. With η = 0 the chapter rule is below even spacing (−0.051). The lead is also confined to videos under 20 minutes. |
| "Ads in the most boring parts are the worst" | last at α = 1.5: 0.763, −0.064 vs random | α = 0: still last (−0.021 vs random); α = −1.5: 4th of 5, +0.029 over random, tied with even (−0.003 [−0.006, 0.001]) | **Does not survive α < 0.** It is a consequence of the assumed α ≥ 0. |
| "DP finds the best placement in milliseconds" | median 0.47 ms (vectorised) / 22 ms (reference, pure Python) per solve at T = 100, K ≤ 8, on a loaded machine | n/a | Survives. Greedy and 1-swap local search reach 0.993-0.995 of the gain, so the exactness advantage over good heuristics is under 1% of the gain. |

## 8. Limitations

- **All benchmark numbers are simulated** under `model.py` with guessed parameters. The heatmap measures replay intensity, not retention. h_t, q_t and every
  parameter (q0, α, β, η, ρ, φ, early_drop, steady) are assumptions, not estimates.
- The chapter result hinges on η = 0.3. I tested only η = 0, not a range. Whether creators' chapters really reduce abandonment is a question for the calib track's avoidance model.
- Sensitivity covers α (three values), one mean-parameter point and one η point. It does not cover a joint uncertainty set; that is the stoch track's job.
- The chapter rule may place fewer ads than n*, so its all-video comparison is not at an exactly matched count. A full-count subset (4,145 videos) is reported separately.
- Random feasible uses a random-order fill. This is not uniform over feasible plans.
- Selection: popular channels, recent 8-60 min uploads, heatmap required (14.5% of tried videos were dropped for lack of one, with a strongly genre-dependent rate). The original 168 videos are a subset of the snapshot.
- The channel bootstrap treats channels as independent and ignores dependence within genres. The 168-video subset has only 14 channels, so its CIs are wide.
- Timings were taken on a shared machine (load about 12). They are indicative only.

## 9. Reproduce

```
.venv/bin/python src/ext_scale_run.py all
```
This runs: snapshot → audit → dpcheck → bench → pareto → disc → summary → figs (4 processes). Single stages: `... ext_scale_run.py <stage>`.
Seeds are fixed (per-video seed = rank of the id in the sorted snapshot, bootstrap seed 0, subsample seed 2).
Verified end to end on 2026-12-13: the full run finished in 280 s. bench_v3.csv, bench_summary.csv, uplift_decomposition.csv, sensitivity_alpha.csv, cross_eval.csv, discretisation*.csv and pareto_v3*.csv came out byte-identical to the previous run. Only the dp_check timings differ. cross_eval_videos.csv is now written sorted.
Independent verifier rerun (round 2, same day): `all` finished in 179 s, and every CSV except the dp_check timing columns and the timestamp line of v3_snapshot_ids.txt was byte-identical. The verifier added `results/ext_scale/paired_checks.csv`, which the summary stage writes: paired watch-loss differences and chapter-minus-even by duration bin. Rerunning `summary` left every other summary CSV byte-identical.

## 10. Report paragraph (~250 words)

We re-ran the benchmark on a frozen snapshot of the enlarged dataset: 7,500 videos from 214 channels in 21 genres (sha256 788866f0…).
The original study had 168 videos. The data are popular, recent videos of 8-60 minutes that have a "most replayed" heatmap, so they over-represent large channels. All results are
**simulations under the assumed viewer model** and are scored with the same simulator. Uncertainty comes from a channel-cluster bootstrap (1,000 resamples of channels).
An exact dynamic program, vectorised and verified against the reference on 384 videos, solves each video in under a millisecond.
The optimal plan gets 12.8% [11.9, 13.8] more ad impressions than one ad every four minutes. Only 2.9 points come from placing slightly more ads.
At the same number of ads the gain is 10.8% [10.2, 11.6]. This holds whether viewers prefer cliffhangers (α = 1.5), are neutral (α = 0) or prefer natural breaks
(α = −1.5): 10.7-11.5%. The other two claims are fragile. Putting ads at the lowest-interest moments is the worst rule only when α ≥ 0. At α = −1.5 it beats
random placement and ties even spacing. Chapter-aware rules beat chapter-blind ones under every α, by 0.01-0.04 of the achievable gain. They lose that lead entirely once we remove the
assumed 30% abandonment discount at chapter boundaries, and the lead is confined to videos under 20 minutes. A plan optimised for the wrong sign of α still captures 0.905 of the
achievable gain, while the α = 0 plan keeps at least 0.969 under all three. Greedy and 1-swap local search get within 1% of the optimum. The 100-slot grid costs about 2% of the gain against 10-second slots.

## 11. Video script (2-3 sentences)

On 7,500 videos from 214 channels, the optimal placement gets about 11 percent more ad views than one ad every four minutes at the same number of ads. That holds
whatever we assume about cliffhangers, but it is still a simulation under our viewer model. The two rules of thumb are less solid: "avoid the boring parts" flips when viewers
prefer natural breaks, and "use chapter breaks" only wins because we assumed chapters soften the blow of an ad.
