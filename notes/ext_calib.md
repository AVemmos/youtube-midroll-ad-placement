# ext_calib: where creators place sponsor reads, and how viewers react to them (round 2, v3 data)

Owner track: calib. Code: `src/ext_calib_v3*.py` (round 2), `src/ext_calib.py`, `src/ext_calib_data.py`,
`src/ext_calib_models.py` (round 1, models shared with round 2). Results: `results/ext_calib/v3/` (round 2) and
`results/ext_calib/` (round 1, kept). Figures: `figs/ext_calib/v3/`.
Every number below is copied from a CSV in `results/ext_calib/v3/` unless another source is named.
"Measured" means computed from real data with no viewer-model assumption. "Model-based" means it depends on
the report's model and its guessed retention parameters.

## 1. Question

1. **Creator choices (what creators believe and do).** Where do creators start sponsor reads? Does the report's
   objective, fitted to those choices, need the mechanisms the model assumes: cliffhanger alpha, chapter discount
   eta, sunk-cost discount rho, fatigue phi?
2. **Viewer avoidance (what viewers do).** Do viewers skip sponsor reads, as measured by the replay heatmap against
   placebo windows? Does the skipping depend on position (rho), chapter boundaries (eta), a recent earlier read (phi)
   and the strength of the content that follows (alpha)?

These are two different objects. (1) shows creator beliefs, contracts and editing habits. (2) is the only signal
about viewer behaviour in our data. Neither one measures ad abandonment in the sense of the report's q_t.

## 2. Data

Frozen snapshot `data/v3/snapshot_r2.jsonl`. The loader checks the id hash against `snapshot_r2.meta.json` and
asserts that it matches. The id list is written to `results/ext_calib/v3/snapshot_ids.txt`. Source: `data_counts.csv`.

| item | N |
|---|---|
| snapshot videos / channels / genres | 7,500 / 214 / 21 |
| id sha256 | 788866f0665b33dd5b79739024b002374bf388fa26c0f22be385d1094e703729 |
| videos with >= 1 SponsorBlock segment (sponsor or selfpromo) | 4,830 |
| videos with no SponsorBlock segment (placebo / negative-control pool) | 2,670 |
| videos with >= 1 sponsor read | 3,780 (178 channels, 21 genres) |
| sponsor reads (all, not just the first) | 5,626 |
| videos whose channel has no subscriber count in channels.csv | 140 (median-imputed, with an indicator) |

Analysis samples:
* Descriptive (A): 5,626 reads, or 3,780 first reads, from 3,780 videos and 178 channels.
* Avoidance (B): 2,097 of the 5,626 reads are shorter than max(20 s, 2 heatmap bins) and are excluded, which leaves
  3,529 eligible reads. Primary sample (two-sided baseline): **2,140 reads, 2,069 videos, 152 channels**. Extended
  sample (one- or two-sided baseline): **2,785 reads, 2,674 videos, 161 channels**. Exclusions are listed in
  `avoidance_counts.csv`: 1,194 have < 30 clean s in the post window and 149 in the pre window (649 of these
  are kept in the extended sample), 11 have no clean landing window, and 25 fall in the opening bin.
  **The brief's success criterion (>= 3,000 segments from >= 150 channels) is not met.** We analyse 2,785
  segments from 161 channels. The binding constraint is the minimum-length rule.
* Choice model (C): stage 1 uses all 3,780 first reads (178 channels). Stage 2 uses the 2,250 mid-video first
  reads (153 channels). The negative control uses 2,670 videos without any segment (184 channels).

## 3. Formulation

Notation: the content timeline has every SponsorBlock segment (sponsor and selfpromo) cut out. It has length
$D_c$ and T = 100 slots of width $\Delta = D_c/T$. $I_t\in[0,1]$ is the slot interest curve, built from the heatmap
exactly as in `model.build`.

### 3.1 Stage 1: regime choice (multinomial logit)
Video $i$ of channel $g$ picks a regime $r\in\{\text{pre},\text{mid},\text{end}\}$. "pre" means fewer than 60 s of
content before the read, and "end" means fewer than 60 s of content after it:
$$P(r_i=r)=\frac{\exp(x_i^\top b_r+u_{g,r})}{\sum_{r'}\exp(x_i^\top b_{r'}+u_{g,r'})},\quad b_{\text{mid}}=0,\ u_{g,\text{mid}}=0,\ u_{g,r}\sim N(0,1)\ (\text{MAP}).$$
$x_i$: log content duration, log views relative to the channel mean, log subscribers, a missing-subscribers
indicator, has-chapters (all standardised).

### 3.2 Stage 2: slot choice for mid-video reads (conditional logit, no clamping)
The alternatives are the interior slots $\mathcal A_i=\{t: 60\text{ s}\le t\Delta\le D_c-60\text{ s}\}$. This is
exactly the region that defines the mid regime, so no choice is moved onto a boundary.

*Structural model.* $u_i(t)=\tfrac{1}{\tau}\big[S_{it}-\tfrac{\lambda_g q_0}{T}\,\tilde q_{it}R_{it}\big]$, where
$S_{it}$ is the model's no-ad survival, $R_{it}=\sum_{u\ge t}S_{iu}$, and
$$\tilde q_{it}=\exp\!\big(-\alpha(A_{it}-\bar I_i)\big)\,(1-\eta\,\mathbb 1[\text{chapter at }t])\,(1-\rho\,t/T),\qquad
\log\lambda_g\sim N(\mu,\sigma^2).$$
Here $u_i(t)$ equals, up to a constant, the report's objective for a single ad at t, scaled by $1/\tau$. The
channel random effect is integrated by Gauss-Hermite quadrature (`struct_re`; primary model). The pooled
version (`struct`, $\sigma=0$) is reported as a sensitivity. $\beta$ enters $S$ through the interest-dependent hazard.

*Reduced form.* $u_i(t)=B(t)^\top\gamma+\gamma_c\,\mathbb 1[\text{chapter}]+\gamma_a(A_{it}-\bar I_i)+\gamma_n(N_{it}-\bar I_i)$,
where $B$ holds hat-function bases in $t/T$ and in minutes.

*Look-ahead feature A, three constructions.* **mask** is the round-1 operator: the heatmap is linearly
interpolated over $[p-1\text{ bin},\,p+\max(45\text{ s},2\text{ bins})]$ at every cut point $p$, and
$A_t$ = mean interest over the next minute. **nomask** uses the raw spliced heatmap, so the post-read skip-landing
spike sits next to the chosen slot. **sym** (primary) treats the same zones as missing and defines, identically
for every slot, $A_t$ = mean observed interest over $[t+45,t+105)$ s and $N_t$ = mean over $[t-60,t)$ s.

*Identification.* Only $\lambda q_0$ and $\tau$ enter, so **$\lambda$ is not identified separately from $q_0$**.
We report $\lambda q_0=e^{\mu}q_0$, the channel median. $S_t$ and $R_t$ depend on the guessed retention shape
(early_drop, steady), so $\lambda q_0$ and the mechanism parameters are conditional on those guesses (§5.6).

### 3.3 Viewer-avoidance model
Take a read $[s,e)$ and the per-second replay level $h(x)$, piecewise constant in heatmap bins. Bin 0 is never used.
"Clean" seconds lie outside every SponsorBlock segment and its 45 s landing zone. Define
$$b=\text{mean clean }h\text{ over }[s-120,s)\cup[e+45,e+165),\quad
\text{dip}=\log\frac{\bar h_{[s,e)}+c}{b+c}\ (c=0.05),\quad \text{spike}=\bar h_{[e,e+30)}-b .$$
Placebos use identical window rules. (i) Within-video: 5 pseudo-segments of the same length at random positions
in the same video, each at least 60 s from any SponsorBlock segment. (ii) Matched: one pseudo-segment at the
same position fraction and length in a random same-genre video with no segment. Extended sample: reads without
both baseline windows use the single available side, and their placebos use the same side.

Regression (stacked real + within-video placebos, video fixed effects, channel-clustered CR1 SEs):
$$y_{k}=\delta_{v(k)}+x_k^\top\pi+\text{real}_k\,(\kappa+x_k^\top\theta)+\varepsilon_k,$$
where $x$ = position fraction, minutes elapsed, log read length, chapter within 5 s of the start, sponsor-titled
chapter, pre-read level and slope, post-read level (45-165 s after), previous segment < 4 min before, no
previous segment, number of previous segments. The placebo-controlled mechanism effects are the $\theta$.
Mapping: rho > 0 if $\theta_{\text{pos}}>0$ (shallower dip later), eta > 0 if $\theta_{\text{chap}}>0$,
phi > 0 if $\theta_{\text{recent}}<0$. For alpha we cannot use the dip: post_level is inside its baseline, so
the dip's post_level coefficient is mechanical. Instead we regress log(core level inside the read + c), using only
bins fully inside the read, on log(post level + c), log(pre level + c) and log(video level + c) separately, with
channel FE.

## 4. Method and inference

* Channel-cluster bootstrap everywhere (channels resampled with replacement). B = 1,000 for descriptive shares.
  For stage 2, B = 500 for the primary `struct_re`/sym model and for every reduced-form set, and **B = 200** for
  `struct_re` under mask and nomask (wall-clock budget). The bootstrap ran 3,400 fits in 2,313 s on 4 processes.
  Each replicate is warm-started at the full-sample estimate. Verification check: 16 primary replicates
  (b = 0-15) refitted from the cold multi-start reach the same optimum in 14; in the other 2 the cold fit is better
  by at most 0.25 log-lik, with alpha moving by at most 0.003 and rho by at most 0.013 (scratch script, not saved
  as a CSV). Stage 1 uses B = 500.
* Cluster-robust Wald SEs are reported next to the bootstrap. LR statistics in `choice_fits.csv` are labelled
  "descriptive only" because they assume independent videos.
* Quadrature: 9 vs 21 Gauss-Hermite nodes (§5.5).
* CV: 5-fold channel-held-out. Every fold is fitted from scratch with the same multi-start as the full fit (no
  warm start), and the spread of the start objectives is recorded.
* At-bound estimates are flagged in `choice_fits.csv` (`at_bound`, `boot_share_at_bound`).
* Seeds are fixed in every script.

## 5. Results

### 5.1 Descriptive facts (measured). `regimes.csv`, `placements_summary.csv`, `chapter_alignment.csv`; fig1

Regime of the first read per video (3,780 videos, 178 channels, channel-cluster 95% CI):

| threshold | pre-roll | mid-video | end-roll |
|---|---|---|---|
| 60 s (primary) | 0.197 [0.142, 0.256] | 0.595 [0.529, 0.664] | 0.208 [0.147, 0.271] |
| 30 s | 0.138 [0.094, 0.196] | 0.678 [0.609, 0.745] | 0.184 [0.125, 0.244] |
| 120 s | 0.278 [0.214, 0.340] | 0.499 [0.437, 0.569] | 0.222 [0.161, 0.286] |
| all 5,626 reads, 60 s | 0.136 [0.101, 0.174] | 0.595 [0.533, 0.656] | 0.269 [0.219, 0.322] |

* Mid-video first reads (2,250): mean position 0.352 [0.316, 0.390] of content time (median 0.317). Mean start
  8.56 min [7.46, 9.78] (median 6.09 min).
* By length: end-roll share 0.365 [0.248, 0.481] for 8-15 min videos versus 0.101 [0.053, 0.168] for
  25-60 min videos. Mid share 0.403 versus 0.723.
* Genres differ a lot. End-roll is most common in Music analysis (0.711, 5 channels) and Video essays (0.460).
  Pre-roll is most common in Cars (0.498) and Gaming (0.392). Travel is 0.949 mid. Most genres have only 4-14
  channels, so the CIs are wide.
* Reads per video: 1.488 [1.364, 1.647]. 31.4% of videos have more than one read. Among 1,846 gaps between
  consecutive reads (1,187 videos, 128 channels), 0.184 [0.097, 0.266] are under 30 s (back-to-back), 0.382
  [0.259, 0.491] are under 4 min, and the median gap is 417 s.
* Chapter alignment (4,311 reads in videos with chapters, 2,884 videos, 167 channels): a chapter starts within
  5 s of the read **start** for 0.155 [0.126, 0.189] of reads (permutation chance 0.058), and within 5 s of the
  read **end** for 0.353 [0.291, 0.420] (chance 0.053). In videos without a sponsor-titled chapter (3,053 reads):
  start 0.201 versus chance 0.057, end 0.313 versus chance 0.053. Alignment with the read *end* is the strongest
  pattern. That is the chapter creators add where the content resumes, so it is endogenous to the read.

### 5.2 Viewer avoidance (measured; placebo-controlled). `placebo.csv`, `avoidance_fits.csv`; fig2, fig3

Means over reads, channel-cluster bootstrap 95% CI. The sign test is over channel medians of (real - placebo).

| sample | outcome | reference | reads / videos / channels | real | placebo | real - placebo | channels with real < placebo |
|---|---|---|---|---|---|---|---|
| primary | dip | within-video | 2,140 / 2,069 / 152 | -0.168 | -0.022 | **-0.146 [-0.198, -0.093]** | 100 / 152 (p = 0.0001) |
| primary | dip | matched no-segment video | 2,147 / 2,076 / 152 | -0.168 | -0.037 | -0.132 [-0.184, -0.082] | 94 / 152 (p = 0.004) |
| primary | spike | within-video | 2,140 / 2,069 / 152 | 0.290 | 0.003 | **+0.287 [0.265, 0.307]** | 13 / 152 |
| extended | dip | within-video | 2,785 / 2,674 / 161 | -0.250 | -0.022 | -0.228 [-0.288, -0.172] | 115 / 161 |
| extended | spike | within-video | 2,785 / 2,674 / 161 | 0.216 | 0.002 | +0.215 [0.178, 0.248] | 26 / 161 |
| one-sided only | dip | within-video | 645 / 631 / 78 | -0.518 | -0.019 | -0.500 [-0.596, -0.400] | 60 / 78 |

The replay level inside a sponsor read is about 14 log points below its local baseline, after subtracting what
random windows show (a ratio of exp(-0.146) = 0.86). Right after the read there is a landing spike of +0.29 on
the 0-1 replay scale. Together these are the signature of viewers seeking past the read. The result holds with
c = 0.02 and c = 0.10 (rows `dip_c02` and `dip_c10`: -0.166 and -0.122 versus within-video placebos), with
both placebo types, and at the channel level. Pre-roll and end-roll reads, which have only one baseline window,
show a much larger dip (-0.50). This could be real (viewers skip boundary reads more) or an artefact of the
one-sided baseline. We do not separate the two.

Mechanism coefficients; rows rho to pre-read level are placebo-controlled (real x covariate, video FE, 10,652 rows, 1,938 videos, 149 channels;
channel-clustered 95% CI):

| mechanism | term | dip | spike |
|---|---|---|---|
| rho | real x position fraction | -0.184 [-0.425, 0.057] | -0.238 [-0.371, -0.105] |
| eta | real x chapter within 5 s | -0.003 [-0.110, 0.104] | -0.028 [-0.068, 0.012] |
| phi | real x previous segment < 4 min | 0.028 [-0.083, 0.140] | -0.015 [-0.076, 0.046] |
| (fatigue by count) | real x number of previous segments | -0.061 [-0.114, -0.008] | -0.033 [-0.062, -0.004] |
| (length) | real x log read length | -0.201 [-0.284, -0.117] | 0.035 [-0.012, 0.082] |
| (pre-read level) | real x pre-read level | -0.606 [-0.962, -0.250] | -0.034 [-0.181, 0.113] |
| alpha | log post level -> log core level inside (channel FE, 1,999 reads; **not** placebo-controlled) | 0.057 [-0.008, 0.121] | |
| alpha (placebo) | same regression on the 9,954 within-video placebo windows | 0.022 [-0.005, 0.048] | |
| alpha (placebo-controlled) | real x log post level, stacked, video FE (11,953 rows, 1,938 videos, 149 channels) | -0.186 [-0.266, -0.107] | |

* rho: the dip does not become shallower later in the video. The point estimate goes the other way, and the CI
  includes 0. The landing spike is smaller for later reads. Verdict: inconclusive.
* eta: no detectable difference at chapter boundaries.
* phi: a previous read less than 4 min earlier has no detectable effect. However, each additional earlier
  segment deepens the dip by 0.061 log points [0.008, 0.114]. This is weak evidence of fatigue by count, not by recency.
* alpha: the inside level moves with the post-read level at an elasticity of 0.057 [-0.008, 0.121] after
  controlling for the pre-read level (0.112 [0.046, 0.178]). This regression uses real reads only, so it is
  **not** placebo-controlled (verification, round 2). Placebo windows give 0.022 [-0.005, 0.048]. In the stacked
  video-FE version the real-minus-placebo elasticity is -0.186 [-0.266, -0.107]: the level inside a read tracks the
  following content *less* than a placebo window does. That is the wrong sign for a cliffhanger, but it is also what
  skipping alone produces (the inside level then reflects seeking, not content), so it cannot isolate alpha.
  Inconclusive. Source: `avoidance_fits.csv`, the two specs ending "separate pre/post levels" added in verification.
* Longer reads are skipped more (-0.20 per log-second).

### 5.3 Stage 1: regime choice (measured). `choice_fits.csv` stage 1

3,780 videos, 178 channels. Bootstrap B = 500. Coefficients are per SD of the covariate:
* Longer videos are less likely to have a pre-roll read (-0.417 [-0.635, -0.201]) and much less likely to have an
  end-roll read (-0.812 [-1.055, -0.635]), relative to mid.
* Having chapters slightly raises both boundary regimes (pre 0.167 [0.055, 0.294], end 0.184 [0.014, 0.337]).
* Relative views have no effect (pre -0.046 [-0.162, 0.076], end 0.034 [-0.067, 0.146]).
* Channel habit dominates. The MAP SDs of the channel effects are 1.17 (pre) and 1.28 (end). 0.821 of videos are
  in their channel's modal regime, against 0.601 [0.598, 0.604] when regimes are permuted across videos. The
  penalised log-likelihood is -1,936.8 with channel effects and -3,371.7 without (descriptive).

### 5.4 Stage 2: slot choice, mid-video reads (model-based). `choice_fits.csv`, `negative_control.csv`; fig4

2,250 videos, 153 channels. Primary model: `struct_re`, sym, 9 nodes, early_drop 0.16, steady 0.9.

| parameter | assumed in report | struct_re sym (B = 500) | struct_re mask (B = 200) | struct_re nomask (B = 200) | negative control, struct_re sym (Wald) |
|---|---|---|---|---|---|
| alpha | 1.5 | 0.042 [0.014, 0.070] | -0.001 [-0.041, 0.031] | 0.454 [0.363, 0.570] | -0.083 [-0.163, -0.002] |
| eta | 0.3 | 0.236 [0.199, 0.275] | 0.236 [0.199, 0.274] | 0.201 [0.169, 0.245] | 0.037 |
| rho | 0.5 | 0.729 [0.594, 0.856] | 0.733 [0.590, 0.858] | 0.632 [0.511, 0.745] | 0.99 (AT BOUND) |
| beta | 1.0 | -0.418 [-0.633, -0.221] | -0.564 [-0.778, -0.377] | -0.016 [-0.183, 0.176] | -0.249 |
| lambda*q0 (channel median) | 0.05 x the report's lambda | 0.884 [0.846, 0.931] | | | |
| log sigma_lam | | -1.463 [-1.658, -1.218] | | | AT BOUND (-6) |

Reduced form (log-odds; bootstrap B = 500; negative control with cluster Wald CI):

| term | sym | mask | nomask | negative control sym / mask / nomask |
|---|---|---|---|---|
| look-ahead interest | 0.503 [0.281, 0.708] | 2.255 [1.743, 2.778] | 1.910 [1.392, 2.441] | -0.087 / -0.210 / -0.189 (all CIs include 0) |
| interest now | -1.141 [-1.457, -0.824] | -2.393 [-2.899, -1.863] | +2.343 [1.997, 2.714] | |
| chapter at slot | 2.667 [2.444, 2.906] | 2.687 [2.460, 2.943] | 2.466 [2.261, 2.683] | 0.086 [-0.063, 0.236] |

**alpha.** The sign of the look-ahead effect depends on how the feature is built. The structural alpha is 0.04
(sym), about 0 (mask) and 0.45 (nomask). The reduced-form coefficient is 4.5x larger under mask than under sym.
Under nomask, "interest now" flips sign, which is the landing spike leaking into the feature. The negative control
for the structural alpha is slightly *negative* under sym (-0.083, CI excludes 0), so the operator is not
perfectly neutral. The reduced-form control is null. Even the sym estimate, 0.042, is about 35x smaller than the
report's alpha = 1.5 in the same units. **Verdict: inconclusive. The constructions disagree. If creators act on a
cliffhanger effect at all, it is far weaker than assumed.**

**eta, three ways** (reduced chapter coefficient / struct_re eta):
| chapters used | reduced | struct_re eta |
|---|---|---|
| all | 2.667 [2.444, 2.906] | 0.236 [0.199, 0.275] |
| excluding chapters within 5 s of any segment edge | -0.858 [-1.240, -0.511] | -0.145 (cluster SE 0.042) |
| videos without a sponsor-titled chapter (1,797 videos, 146 channels) | 2.427 [2.180, 2.709] | 0.234 [0.193, 0.274] |

The sign flips once the chapters at segment edges are removed. That variant is biased downwards by construction:
a chapter at the chosen slot is always at a segment edge, so the chosen slot can never be a chapter there, while
other slots still can. The other two variants are inflated by the endogenous "content resumes" chapter (§5.1).
**Verdict: inconclusive. There is no exogenous measure of chapter boundaries. That needs transcript topic shifts,
which come in round 3.** The model's eta cannot be calibrated from these data.

**rho.** All three constructions give rho > 0 (0.63-0.73, CIs exclude 0). However, rho is identified only by
the distribution of positions. The negative control draws its pseudo-positions from the real position
distribution and goes to the bound 0.99. So rho > 0 says that *the report's objective needs a falling q_t to
rationalise how early creators place reads, given the guessed retention curve*. It is not a viewer fact.

**beta** < 0 under sym and mask, and about 0 under nomask. Under sym this would mean low interest *lowers* the
natural hazard, which is the opposite of the report. It is a creator-choice artefact and has no viewer meaning.

**Pooled struct** (sigma = 0) stops at eta = 0.99 (at bound) with rho = -1.42. Its log-likelihood is -8,747.6,
against -8,276.3 for struct_re. Evaluating the pooled likelihood at the struct_re point gives -8,942.5, so the
pooled optimum is a genuine different mode, not a failed start. We do not use it for any verdict.

### 5.5 Quadrature, multi-start, CV. `choice_fits.csv`, `cv.csv`
* struct_re with 9 versus 21 nodes: alpha 0.042 / 0.042, eta 0.236 / 0.237, rho 0.729 / 0.742, lambda*q0 0.884 /
  0.908, log-lik -8,276.3 / -8,267.7. The mechanisms are stable. pos_re is **not** stable at 9 nodes (log sigma
  1.81 versus 2.11, log-lik -8,975.3 versus -8,943.4). Use 21 nodes for any position random-effect model.
* Multi-start: all struct_re starts reach the same optimum in the primary fit (spread 0). Two cells of the
  retention grid were multimodal: early_drop 0.16 / steady 1.5 had a spread of 1,268, and 0.3 / 0.5 a spread of 97.
  The best start is kept.
* Channel-held-out 5-fold CV (2,250 videos, 153 channels). Mean held-out log-likelihood gain per video over
  uniform: position-only 0.182 (SD 0.061), reduced form **0.740** (0.088), pooled struct 0.603 (0.063), struct_re
  (prior mixture) 0.567 (0.063). Top-5 hit rate: 0.040 / 0.119 / 0.394 / 0.374 / 0.373. The structural model
  beats position-only by a wide margin but loses to the reduced form. Most of the gain from both comes from the
  endogenous chapter feature. In every fold, 4-5 of the 6 pooled-struct starts and 3 of 3 struct_re starts reach
  the best value.

### 5.6 lambda*q0 and the retention guesses. fig5

lambda*q0 (channel median, struct_re, sym) over early_drop {0.08, 0.16, 0.3} x steady {0.5, 0.9, 1.5}:

| early_drop \ steady | 0.5 | 0.9 | 1.5 |
|---|---|---|---|
| 0.08 | 0.476 | 0.870 | 1.481 |
| 0.16 | 0.488 | **0.884** [0.846, 0.931] | 1.506 |
| 0.30 | 0.535 | 0.919 | 1.559 |

lambda*q0 is driven almost entirely by the guessed steady hazard: it varies 3.3x across the grid. alpha stays in
0.019-0.094, eta in 0.12-0.50 and rho in 0.50-0.92. The signs of all three are stable across the grid. **lambda
itself is not identified.** With the report's q0 = 0.05, the primary value corresponds to lambda = 17.7, but that
statement is only as good as q0 = 0.05 and steady = 0.9. Any "one finished view is worth N ad views" claim should
be dropped or restated as lambda*q0 with this caveat.

### 5.7 Mechanism evidence table. `param_evidence.csv`

| mechanism | report | creator choices (estimate, 95% CI) | creator verdict | viewer avoidance (estimate, 95% CI) | viewer verdict |
|---|---|---|---|---|---|
| alpha | 1.5 | 0.042 [0.014, 0.070] (struct_re sym) | inconclusive: constructions disagree (mask about 0, nomask 0.45) | 0.057 [-0.008, 0.121] (elasticity, real reads only; placebo windows 0.022; real minus placebo -0.186 [-0.266, -0.107]) | inconclusive (not separable from skipping) |
| eta | 0.3 | reduced chapter coefficient: 2.67 (all), -0.86 (excl. 5 s), 2.43 (no sponsor-titled chapter) | inconclusive: variants disagree; chapters endogenous; no causal claim | -0.003 [-0.110, 0.104] | inconclusive |
| rho | 0.5 | 0.729 [0.594, 0.856] | supported (all 3 constructions), but identified only by position | -0.184 [-0.425, 0.057] | inconclusive (spike smaller later: -0.238 [-0.371, -0.105]) |
| phi | 0.06 | not identified from first reads; 38.2% of consecutive reads are < 4 min apart | not identified | 0.028 [-0.083, 0.140] | inconclusive (count effect -0.061 [-0.114, -0.008]) |

Bootstrap draws of the primary stage-2 parameters (500 rows; columns alpha, eta, rho, beta, log_lam_q0, log_tau,
log_sigma_lam) are in `results/ext_calib/v3/bootstrap_params.csv` for ext_stoch's U4 uncertainty set. They are
**creator-revealed** draws, conditional on early_drop = 0.16 and steady = 0.9, and they are not viewer parameters.

### 5.8 Round-1 heatmap summary (fixed). `results/ext_calib/heatmap_sponsor.csv`, data/videos_big.jsonl
The mechanical Spearman (-0.29) and the video-level Wilcoxon tests are removed. On 817 first reads with full
2-min windows (85 channels; interior reads only, a selected subset):
* Inside versus 2 min before: 46 of 85 channel medians are positive, sign-test p = 0.52. The cluster-bootstrap CI
  of the mean difference is [0.011, 0.040].
* Inside versus 2 min after: 78 of 85, p = 2.8e-16. The CI is [0.095, 0.143]. The "after" window contains the
  landing spike.
* The properly defined correlation between the dip and the level 1 min after is 0.052 (p = 0.13, assumes
  independent videos). This is a null.
The round-2 placebo design (§5.2) replaces this analysis.

## 6. Figures (`figs/ext_calib/v3/`)
* `fig1_placements.png`: first-read position histogram by regime; regime shares by genre; chapter alignment
  against the permutation benchmark.
* `fig2_avoidance_profile.png`: replay level around reads versus both placebo types (primary sample).
* `fig3_avoidance_mechanisms.png`: placebo-controlled rho / eta / phi coefficients, the real-only alpha elasticity (not placebo-controlled) and its real-minus-placebo version.
* `fig4_choice_mechanisms.png`: look-ahead coefficient under the three constructions with negative controls;
  chapter coefficient three ways.
* `fig5_lamq0_sensitivity.png`: lambda*q0 across the retention grid.

## 7. Creator belief versus viewer behaviour
* **Creator belief and practice** (sections 5.1, 5.3, 5.4): regime shares, positions, chapter alignment, and
  every stage-1 and stage-2 parameter, including alpha, eta, rho and lambda*q0 from the choice model. These reflect
  sponsor contracts, editing habits and channel conventions. Mid-roll ads are placed by YouTube's system or by the
  creator under different incentives.
* **Viewer behaviour** (section 5.2 only): the placebo-controlled dip and landing spike. This is replay intensity,
  normalised per video, in bins of duration/100. It shows that viewers seek past sponsor reads, and it gives signs
  and relative sizes. It does not show how many viewers leave the video, so it does not calibrate q0 or the
  absolute size of any mechanism.

## 8. Limitations
* The avoidance sample is 2,140 reads (primary) or 2,785 (extended), not >= 3,000. The 20 s / 2-bin minimum
  removes 37% of reads.
* The heatmap measures replays, not retention. A dip can mean skipping or simply fewer rewatches.
* Chapter boundaries are endogenous. No eta verdict is possible without transcript topic shifts (round 3).
* The structural fit depends on the guessed retention curve. Only lambda*q0 is identified, and it moves 3.3x
  with steady.
* The non-primary constructions of the structural model have B = 200, not 500. Bootstrap replicates are
  warm-started at the full-sample optimum; the 16-replicate cold multi-start check (section 4) found gaps of at most 0.25 log-lik.
* The negative-control structural alpha under sym is -0.083 (CI excludes 0), so the symmetric operator is
  slightly non-neutral.
* The negative control (pseudo-reads in videos without segments) has no landing spike, so it tests the mask and
  sym operators but cannot detect spike contamination of the nomask feature.
* rho > 0 in the choice model is labelled "supported" in `param_evidence.csv`, but the negative control (random
  pseudo-reads at the real position distribution) also puts rho at the 0.99 bound. It reflects the position
  distribution under the guessed retention curve, not a content-related mechanism.
* The sample is selected: hand-picked popular channels, and videos must have a heatmap (see the scale track's audit).
* Stage 1 covers only the first read. Later reads enter only the descriptive and avoidance analyses.

## 9. Reproduce
```
# run from the repository root
.venv/bin/python -W ignore src/ext_calib_v3.py          # full run, about 45 min on 4 processes (bootstrap 2,313 s)
.venv/bin/python -W ignore src/ext_calib_v3.py quick    # everything except the stage-2 bootstrap (reuses bootstrap_all.csv), 274 s
.venv/bin/python -W ignore src/ext_calib.py heatmap     # round-1 heatmap summary (section 5.8), if needed
```
The `quick` command was run end to end on the final code (log: `results/ext_calib/v3/log_driver_quick.txt`). The
bootstrap log is `log_boot.txt`.

## 10. Paragraph for the report (about 250 words)

To ground the viewer model, we used two sources of real data from the v3 snapshot (7,500 videos, 214 channels).
The first is where creators place sponsor reads. Of 3,780 first reads (178 channels), 59.5% [52.9, 66.4] start
mid-video, 19.7% in the first minute and 20.8% in the last minute. Short videos favour end-rolls (36.5% for 8-15
min versus 10.1% for 25-60 min), and channel habit dominates: 82% of videos follow their channel's usual regime,
against 60% by chance. A two-stage choice model fitted to the 2,250 mid-video reads needs a positive position
discount (rho = 0.73 [0.59, 0.86]). The cliffhanger effect is either absent or tiny. Its estimate depends on how
the look-ahead feature is built (0.04 with a symmetric feature, about 0 with a masked one, 0.45 without masking),
and every version is far below the assumed alpha = 1.5. Chapter alignment is strong, but it is mostly the chapter
creators add where content resumes after the read, so it cannot support eta. These are creator beliefs, not viewer
behaviour. The second source is how viewers react. Against placebo windows in the same videos, the replay level
inside 2,140 sponsor reads (152 channels) is 14 log points lower [-0.20, -0.09], and a landing spike of +0.29
follows each read: viewers skip sponsor reads. We could not detect that this avoidance shrinks later in the video
or at chapter breaks, or grows after a recent read; the test for strong following content cannot be separated
from the skipping itself. Only lambda*q0 is identified (0.88, and
it varies 3.3x with the guessed retention curve), so we treat the report's parameter values as assumptions and test
our conclusions for sensitivity to them.

## 11. For the video script (2-3 sentences)

Using 7,500 real videos, we checked our assumptions against what creators and viewers actually do. Viewers clearly
skip sponsor reads: the replay level drops about 14% inside a read and spikes right after it. But the data does not
back up our "cliffhanger" assumption, and the apparent link to chapter breaks is mostly an editing artefact, so our
headline numbers depend on assumptions the data cannot yet confirm.
