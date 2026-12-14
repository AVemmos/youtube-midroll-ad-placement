## A0. LP exactness (round 1, lp_exactness.csv): 168 videos, 14 channels, T=100, K=budget

- max |LP - solve_dp| = 3.55e-15; max |LP - evaluate(LP path)| = 8.88e-15; max |Bellman graph DP - solve_dp| = 3.55e-15
- LP vertex is a single path on 168/168; same plan as solve_dp on 168/168; nodes median 377, arcs median 10753

## A. Scaling, same run (scaling_v2.csv = scaling_fast_v2.csv + milp_runs_v2.csv), K=3

videos: 6, channels: 6
| T | arcs | max abs err LP/DP | DP py s | DP vec s | Bellman s | flow LP s | flow MILP s (status 1 / n) | McCormick s (status 1 / n) |
|---|---|---|---|---|---|---|---|---|
| 25 | 447 | 2.7e-15 | 0.0007 | 0.00005 | 0.00016 | 0.0020 | 0.16 (0/6) | 0.15 (0/6) |
| 50 | 1697 | 3.6e-15 | 0.0025 | 0.00008 | 0.00031 | 0.0047 | 1.23 (0/6) | 0.97 (0/6) |
| 100 | 6766 | 5.3e-15 | 0.0097 | 0.00017 | 0.00072 | 0.0149 | 1.17 (0/6) | 31.13 (1/6) |
| 150 | 15026 | 8.9e-15 | 0.0222 | 0.00032 | 0.00132 | 0.0343 | 1.38 (0/6) | 60.01 (6/6) |
| 200 | 26775 | 3.6e-15 | 0.0401 | 0.00051 | 0.00199 | 0.0638 | 1.99 (0/6) | - |
| 400 | 106192 | 1.2e-14 | 0.1575 | 0.00196 | 0.00602 | 0.3190 | - | - |

T=100 same-run ratios: McCormick/flow LP median 2248.8x (min 1743.6, max 3460.8); flow LP / vectorised DP median 85.5x; flow LP / pure-Python DP median 1.53x; flow LP / Bellman on graph median 20.7x
flow MILP equals DP (status 0 rows): 30/30; McCormick equals DP (status 0 rows): 16/17

MILP protocol check: 110 runs, status 1 = 22, all with wall >= 0.98*limit: True; max sleep during a solve 0.000 s; load average during runs median 4.5 (max 6.0); reruns 0

## B. Lagrangian of the ad budget: algorithmic cost (lagr_cost.csv, 168 videos, 14 channels)

- OPT(n) concave in n on n=0..8: 168/168; on n=0..n_max: 168/168; zero duality gap (rel < 1e-9): 168/168; budget binding: 168/168
- DP cell updates: layered DP for K median 20,118; all budgets 0..max(n_max,8) median 44,148; audience-weighted Lagrangian bound (66 O(T^2) DPs) median 270,468 = 13.4x the layered DP (range 8.4-33.5x)
- same implementation (numpy): layered DP for K median 0.25 ms; one unbudgeted graph DP (one mu) 0.60 ms; layered graph DP 1.05 ms
- weighted bound relative gap: mean 9.4%, median 9.0%, min 4.3%, max 21.5% (negative result)

## C1. Watch-time cap (side_constraints_v2.csv; 168 videos, 14 channels x 3 eps)

reference optimum source: ranked-path proof: 486, none (no proof): 18

| eps | binding | method | n | median s | max s | proven optimal | matches ref | median root/bound gap |
|---|---|---|---|---|---|---|---|---|
| 0.03 | 164/168 | flow_lp_bound | 168 | 0.130 | 1.50 | - | - | 1.02% |
| 0.03 | 164/168 | lagrangian_dp_repair | 168 | 0.059 | 0.27 | 4/168 | 28/167 | 2.07% (dual-primal) |
| 0.03 | 164/168 | lagrangian_ranked_paths | 168 | 0.151 | 4.03 | 167/168 | 167/167 | - |
| 0.03 | 164/168 | flow_milp | 8 | 15.411 | 30.31 | 8/8 | 7/8 | 1.48% |
| 0.03 | 164/168 | mccormick | 8 | 3.972 | 19.00 | 8/8 | 8/8 | 28.10% |
| 0.05 | 142/168 | flow_lp_bound | 168 | 0.124 | 1.33 | - | - | 0.31% |
| 0.05 | 142/168 | lagrangian_dp_repair | 168 | 0.058 | 0.34 | 26/168 | 56/163 | 0.63% (dual-primal) |
| 0.05 | 142/168 | lagrangian_ranked_paths | 168 | 0.127 | 4.25 | 163/168 | 163/163 | - |
| 0.05 | 142/168 | flow_milp | 8 | 12.881 | 42.09 | 8/8 | 8/8 | 0.25% |
| 0.05 | 142/168 | mccormick | 8 | 32.261 | 60.01 | 7/8 | 8/8 | 29.92% |
| 0.08 | 83/168 | flow_lp_bound | 168 | 0.099 | 0.99 | - | - | 0.00% |
| 0.08 | 83/168 | lagrangian_dp_repair | 168 | 0.009 | 0.20 | 85/168 | 104/156 | 0.00% (dual-primal) |
| 0.08 | 83/168 | lagrangian_ranked_paths | 168 | 0.055 | 5.61 | 156/168 | 156/156 | - |
| 0.08 | 83/168 | flow_milp | 8 | 14.054 | 57.26 | 8/8 | 8/8 | 0.04% |
| 0.08 | 83/168 | mccormick | 8 | 60.010 | 60.03 | 0/8 | 2/8 | 37.34% |
- MILP subsample (8 videos x 3 eps) lagrangian_ranked_paths: median 0.14 s, proven optimal 24/24, matches reference 24/24
- MILP subsample (8 videos x 3 eps) lagrangian_dp_repair: median 0.07 s, proven optimal 2/24, matches reference 8/24
- MILP subsample (8 videos x 3 eps) flow_milp: median 14.68 s, proven optimal 24/24, matches reference 23/24, status 1 (time limit) 0
- MILP subsample (8 videos x 3 eps) mccormick: median 32.26 s, proven optimal 15/24, matches reference 18/24, status 1 (time limit) 9
- flow-MILP root LP (z relaxed, f <= U z) vs plain flow LP + watch row: max rel. diff 6.6e-16 on 24 instances (the linking rows add nothing at the root)

## C2. Sponsor read in window (formulation demo; side_constraints_v2.csv, 125 videos, 13 channels)

- flow LP integral and equal to evaluate_joint: 125/125; McCormick MILP (8 videos): median 60.0 s, status 1 6/8, proven 2/8, matches flow optimum 2/8, median root LP gap 37.6%

 window_min  mult  videos  channels  max_abs_err  gain_vs_creator_mean  gain_vs_creator_max  moved  mean_abs_shift_slots  cost_of_read_mean
        1.0   1.0     125        13          0.0               0.00539              0.03639  0.888                 2.528           -0.03327
        1.0   1.5     125        13          0.0               0.00788              0.05507  0.912                 2.888           -0.02618
        1.0   2.0     125        13          0.0               0.01056              0.07390  0.928                 3.040           -0.01943
        3.0   1.0     125        13          0.0               0.00798              0.05351  0.928                 6.208           -0.03598
        3.0   1.5     125        13          0.0               0.01235              0.08599  0.944                 5.768           -0.03086
        3.0   2.0     125        13          0.0               0.01702              0.11885  0.960                 6.624           -0.02618
