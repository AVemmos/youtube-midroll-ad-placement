# Why round-1 scenario MILPs stopped "at the time limit" long before 120 s

Evidence file: `milp_diagnosis_evidence.txt` and `sleep_events_round1.csv` (both written by
`src/ext_stoch_milp.py diagnose`). New runs: `exact_small_v2.csv` (`src/ext_stoch_milp.py exact`).

## Symptom
In `results/ext_stoch/exact_small.csv` (the round-1 re-run), 24 of 54 runs have `milp_status = 1` with a
recorded time below 0.98 x 120 s. Their recorded times form clusters: 14 s (6 runs), 27 s, 46 s, 72 s (8 runs),
86-87 s (8 runs). Unrelated videos, sizes and objectives that ran at the same time stopped at the same recorded
durations. `results/ext_flow/scaling_flow.csv` has one such run as well (scwlR0QHGOk, T=200, 6.8 s under a 60 s limit).

## Root cause: the laptop slept during the run, and the two clocks disagree about sleep
* `pmset -g log` shows the machine entering sleep repeatedly while the round-1 jobs ran on 2026-12-12:
  22:04:38 (136 s), 22:13:22 (47 s), 22:14:54 (14 s), 22:18:30 (461 s), 22:27:02 (399 s), 22:35:42 (126 s), with short
  DarkWakes in between. `exact_small.csv` was written at 22:41. While the machine sleeps, every process is frozen.
* The recorded times come from Python's `time.perf_counter()`, which is `mach_absolute_time()` on macOS and does
  **not** advance during sleep. HiGHS checks its time limit with `std::chrono` clocks (the scipy `_highspy` module
  imports `system_clock::now` and `steady_clock::now`). The wall clock does advance during sleep.
* So a solve that had run for 86 s of awake time when the Mac slept for 461 s saw more than 120 s elapsed on its
  first check after waking. It returned "time limit reached" with a recorded time of 86 s. Every solve running at
  that moment stopped at the same wake-up, which explains why the recorded durations cluster.
* The alternative explanation in the directive, a time budget shared between solves in one process, was tested and
  ruled out. Two consecutive solves with a 10 s limit in the same process (T=50, S=20) took 10.02 s and 10.02 s.
* The cause was not reproduced directly, because that would mean putting a shared machine to sleep on purpose. The
  evidence is circumstantial but consistent: the sleep log, the clock semantics, the clustering, and the clean rerun below.

## Fix and rerun (protocol)
Every MILP now runs in a fresh subprocess (one solve per process), at most 2 at a time, under `caffeinate -i -s`.
The child records `perf_counter` and `CLOCK_MONOTONIC_RAW` time. Their difference (`milp_sleep_s`) measures any sleep.
It also records `res.status`, `res.message`, the MIP gap, the dual bound, the node count and the load average.
The driver asserts that `status == 1` implies wall time >= 0.98 x limit, and reruns a job once if it does not.

Result (`exact_small_v2.csv`, 54 runs; 3 videos from 3 channels of the round-1 set; second run, 2026-12-13 06:15-06:53):
23 proved optimal and 31 hit the limit. All 31 time-outs ran at least 120.005 s, and the message is
"Time limit reached (HiGHS Status 13)" in every one. The maximum sleep during any solve was 1.5e-5 s, and no rerun was
needed. The machine was shared with other workers: the 1-min load average at solve start had a median of 6.4 and a
maximum of 8.3 on 10 cores (first round-2 run: median 7.4, maximum 25.1; 22 proved, 32 time-outs, also all genuine).
Timings are therefore not "quiet", but every time-out is genuine.
