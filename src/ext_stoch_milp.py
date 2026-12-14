"""Round 2, task A: MILP baseline repair for ext_stoch (and the shared protocol used by ext_flow_v2.py).

Protocol (directive round_1.json, issue 1): every MILP runs in a FRESH Python subprocess (one solve per process),
at most 2 at a time, under `caffeinate -i -s` so the laptop cannot sleep mid-solve. The child records
  wall_s       perf_counter() around scipy.optimize.milp (mach_absolute_time: does NOT advance while the Mac sleeps)
  cont_s       CLOCK_MONOTONIC_RAW delta (advances during sleep, like the clocks HiGHS uses)
  sleep_s      cont_s - wall_s  (time the machine was asleep during the solve)
  status, message, mip_gap, mip_dual_bound, mip_node_count, load averages before/after.
The parent asserts: status == 1 (limit reached)  =>  wall_s >= 0.98 * limit. A violating job is rerun once;
if it violates again the driver raises after writing the CSV.

    python src/ext_stoch_milp.py exact        # 54 small instances -> results/ext_stoch/v2/exact_small_v2.csv
    python src/ext_stoch_milp.py one '<json>' # (internal) one job, prints one JSON line
"""
import sys, os, json, time, pathlib, subprocess, shutil
from concurrent.futures import ThreadPoolExecutor
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
PY = sys.executable
OUT = ROOT / "results" / "ext_stoch" / "v2"
PAR = 2


# ---------------------------------------------------------------- child side
class Clock:
    def __enter__(self):
        self.p0 = time.perf_counter(); self.c0 = time.clock_gettime(time.CLOCK_MONOTONIC_RAW)
        self.l0 = os.getloadavg()[0]; return self

    def __exit__(self, *a):
        self.wall = time.perf_counter() - self.p0
        self.cont = time.clock_gettime(time.CLOCK_MONOTONIC_RAW) - self.c0
        self.l1 = os.getloadavg()[0]

    def rec(self):
        return dict(wall_s=self.wall, cont_s=self.cont, sleep_s=self.cont - self.wall, load_before=self.l0, load_after=self.l1)


def res_fields(res):
    return dict(status=int(res.status), message=str(res.message), mip_gap=float(getattr(res, "mip_gap", np.nan) or np.nan),
                mip_dual_bound=float(getattr(res, "mip_dual_bound", np.nan) if getattr(res, "mip_dual_bound", None) is not None else np.nan),
                mip_node_count=int(getattr(res, "mip_node_count", -1) or -1), has_x=res.x is not None)


def patch_milp(store):
    """Wrap scipy.optimize.milp so the caller's solver function is timed by Clock and its result kept."""
    import scipy.optimize as so
    orig = so.milp

    def wrapped(*a, **k):
        with Clock() as c:
            r = orig(*a, **k)
        store.append((c.rec(), r))
        return r
    so.milp = wrapped
    return orig


def child_stoch(job):
    sys.path.insert(0, str(HERE))
    store = []
    patch_milp(store)
    import ext_stoch as es
    from model import load_videos
    vi, T, S, kind, limit = job["vidx"], job["T"], job["S"], job["kind"], job["limit"]
    v = load_videos()[vi]
    sc = es.Scen(v, es.draw_params(np.random.default_rng([3, vi, T, S]), S, T=T))
    K = es.budget(sc.insts[0])
    Fstar = es.scenario_dp(sc, K)[2]
    agg = es.make_agg(kind, sc, Fstar)
    m = es.solve_milp_scen(sc, K, kind, time_limit=limit)
    clk, res = store[-1]
    mv = agg(es.eval_plan(sc, m["plan"])) if m["plan"] is not None else np.nan
    sc2 = es.Scen(v, es.draw_params(np.random.default_rng([3, vi, T, S]), S, T=T))     # fresh cache: time B&B incl. DPs
    with Clock() as cb:
        b = es.solve(sc2, K, kind, ls=False)
    sc3 = es.Scen(v, es.draw_params(np.random.default_rng([3, vi, T, S]), S, T=T))
    with Clock() as cb0:
        b0 = es.bnb(sc3, K, kind, incumbent=[])
    # MILP dual bound in aggregator units (milp minimises -objective)
    db = -res.mip_dual_bound if getattr(res, "mip_dual_bound", None) is not None else np.nan
    return dict(video=v["id"], channel=v["channel"], vidx=vi, minutes=v["duration"] / 60, T=T, S=S, K=K, g=sc.g, objective=kind,
                time_limit=limit, milp_val=m["val"], milp_val_eval=mv, milp_bound=db, milp_nvars=m["nvars"], milp_nrows=m["nrows"],
                milp_plan=str(m["plan"]), **{"milp_" + k: v_ for k, v_ in {**clk, **res_fields(res)}.items()},
                bnb_val=b["val"], bnb_wall_s=cb.wall, bnb_nodes=b["nodes"], bnb_optimal=b["optimal"], bnb_plan=str(b["plan"]),
                bnb_cold_val=b0["val"], bnb_cold_nodes=b0["nodes"], bnb_cold_wall_s=cb0.wall, wait_and_see_bound=b["root_bound"])


def child(job):
    if job["track"] == "stoch":
        return child_stoch(job)
    sys.path.insert(0, str(HERE))
    import ext_flow_v2
    return ext_flow_v2.child(job)


# ---------------------------------------------------------------- parent side
def run_one(job):
    p = subprocess.run([PY, str(HERE / "ext_stoch_milp.py"), "one", json.dumps(job)], capture_output=True, text=True, cwd=ROOT)
    lines = [l for l in p.stdout.splitlines() if l.startswith("{")]
    if p.returncode != 0 or not lines:
        raise RuntimeError(f"job {job} failed:\n{p.stderr[-3000:]}")
    return json.loads(lines[-1])


def check(r, limit, prefix="milp_"):
    st, w = r.get(prefix + "status"), r.get(prefix + "wall_s")
    return not (st == 1 and w < 0.98 * limit)


def run_jobs(jobs, prefixes=("milp_",), log=None):
    """Run jobs (dicts with 'limit') 2 at a time, each in a fresh process; rerun once on an early 'limit reached'."""
    t0 = time.time()

    def go(job):
        r = run_one(job)
        ok = all(check(r, job["limit"], p) for p in prefixes if p + "status" in r)
        r["assert_ok"] = ok; r["rerun"] = False
        if not ok:
            print("EARLY STOP, rerunning:", job, {k: r.get(k) for k in r if k.endswith(("status", "wall_s", "sleep_s"))}, flush=True)
            r2 = run_one(job)
            r2["assert_ok"] = all(check(r2, job["limit"], p) for p in prefixes if p + "status" in r2); r2["rerun"] = True
            r2["first_try"] = json.dumps({k: r.get(k) for k in r if k.endswith(("status", "wall_s", "sleep_s", "message"))})
            r = r2
        msg = " ".join(f"{k}={r[k]:.1f}" if isinstance(r[k], float) else f"{k}={r[k]}" for k in r
                       if k.endswith(("status", "wall_s")) and "bnb" not in k)
        print(f"[{time.time() - t0:7.0f}s] {job.get('name', job)} {msg} ok={r['assert_ok']}", flush=True)
        return r
    with ThreadPoolExecutor(PAR) as ex:
        rows = list(ex.map(go, jobs))
    return rows


def exact():
    import pandas as pd
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    vids = sorted(rng.choice(168, 3, replace=False).tolist())          # same 3 videos as round 1
    jobs = [dict(track="stoch", vidx=int(vi), T=T, S=S, kind=kind, limit=120.0, name=f"stoch v{vi} T{T} S{S} {kind}")
            for vi in vids for T in (25, 40, 50) for S in (5, 10, 20) for kind in ("exp", "regret")]
    # interleave long and short jobs
    jobs.sort(key=lambda j: -j["T"] * j["S"])
    jobs = [j for pair in zip(jobs[:27], jobs[27:][::-1]) for j in pair]
    rows = run_jobs(jobs)
    df = pd.DataFrame(rows).sort_values(["vidx", "objective", "T", "S"])
    df["rel_diff"] = (df.bnb_val - df.milp_val_eval) / df.milp_val_eval.abs()
    df["same_plan"] = df.bnb_plan == df.milp_plan
    df.to_csv(OUT / "exact_small_v2.csv", index=False)
    bad = df[~df.assert_ok]
    print(f"exact_small_v2: {len(df)} jobs, status==1 with wall < 0.98*limit: {len(bad)}")
    assert len(bad) == 0, bad
    assert ((df.milp_status != 1) | (df.milp_wall_s >= 0.98 * df.time_limit)).all()


def diagnose():
    """Evidence for the root cause: (1) sleep events in the round-1 window from `pmset -g log`; (2) the stop-time
    clusters in the round-1 CSVs; (3) a same-process test: two hard MILPs solved back to back in ONE process with a
    10 s limit each (if HiGHS's clock leaked across solves the second would stop early)."""
    import pandas as pd, re
    OUT.mkdir(parents=True, exist_ok=True)
    log = subprocess.run(["pmset", "-g", "log"], capture_output=True, text=True).stdout.splitlines()
    ev = []
    for l in log:
        m = re.match(r"^(2026-12-12 (2[0-3]:\d\d:\d\d)) [-+]\d{4} (Sleep|Wake|DarkWake)\s+\t(.*)$", l)
        if m and "21:30:00" <= m.group(2) <= "22:59:59":
            dur = re.search(r"(\d+) secs", m.group(4))
            ev.append(dict(time=m.group(1), event=m.group(3), reason=m.group(4)[:90], secs=int(dur.group(1)) if dur else np.nan))
    pd.DataFrame(ev).to_csv(OUT / "sleep_events_round1.csv", index=False)
    old = pd.read_csv(ROOT / "results" / "ext_stoch" / "exact_small.csv")
    early = old[(old.milp_status == 1) & (old.milp_s < 0.98 * 120)]
    cl = early.milp_s.round(0).value_counts().sort_index()
    fl = pd.read_csv(ROOT / "results" / "ext_flow" / "scaling_flow.csv")
    fe = fl[(fl.flow_milp_status == 1) & (fl.flow_milp_s < 0.98 * 60)]
    # same-process test
    sys.path.insert(0, str(HERE))
    import ext_stoch as es
    from model import load_videos
    v = load_videos()[85]
    same = []
    for rep in range(2):
        sc = es.Scen(v, es.draw_params(np.random.default_rng([3, 85, 50, 20]), 20, T=50))
        m = es.solve_milp_scen(sc, es.budget(sc.insts[0]), "exp", time_limit=10.0)
        same.append(m["time"])
    with open(OUT / "milp_diagnosis_evidence.txt", "w") as f:
        f.write(f"round-1 exact_small.csv: {len(early)} of {len(old)} runs have status 1 with milp_s < 0.98*120\n")
        f.write("stop times (s, rounded) -> count:\n" + cl.to_string() + "\n")
        f.write(f"round-1 scaling_flow.csv: {len(fe)} flow-MILP runs with status 1 and time < 0.98*60: "
                + ", ".join(f"{r.video} T={r.T} {r.flow_milp_s:.1f}s" for r in fe.itertuples()) + "\n")
        f.write(f"sleep events 21:30-23:00 on 2026-12-12 (pmset): {len(ev)}; Sleep entries: "
                + ", ".join(f"{e['time'][11:]} ({e['secs']:.0f}s)" for e in ev if e['event'] == 'Sleep') + "\n")
        f.write(f"same-process test: two consecutive 10 s-limit solves (T=50, S=20) in one process took {same[0]:.2f} s and {same[1]:.2f} s\n")
        f.write(f"clocks: python perf_counter = {time.get_clock_info('perf_counter').implementation}; "
                "HiGHS (scipy _highspy/_core .so) imports std::chrono::steady_clock::now and system_clock::now\n")
    print(open(OUT / "milp_diagnosis_evidence.txt").read())


if __name__ == "__main__":
    if sys.argv[1] == "diagnose":
        diagnose(); sys.exit()
    if sys.argv[1] == "one":
        r = child(json.loads(sys.argv[2]))
        print(json.dumps(r, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    elif sys.argv[1] == "exact":
        if shutil.which("caffeinate") and not os.environ.get("CAFFEINATED"):
            os.execvpe("caffeinate", ["caffeinate", "-i", "-s", PY, __file__, "exact"], {**os.environ, "CAFFEINATED": "1"})
        exact()
