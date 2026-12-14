"""ext_calib round 2 driver (v3 snapshot data/v3/snapshot_r2.jsonl).

    python src/ext_calib_v3.py            # everything (~40-60 min with 4 processes; the bootstrap dominates)
    python src/ext_calib_v3.py quick      # everything except the choice-model bootstrap (reuses bootstrap_all.csv)

Steps: A descriptive (ext_calib_v3desc), B avoidance (ext_calib_v3avoid), C choice model (ext_calib_v3choice:
build, fits, bootstrap, CV, tables), D evidence table + figures (ext_calib_v3report).
All outputs: results/ext_calib/v3/ and figs/ext_calib/v3/.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys, pathlib, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import ext_calib_v3data as D
import ext_calib_v3desc, ext_calib_v3avoid, ext_calib_v3choice as C, ext_calib_v3report as R

if __name__ == "__main__":
    quick = len(sys.argv) > 1 and sys.argv[1] == "quick"
    D.OUT.mkdir(parents=True, exist_ok=True); D.FIG.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for name, f in (("A descriptive", ext_calib_v3desc.main), ("B avoidance", ext_calib_v3avoid.main),
                    ("C build", C.build), ("C fits", C.fits)):
        print(f"== {name}", flush=True); f(); print(f"   {time.time() - t0:.0f} s", flush=True)
    if not quick or not (D.OUT / "bootstrap_all.csv").exists():
        print("== C bootstrap", flush=True); C.boot(); print(f"   {time.time() - t0:.0f} s", flush=True)
    for name, f in (("C cv", C.cv), ("C tables", C.tables), ("D evidence", R.evidence),
                    ("D figures", lambda: [g() for g in (R.fig1, R.fig2, R.fig3, R.fig4, R.fig5)])):
        print(f"== {name}", flush=True); f(); print(f"   {time.time() - t0:.0f} s", flush=True)
