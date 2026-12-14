"""ext_calib placebo: does the heatmap masking around the cut point manufacture the 'interest' effects?

Take videos with NO sponsor/self-promo read, insert a fake 1-second 'read' at a random position drawn from the
empirical distribution of real read positions (t/T, content timeline), run exactly the same cut + mask pipeline
(ext_calib_data.to_content), and fit the position-only and reduced-form logits. If the masking created the
chapter / interest-ahead / interest-now effects, they would show up here too. Under the null they should be ~0.

    python src/ext_calib_placebo.py      -> results/ext_calib/placebo.csv
"""
import sys, json, pathlib
import numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from model import build, Params, ROOT
import ext_calib_data as DATA
import ext_calib_models as M

OUT = ROOT / "results" / "ext_calib"


def placebo_arrays(seed=7, reps=1):
    rng = np.random.default_rng(seed)
    real = pd.read_csv(OUT / "placements.csv")
    real = real[(real["sample"] == "sponsor") & (real.timeline == "content")]
    fr = real.choice_time_s.to_numpy() / (real.timeline_min.to_numpy() * 60)
    vids = [json.loads(l) for l in open(ROOT / "data" / "videos_big.jsonl")]
    vids = [v for v in vids if not any(s.get("category") in ("sponsor", "selfpromo") for s in v.get("sponsor") or [])]
    rows, A = [], []
    for v in vids:
        for r in range(reps):
            D = float(v["duration"])
            if D < 181:
                continue
            p = float(np.clip(rng.choice(fr), 0, 1)) * (D - 1)
            fake = dict(v, sponsor=[dict(start=p, end=p + 1.0, category="sponsor")])
            nv, cmap, _ = DATA.to_content(fake)
            inst = build(nv, Params(T=100))
            al = np.where(inst.allowed)[0]
            c = int(min(max(int(round(cmap(p) / inst.dt)), al[0]), al[-1]))
            A.append(DATA.video_arrays(inst))
            rows.append(dict(video=v["id"], channel=v["channel"], genre=v.get("genre"), c=c, frac=c / 100))
    df = pd.DataFrame(rows)
    X = {n: np.stack([a[n] for a in A]) for n in ("I", "ahead", "chap", "allowed", "m", "D", "dt")}
    X["D"], X["dt"] = X["D"][:, 0], X["dt"][:, 0]
    X["c"] = df.c.to_numpy()
    return df, X


def main():
    df, X = placebo_arrays()
    g = df.channel.astype("category").cat.codes.to_numpy(); ng = g.max() + 1
    out = {}
    rows = []
    for kind in ("uniform", "pos", "reduced"):
        m = M.Model(kind, kind, X); C = m.prepare(X)
        r = M.fit(m, C, g, ng)
        out[kind] = r
        if kind == "reduced":
            se, se_cl, _ = M.std_errors(m, r, C, g, ng)
            for p in ("chapter", "ahead_interest", "interest_now"):
                j = m.names.index(p); est = r["theta"][j]
                rows.append(dict(sample="placebo (no-read videos, fake 1-s cut)", test=f"coef {p}", estimate=est,
                                 se_cluster=se_cl[j], ci95_lo=est - 1.96 * se_cl[j], ci95_hi=est + 1.96 * se_cl[j],
                                 p_value=2 * stats.norm.sf(abs(est / se_cl[j])), n=len(df), channels=ng))
    LR = 2 * (out["reduced"]["ll"] - out["pos"]["ll"])
    rows.append(dict(sample="placebo (no-read videos, fake 1-s cut)", test="reduced vs pos LR (df=3)", estimate=LR,
                     p_value=stats.chi2.sf(max(LR, 0), 3), n=len(df), channels=ng,
                     ll_pos=out["pos"]["ll"], ll_reduced=out["reduced"]["ll"], ll_uniform=out["uniform"]["ll"]))
    d = pd.DataFrame(rows); d.to_csv(OUT / "placebo.csv", index=False)
    print(d.to_string())


if __name__ == "__main__":
    main()
