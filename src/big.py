"""Rerun the main benchmark on the large dataset (data/videos_big.jsonl, ~3,500 videos, 13 genres).

Output: results/big_bench.csv (one row per video x method) and results/big_videos.csv (one row per video).
Usage: python src/big.py
"""
import sys, pathlib, json
import numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from model import *
from experiments import budget, LAM

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def one(v):
    try:
        inst = build(v, Params()); K = budget(inst)
    except Exception:
        return [], None
    none = evaluate(inst, [], LAM)
    ads, _ = solve_dp(inst, K, LAM)
    if not ads:
        return [], None
    opt = evaluate(inst, ads, LAM)
    plans = {"Optimal (DP)": ads, "Same number, evenly spaced": even_spacing(inst, len(ads)),
             "Every 4 minutes": even_spacing(inst, K, every_min=4),
             "Chapter breaks": chapter_breaks(inst, len(ads)) if inst.chapters else None,
             "Lowest-interest moments": interest_valleys(inst, len(ads)), "Greedy": greedy(inst, K, LAM)}
    rows = []
    for name, p in plans.items():
        if p is None:
            continue
        e = evaluate(inst, p, LAM)
        rows.append(dict(video=v["id"], channel=v["channel"], genre=v.get("genre"), minutes=inst.duration / 60, K=K,
                         method=name, n_ads=len(p), pct_opt=100 * e["obj"] / opt["obj"], impressions=e["impressions"],
                         watch_loss_pct=100 * (1 - e["watch"] / none["watch"])))
    ch = set(inst.chapters)
    near = sum(any(abs(a - c) <= 1 for c in ch) for a in ads) / len(ads) if ch else np.nan
    I = inst.interest
    info = dict(video=v["id"], channel=v["channel"], genre=v.get("genre"), minutes=inst.duration / 60,
                views=v.get("views"), n_chapters=len(v.get("chapters") or []), has_sponsor=bool(v.get("sponsor")),
                n_ads=len(ads), ads_at_chapter=near, interest_sd=float(np.std(I)),
                peakiness=float(np.mean(I > I.mean() + 2 * I.std())),
                gain_vs_even=100 * (opt["impressions"] / max(1e-9, evaluate(inst, even_spacing(inst, len(ads)), LAM)["impressions"]) - 1))
    return rows, info


if __name__ == "__main__":
    vids = load_videos(ROOT / "data" / "videos_big.jsonl")
    with Pool() as pool:
        out = pool.map(one, vids, chunksize=20)
    rows = [r for rs, _ in out for r in rs]
    infos = [i for _, i in out if i]
    pd.DataFrame(rows).to_csv(RES / "big_bench.csv", index=False)
    pd.DataFrame(infos).to_csv(RES / "big_videos.csv", index=False)
    print(len(infos), "videos analysed")
