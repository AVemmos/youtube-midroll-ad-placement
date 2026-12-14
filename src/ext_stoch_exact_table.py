"""Summarise results/ext_stoch/v2/exact_small_v2.csv (scenario MILP vs B&B) into the notes table.

    python src/ext_stoch_exact_table.py   -> results/ext_stoch/v2/exact_small_v2_table.csv (+ markdown and key numbers on stdout)
"""
import pathlib
import numpy as np, pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "ext_stoch" / "v2"


def main():
    d = pd.read_csv(OUT / "exact_small_v2.csv")
    assert ((d.milp_status != 1) | (d.milp_wall_s >= 0.98 * d.time_limit)).all(), "truncated time-out present"
    rows = []
    for (T, S), g in d.groupby(["T", "S"]):
        r = dict(T=T, S=S)
        for obj, lab in [("exp", "exp"), ("regret", "regret")]:
            h = g[g.objective == obj]
            r[f"milp_median_wall_s_{lab}"] = h.milp_wall_s.median()
            r[f"milp_proved_{lab}"] = int((h.milp_status == 0).sum())
            r[f"n_{lab}"] = len(h)
            r[f"milp_median_gap_pct_{lab}"] = 100 * h.milp_mip_gap.median()
            r[f"bnb_median_wall_s_{lab}"] = h.bnb_wall_s.median()
            r[f"bnb_max_nodes_{lab}"] = int(h.bnb_nodes.max())
        rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "exact_small_v2_table.csv", index=False)
    print("| T | S | objective | MILP median wall s | MILP proved optimal | median final MIP gap | B&B median s (incl. DPs) | B&B max nodes |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['T']} | {r['S']} | exp / regret | {r['milp_median_wall_s_exp']:.1f} / {r['milp_median_wall_s_regret']:.1f} | "
              f"{r['milp_proved_exp']}/{r['n_exp']} / {r['milp_proved_regret']}/{r['n_regret']} | "
              f"{r['milp_median_gap_pct_exp']:.2g}% / {r['milp_median_gap_pct_regret']:.2g}% | "
              f"{r['bnb_median_wall_s_exp']:.3f} / {r['bnb_median_wall_s_regret']:.3f} | {r['bnb_max_nodes_exp']} / {r['bnb_max_nodes_regret']} |")
    p, to = d[d.milp_status == 0], d[d.milp_status == 1]
    print(f"\nN runs {len(d)}; videos {d.video.nunique()}, channels {d.channel.nunique()}")
    print("proved by T:", p.groupby("T").size().to_dict(), "of", d.groupby("T").size().to_dict())
    print(f"proved runs: max |rel diff| B&B vs MILP {p.rel_diff.abs().max():.2e}; same plan {int(p.same_plan.sum())}/{len(p)}")
    imp = (to.bnb_val - to.milp_val_eval) / to.milp_val_eval
    print(f"time-outs {len(to)}: min wall {to.milp_wall_s.min():.3f} s; B&B >= incumbent on {int((imp >= -1e-12).sum())}/{len(to)}; "
          f"mean {100*imp.mean():.2f}%, max {100*imp.max():.2f}% better")
    print(f"B&B: optimal {int(d.bnb_optimal.sum())}/{len(d)}; wall median {d.bnb_wall_s.median():.3f} s, max {d.bnb_wall_s.max():.3f} s; "
          f"cold start same value {int(np.isclose(d.bnb_cold_val, d.bnb_val, rtol=1e-12).sum())}/{len(d)}")
    print(f"load before solve: median {d.milp_load_before.median():.1f}, max {d.milp_load_before.max():.1f}; "
          f"max sleep during solve {d.milp_sleep_s.max():.2e} s; reruns {int(d.rerun.sum())}")


if __name__ == "__main__":
    main()
