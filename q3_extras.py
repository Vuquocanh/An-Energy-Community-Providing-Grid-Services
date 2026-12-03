"""Question 3 -- supplementary runs behind three statements of the report (Section 3) that ``python main.py --q3-base``
does not produce. Every command reads ``results/<community>/q3/q3_base_prices.json``, so run ``--q3-base`` first.

    python q3_extras.py robust              the robust price rule against the minmax rule on the expected day, both
                                            readings (Section 3.2, "1 040 to 1 038 DKK/day"); one DP MILP, a few minutes
    python q3_extras.py cross --n 10        every saved price vector evaluated on another in-sample set, optimistic
                                            reading (Sections 3.2 and 3.5: 383.3 / 381.4 DKK/day, 70 % / 10 %, deficit
                                            1.41 on the N = 10 set); member LPs only, seconds
    python q3_extras.py softir              SDP^E with soft IR in expectation at N = 5 with a long time limit, started
                                            from the SDP^CVaR prices (the 7 200 s incumbent of Tables 4 and 7); 2 hours

Outputs go to the same folder under new names (``q3_extra_*``); only ``softir`` writes the two ``*_softIR_N5_long.csv``
files the report cites. Nothing written by ``--q3-base`` / ``--q3-eps`` is overwritten.

AI use: drafted with Claude (Anthropic) from the group's exploratory scripts; run and checked by the authors against
the numbers of the report.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_loader import load_community
from src.model_q2_pricing import DynamicPricingModel
from src.q3 import _benchmarks_at_theta1, solve_sdp
from src.q3_evaluate import evaluate_on_set, evaluate_prices, summarize
from src.q3_scenarios import expected_scenario, scenario_sets


def _saved_prices(out: Path) -> dict[str, np.ndarray]:
    file = out / "q3_base_prices.json"
    if not file.exists():
        raise SystemExit(f"{file} not found: run  python main.py --q3-base  first")
    return {k: np.asarray(v, dtype=float) for k, v in json.load(open(file)).items() if v is not None}


def run_robust(out: Path, community: str, day: str, margin: float, time_limit: float) -> None:
    """DP with price_rule='robust' (margins on the active multipliers, each capped at ``margin``) against the minmax
    prices of --q3-base, both evaluated on the expected scenario (theta = 1) in the optimistic and pessimistic reading."""
    com = load_community(community, day=day)
    prices = {"minmax": _saved_prices(out)["DP"]}
    m = DynamicPricingModel(com, mode="BB", benchmark_costs=_benchmarks_at_theta1(com),
                            price_bounds=DynamicPricingModel.default_price_bounds(com), price_rule="robust",
                            robust_margin=margin, mip_gap=1e-3, time_limit=time_limit).build()
    r = m.solve()
    prices["robust"] = r.hourly["posted_price"].to_numpy()
    stage = dict(m.stage2)
    print(f"robust DP: objective {r.objective:.4f} | margin pairs {stage.get('n_margin_pairs')}, at the full margin "
          f"{stage.get('n_full_margin')}, mean margin {stage.get('margin_mean', 0):.4f} DKK/kWh")
    m.m.dispose()
    rows = []
    scenario = expected_scenario(com)
    for rule, x in prices.items():
        for reading in ("optimistic", "pessimistic"):
            t = evaluate_prices(x, scenario, None, tie_break=reading, with_range=False)["totals"]
            rows.append({"price_rule": rule, "reading": reading, "community_cost": float(t["community_cost"]),
                         "exceedance_kWh": float(t["exceedance_kWh"]), "budget": float(t["budget"])})
            print(f"  {rule:7s} {reading:11s}: cost {t['community_cost']:9.3f} DKK/day | exceedance "
                  f"{t['exceedance_kWh']:7.3f} kWh | budget {t['budget']:+9.3f}")
    json.dump({"margin": margin, "objective": float(r.objective), "stage": stage,
               "prices": {k: v.tolist() for k, v in prices.items()}, "expected_day": rows},
              open(out / "q3_extra_robust.json", "w"), indent=1, default=float)
    print(f"wrote {out / 'q3_extra_robust.json'}")


def run_cross(out: Path, community: str, day: str, n: int) -> None:
    """Every price vector saved by --q3-base on the in-sample set of size ``n`` (optimistic reading)."""
    com = load_community(community, day=day)
    scenarios = scenario_sets(com, n_in=(n,), n_oos=1)[f"in_{n}"]
    rows = []
    for label, x in _saved_prices(out).items():
        df, dm = evaluate_on_set(x, scenarios, label=label, tie_break="optimistic", with_range=False, verbose=False)
        s = summarize(df, dm)
        rows.append({"label": label, "set": f"in_{n}", "cost_mean": s["cost_mean"], "violation_frequency": s["violation_frequency"],
                     "exceedance_mean_kWh": s["exceedance_mean_kWh"], "budget_mean": s["budget_mean"]})
        print(f"{label:18s} on in_{n}: expected cost {s['cost_mean']:.3f}, share of scenarios exceeding "
              f"{s['violation_frequency']:.2f}, exceedance {s['exceedance_mean_kWh']:.2f} kWh, budget {s['budget_mean']:+.2f}")
    pd.DataFrame(rows).to_csv(out / f"q3_extra_prices_on_in_{n}.csv", index=False)
    print(f"wrote {out / f'q3_extra_prices_on_in_{n}.csv'}")


def run_softir(out: Path, community: str, day: str, n: int, time_limit: float, mip_gap: float) -> None:
    """SDP^E with soft IR in expectation, long run, warm-started from the SDP^CVaR prices of --q3-base."""
    com = load_community(community, day=day)
    scenarios = scenario_sets(com, n_in=(n,), n_oos=1)[f"in_{n}"]
    warm = _saved_prices(out)[f"SDP_CVaR_N{n}"]
    res = solve_sdp(com, scenarios, "SDP_E_softIR", warm_prices=warm, mode="soft_ir", mip_gap=mip_gap,
                    time_limit=time_limit, mip_focus=1)
    print(res["row"])
    pd.DataFrame([res["row"]]).to_csv(out / f"q3_base_models_SDP_E_softIR_N{n}_long.csv", index=False)
    if res["members"] is not None:
        g = res["members"].groupby("member").agg(cost=("cost", "mean"), benchmark=("benchmark", "mean"), slack=("ir_slack", "first"))
        print(g.round(3)); print("total slack", round(float(g["slack"].sum()), 3))
        res["members"].to_csv(out / f"q3_base_members_SDP_E_softIR_N{n}_long.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("robust", "cross", "softir"))
    ap.add_argument("--community", default="base")
    ap.add_argument("--day", default="d1")
    ap.add_argument("--n", type=int, default=None, help="in-sample size: the set of 'cross' (default 10), the N of 'softir' (default 5)")
    ap.add_argument("--margin", type=float, default=0.10, help="'robust': cap of every multiplier margin (DKK/kWh)")
    ap.add_argument("--time-limit", type=float, default=None, help="MILP time limit in s ('robust' default 420, 'softir' default 7200)")
    ap.add_argument("--mip-gap", type=float, default=5e-3, help="'softir': relative MIP gap")
    args = ap.parse_args()
    folder = Path(__file__).resolve().parent / "results" / args.community / "q3"
    if args.command == "robust":
        run_robust(folder, args.community, args.day, args.margin, args.time_limit or 420)
    elif args.command == "cross":
        run_cross(folder, args.community, args.day, args.n or 10)
    else:
        run_softir(folder, args.community, args.day, args.n or 5, args.time_limit or 7200, args.mip_gap)