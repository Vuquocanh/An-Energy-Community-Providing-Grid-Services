"""Q1 + Q2 on one page: the Week-12 insight card (D1), as a thin wrapper.

The figure and the tables live in the package:

    src/metrics.py   build_q1_q2_gains(...)   -> one row per member: outside option, cost, gain
    src/plotting.py  plot_q1_q2_card(...)     -> the two-panel figure
    main.py          run_q2_card(...)         -> solves R, I, C and the three Q2 steps, then plots

`python main.py --q2-card` is the documented way to reproduce it; this script is kept for the
workflow that produced the card (same defaults: d1, 420 s, gap 1e-4).
"""
from __future__ import annotations

import argparse

from main import run_q2_card

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--community", default="base")
    ap.add_argument("--day", default="d1")
    ap.add_argument("--time-limit", type=float, default=420.0)
    ap.add_argument("--big-m", type=float, default=25.0)
    ap.add_argument("--mip-gap", type=float, default=1e-4)
    a = ap.parse_args()
    run_q2_card(a.community, a.day, time_limit=a.time_limit, big_m=a.big_m, mip_gap=a.mip_gap)
