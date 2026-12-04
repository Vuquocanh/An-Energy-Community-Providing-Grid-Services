"""Question 3 figures (``python main.py --q3-figures``), drawn at the report's text width and saved as PDF and PNG.

    plot_q3_models_vs_baseline(dp, sdp, ...)    Fig. "models": the DP prices against the SDP prices of the reference run on
                                                the same out-of-sample days. (a) share of days above the cap, (b) daily
                                                community cost, mean and P10-P90, (c) energy above the cap against the
                                                day's reference energy (days without exceedance are not drawn).
    plot_q3_eps_frontier(summary, save_to)      realised violation against out-of-sample mean cost, one point per eps
                                                (not used in the report: the frontier is flat, see the eps table).
    plot_q3_knife_edge(hourly, pessimistic)     Fig. "knife-edge": the DP prices on the expected day. Posted price (steps);
                                                net import under the optimistic and the pessimistic reading, the hourly
                                                range over the members' best-response sets, the cap.

Conventions (W12/W13): the reference (DP) in grey, the stochastic prices in one accent colour, the pessimistic reading
in a second one, colour never the only cue (markers differ); DKK/day, kWh, kW; steps for hourly quantities; the cap
drawn as a line; the same out-of-sample days for every model; direct labels, no legend; no title inside the figure
(the caption states the observation). Label positions are tuned for the base community on d1.
"""
from __future__ import annotations

import json
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .plotting import BASELINE, GRID, INK, MUTED, _finish, _style

ACCENT, WORST = "#1c5cab", "#b3402a"        # stochastic prices / optimistic reading; pessimistic reading
MODEL_COLOR = {"DP": MUTED, "SDP_E": ACCENT, "SDP_CC": ACCENT, "SDP_CVaR": ACCENT, "SDP_CC_joint": ACCENT, "SDP_CC_hourly": "#eb6834"}
MODEL_NAME = {"DP": r"$\mathcal{DP}$, $\theta=1$", "SDP_E": r"$\mathcal{SDP}^{E}$", "SDP_CC": r"$\mathcal{SDP}^{CC}$",
              "SDP_CVaR": r"$\mathcal{SDP}^{CVaR}$", "SDP_CC_joint": "joint", "SDP_CC_hourly": "hourly"}
CM = 1 / 2.54
TEXT_W = 16.5 * CM                          # text width of the report (A4, 2.25 cm margins)
RC = {"font.size": 8.5, "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8, "pdf.fonttype": 42}


def _save(fig: plt.Figure, save_to: Path | str | None) -> plt.Figure:
    """Vector PDF for the report and a 300 dpi PNG, same stem."""
    if save_to is not None:
        path = Path(save_to)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path.with_suffix(".pdf"))
        fig.savefig(path.with_suffix(".png"), dpi=300)
    return fig


def _chrome(ax: plt.Axes, grid: str | None = "y") -> None:
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(BASELINE)
    ax.tick_params(colors=MUTED, labelcolor=INK, length=3)


def plot_q3_models_vs_baseline(dp: pd.DataFrame, sdp: pd.DataFrame, sdp_name: str = r"$\mathcal{SDP}$",
                               base_energy: float | None = None, save_to: Path | str | None = None) -> plt.Figure:
    """``dp`` / ``sdp``: one row per out-of-sample day (``q3_base_oos_<label>_optimistic.csv``), same days in both.
    ``base_energy``: reference energy of the day the DP prices are fitted to (theta = 1), drawn in panel (c)."""
    if not (dp["scenario"].to_numpy() == sdp["scenario"].to_numpy()).all():
        raise ValueError("the two price vectors must be evaluated on the same out-of-sample days")
    rows = [(sdp_name, sdp, ACCENT, "D"), (MODEL_NAME["DP"], dp, MUTED, "o")]
    with plt.rc_context(RC):
        fig, (ax1, axc, ax2) = plt.subplots(1, 3, figsize=(TEXT_W, 6.2 * CM), gridspec_kw={"width_ratios": [0.95, 0.95, 1.5]}, layout="constrained")
        fig.get_layout_engine().set(w_pad=0.08)
        # (a) days above the cap, (b) daily cost: mean (marker) and P10-P90 (line); same rows in both panels
        stats = []
        for y, (name, df, c, mk) in enumerate(rows):
            v = 100 * float(df["violated"].mean())
            cost = df["community_cost"].to_numpy()
            lo, mean, hi = np.percentile(cost, 10), cost.mean(), np.percentile(cost, 90)
            stats.append((v, lo, hi))
            ax1.barh(y, v, height=0.5, color=c)
            ax1.text(v + 1.5, y, f"{v:.0f} %", va="center", ha="left", color=c, fontweight="bold", fontsize=9)
            axc.plot([lo, hi], [y, y], color=c, lw=2.2, solid_capstyle="butt")
            axc.scatter([mean], [y], s=34, marker=mk, color=c, zorder=3, edgecolor="white", lw=0.6)
            axc.text(mean, y + 0.17, f"{mean:.1f}", ha="center", va="bottom", color=c, fontweight="bold", fontsize=8)
            axc.text(hi + 0.8, y, f"{hi:.0f}", ha="left", va="center", color=c, fontsize=8)
            axc.text(lo - 0.8, y, f"{lo:.0f}", ha="right", va="center", color=c, fontsize=8)
        ax1.set_yticks([0, 1]); ax1.set_yticklabels([r[0] for r in rows])
        ax1.set_xlim(0, max(s[0] for s in stats) * 1.3 + 1); ax1.set_ylim(-0.6, 1.6)
        ax1.set_xlabel("Days above the cap (%)")
        _chrome(ax1, grid="x"); ax1.tick_params(axis="y", length=0)
        axc.set_yticks([]); axc.set_ylim(-0.6, 1.6)
        axc.set_xlim(min(s[1] for s in stats) - 10, max(s[2] for s in stats) + 9); axc.locator_params(axis="x", nbins=3)
        axc.set_xlabel("Daily cost (DKK/day)")
        axc.text(0.5, 0.06, "mean, P10 to P90", transform=axc.transAxes, ha="center", va="center", color=MUTED, fontsize=7.5)
        _chrome(axc, grid="x"); axc.spines["left"].set_visible(False)

        # (c) energy above the cap against the day's reference energy; only the days with an exceedance are drawn
        x = dp["ref_energy_kWh"].to_numpy()
        e_dp, e_sdp = dp["exceedance_kWh"].to_numpy(), sdp["exceedance_kWh"].to_numpy()
        e_dp, e_sdp = np.where(e_dp < 1e-3, 0.0, e_dp), np.where(e_sdp < 1e-3, 0.0, e_sdp)      # solver noise is zero
        top = max(e_dp.max(), e_sdp.max(), 1e-6) * 1.07
        left = (base_energy if base_energy is not None else x[(e_dp > 0) | (e_sdp > 0)].min()) - 4.8
        if base_energy is not None:
            if (e_sdp > 0).any() and x[e_sdp > 0].min() > base_energy:
                hold = float(x[e_sdp > 0].min())              # lightest day on which the SDP prices exceed the cap
                ax2.axvspan(base_energy, hold, color=ACCENT, alpha=0.08, lw=0)
                ax2.text((base_energy + hold) / 2, 0.93 * top, r"$\mathcal{SDP}$ prices" + "\nhold the cap", color=ACCENT, ha="center", va="top", fontsize=8)
            ax2.axvline(base_energy, color=MUTED, lw=0.9, ls=":")
            ax2.text(base_energy - 0.25, 0.93 * top, r"day $\mathcal{DP}$" + "\nplans for", color=MUTED, ha="right", va="top", fontsize=8)
        ax2.scatter(x[e_dp > 0], e_dp[e_dp > 0], s=9, marker="o", facecolor="none", edgecolor=MUTED, lw=0.8, zorder=3)
        ax2.scatter(x[e_sdp > 0], e_sdp[e_sdp > 0], s=15, marker="D", color=ACCENT, lw=0, zorder=4)
        if (e_dp > 0).any():                                   # direct labels next to each cloud
            xd = np.percentile(x[e_dp > 0], 20)
            ax2.text(xd, e_dp[(e_dp > 0) & (x <= xd + 1.0)].max() + 0.06 * top, r"$\mathcal{DP}$", color=MUTED, ha="center", va="bottom", fontweight="bold")
        if (e_sdp > 0).sum() >= 2:
            k = np.argsort(e_sdp)[-2]
            ax2.text(x[k] - 1.1, e_sdp[k] + 0.02 * top, r"$\mathcal{SDP}$", color=ACCENT, ha="right", va="center", fontweight="bold")
        ax2.set_xlabel("Energy the members want (kWh/day)")
        ax2.set_ylabel("Energy above the cap (kWh/day)")
        ax2.set_xlim(left, x.max() + 0.6); ax2.set_ylim(0, top); ax2.locator_params(axis="x", nbins=5)
        _chrome(ax2)
        for ax, tag in ((ax1, "(a)"), (axc, "(b)"), (ax2, "(c)")):
            ax.text(0.0, 1.03, tag, transform=ax.transAxes, ha="left", va="bottom", fontweight="bold", fontsize=9)
        return _save(fig, save_to)


def plot_q3_eps_frontier(summary: pd.DataFrame, save_to: Path | str | None = None,
                         title: str = "A chance constraint buys cap reliability in coarse steps and keeps less than it promises") -> plt.Figure:
    opt = summary[summary["reading"] == "optimistic"].copy()
    fig, ax = plt.subplots(figsize=(6.6, 4.8), layout="constrained")
    for model, grp in opt[opt["model"].str.startswith("SDP_CC")].groupby("model"):
        grp = grp.sort_values("eps")
        c = MODEL_COLOR.get(model, INK)
        ax.plot(grp["violation_frequency"], grp["cost_mean"], "-o", color=c, ms=5, label=f"$\\mathcal{{SDP}}^{{CC}}$ {MODEL_NAME.get(model, model)}")
        for _, r in grp.iterrows():
            ax.annotate(f"ε = {r['eps']:g}", (r["violation_frequency"], r["cost_mean"]), textcoords="offset points", xytext=(5, 4), fontsize=7, color=c)
    for model in ("DP", "SDP_E"):
        sub = opt[opt["model"] == model]
        if len(sub):
            ax.scatter(sub["violation_frequency"], sub["cost_mean"], marker="s", s=45, color=MODEL_COLOR[model], zorder=4, label=MODEL_NAME[model])
    ax.set_xlabel("realised share of days with cap exceedance (100 out-of-sample days, optimistic reading)")
    ax.set_ylabel("realised mean daily cost [DKK/day]")
    ax.legend(frameon=False, fontsize=8)
    _style(ax)
    cc = opt[opt["model"].str.startswith("SDP_CC")]
    if len(cc):
        ins = ax.inset_axes([0.62, 0.55, 0.33, 0.38])
        for model, grp in cc.groupby("model"):
            ins.plot(grp["eps"], grp["violation_frequency"], "o-", ms=3, color=MODEL_COLOR.get(model, INK))
        lim = max(1e-3, cc["eps"].max(), cc["violation_frequency"].max())
        ins.plot([0, lim], [0, lim], color=BASELINE, lw=1)
        ins.set_xlabel("ε targeted", fontsize=7); ins.set_ylabel("realised", fontsize=7); ins.tick_params(labelsize=6)
        _style(ins)
    ax.set_title(textwrap.fill(title, 80), fontsize=10, loc="left")
    return _finish(fig, save_to)


def plot_q3_knife_edge(hourly: pd.DataFrame, pessimistic: pd.DataFrame, cost_opt: float, cost_pess: float,
                       save_to: Path | str | None = None) -> plt.Figure:
    """``hourly``: ``evaluate_prices(..., tie_break="optimistic", with_range=True)["hourly"]`` (import_min / import_max =
    range of the NET import over the members' best-response sets); ``pessimistic``: the same with
    ``tie_break="pessimistic"``. Every line is the net import at the meter, import - export (negative = export)."""
    T = len(hourly)
    edges = np.arange(T + 1)
    post = lambda v: np.append(np.asarray(v, dtype=float), np.asarray(v, dtype=float)[-1])   # step="post" needs T+1 values
    cap = float(hourly["cap"].iloc[0])
    net_opt = (hourly["import"] - hourly["export"]).to_numpy()
    net_pess = (pessimistic["import"] - pessimistic["export"]).to_numpy()
    over = float(np.clip(net_pess - cap, 0, None).sum())
    dkk = lambda v: f"{v:,.0f}".replace(",", " ")
    with plt.rc_context(RC):
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(TEXT_W, 9.0 * CM), sharex=True, gridspec_kw={"height_ratios": [1, 2.6]}, layout="constrained")
        ax1.step(edges, post(hourly["price"]), where="post", color=INK, lw=0.9)
        ax1.set_ylabel("Posted price\n(DKK/kWh)"); ax1.set_ylim(0, float(hourly["price"].max()) * 1.1)
        ax1.text(0.25, 0.5 * float(hourly["price"].max()), r"$\mathcal{DP}$ prices", color=MUTED, ha="left", va="center")
        _chrome(ax1)

        ax2.fill_between(edges, post(hourly["import_min"]), post(hourly["import_max"]), step="post", color=ACCENT, alpha=0.13, lw=0)
        ax2.fill_between(edges, cap, post(np.maximum(net_pess, cap)), step="post", color=WORST, alpha=0.20, lw=0)
        ax2.step(edges, post(net_pess), where="post", color=WORST, lw=1.1)
        ax2.step(edges, post(net_opt), where="post", color=ACCENT, lw=1.4)
        ax2.axhline(cap, color=INK, lw=1.0, ls="--")
        ax2.axhline(0, color=BASELINE, lw=0.8)
        ax2.text(T + 0.15, cap, f"cap\n{cap:.2f} kW", va="center", ha="left", color=INK)
        ax2.text(7.25, 20.6, "pessimistic reading", color=WORST, ha="left", va="center")
        ax2.text(17.75, -6.5, "optimistic reading", color=ACCENT, ha="right", va="center")
        lo, hi = float(hourly["import_min"].min()), float(hourly["import_max"].max())
        ax2.set_ylim(lo - 1, hi + 1.5); ax2.set_yticks([-10, 0, 10, 20])
        ax2.set_ylabel("Net import at the meter (kW)\nnegative = export"); ax2.set_xlabel("Hour of day")
        ax2.set_xticks(range(0, T + 1, 3)); ax2.set_xlim(0, T)
        _chrome(ax2)
        return _save(fig, save_to)


def run_q3_figures(out: Path | str, community: str = "base", day: str = "d1") -> None:
    """All Q3 figures from the files of --q3-base / --q3-eps. The knife-edge figure re-evaluates the DP prices on the
    expected scenario in both readings (member LPs and one small MIP, seconds)."""
    out = Path(out)
    prices, base_energy = {}, None
    prices_file = out / "q3_base_prices.json"
    if prices_file.exists():
        from .data_loader import load_community
        from .q3_evaluate import evaluate_prices
        from .q3_scenarios import expected_scenario
        prices = {k: np.asarray(v, dtype=float) for k, v in json.load(open(prices_file)).items() if v is not None}
        scenario = expected_scenario(load_community(community, day=day))
        opt = evaluate_prices(prices["DP"], scenario, None, tie_break="optimistic", with_range=True)
        pess = evaluate_prices(prices["DP"], scenario, None, tie_break="pessimistic", with_range=False)
        opt["hourly"].to_csv(out / "q3_knife_edge_hourly.csv", index=False)
        pess["hourly"].to_csv(out / "q3_knife_edge_hourly_pessimistic.csv", index=False)
        ref = opt["totals"].get("ref_energy_kWh")
        base_energy = float(ref) if ref is not None and np.isfinite(float(ref)) else None
        plot_q3_knife_edge(opt["hourly"], pess["hourly"], float(opt["totals"]["community_cost"]), float(pess["totals"]["community_cost"]),
                           save_to=out / "q3_fig3_knife_edge")
        print("  wrote q3_fig3_knife_edge.pdf / .png")
    if (out / "q3_base_models.csv").exists():
        m = pd.read_csv(out / "q3_base_models.csv")   # only runs that closed the MIP gap (<= 1 %) go in the figure
        family = ("SDP_CC", "SDP_E", "SDP_CVaR")
        closed = [(int(r.N), family.index(r.model), f"{r.model}_N{int(r.N)}") for r in m.itertuples()
                  if r.model in family and pd.notna(r.gap) and r.gap <= 1e-2 and (out / f"q3_base_oos_{r.model}_N{int(r.N)}_optimistic.csv").exists()]
        if closed and (out / "q3_base_oos_DP_optimistic.csv").exists():
            N, _, label = min(closed)                 # the smallest N that closed; the chance-constrained model first
            same = [l for n, _, l in closed if n == N and l in prices and label in prices and np.allclose(prices[l], prices[label], atol=1e-4)]
            name = (r"$\mathcal{SDP}$, " + f"$N={N}$" + "\n(E, CC and CVaR:\nsame prices)") if len(same) == 3 else \
                   (MODEL_NAME[label.rsplit("_N", 1)[0]] + f", $N={N}$")
            plot_q3_models_vs_baseline(pd.read_csv(out / "q3_base_oos_DP_optimistic.csv"), pd.read_csv(out / f"q3_base_oos_{label}_optimistic.csv"),
                                       sdp_name=name, base_energy=base_energy, save_to=out / "q3_fig1_models_vs_baseline")
            print(f"  wrote q3_fig1_models_vs_baseline.pdf / .png  (DP against {label})")
    if (out / "q3_eps_summary.csv").exists():
        plot_q3_eps_frontier(pd.read_csv(out / "q3_eps_summary.csv"), save_to=out / "q3_fig2_eps_frontier.png")
        print("  wrote q3_fig2_eps_frontier.png")