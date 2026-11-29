"""Paper 2 figure: (a) instance-hours-load frontier with seed points; (b, c) worst-UPF load and serving UPFs
through the measured window, seed 1. Data: cluster/outputs/paper2/v6 and docs/figures/data/v6_rush_trace.json
(docs/analysis/configs/paper2/v6/extra/rush_trace.py).

    python docs/figures/make_paper2_fig.py        # writes paper/fig_frontier_rush.svg
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CL = ROOT / "cluster" / "outputs" / "paper2" / "v6"
TRACE = ROOT / "docs" / "figures" / "data" / "v6_rush_trace.json"
OUT = ROOT / "paper" / "fig_frontier_rush.svg"

# categorical slots in fixed order (reference palette, light surface); marker and dash are the secondary encoding
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"
FRONT = [  # label, file, controller, color, marker, dash
    ("REACT", "count_v6s10", "reactive", C[0], "o", "-"),
    ("HPA", "count_v6s10", "hpa", C[1], "s", "-"),
    ("MPC-E", "count_v6s10", "mpc-even", C[2], "^", "-"),
    ("MPC-D", "count_v6s10", "mpc-dist", C[3], "D", "-"),
    ("REACT, standards-only", "standards_v6s10", "reactive", C[4], "v", "--"),
]
TR = [  # trace label, legend label, color, dash
    ("REACT, full-migration lifecycle", "full-migration", C[0], "-"),
    ("REACT, no fill-assist", "no fill-assist", C[1], "-"),
    ("REACT, standards-only", "standards-only", C[4], "--"),
]


def rows(f, ctl):
    return [r for r in json.load(open(CL / f"{f}.json"))
            if "error" not in r and r["policy_key"] == "jsq" and r["ctrl_key"] == ctl]


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED); ax.spines[s].set_linewidth(0.6)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=7, width=0.6, length=2.5)
    ax.grid(True, color=GRID, linewidth=0.5); ax.set_axisbelow(True)


def main():
    plt.rcParams.update({"font.family": "serif", "font.serif": ["TeX Gyre Termes", "Nimbus Roman", "Times New Roman",
                                                                 "DejaVu Serif"], "font.size": 7.5, "svg.fonttype": "none"})
    fig, ax = plt.subplots(1, 3, figsize=(7.1, 1.95), gridspec_kw=dict(width_ratios=[1.15, 1, 1], wspace=0.32))
    # (a) frontier: mean over seeds per target, seed points faint
    a = ax[0]
    for lab, f, ctl, col, mk, ds in FRONT:
        rr = rows(f, ctl)
        ts = sorted({r["target"] for r in rr})
        a.scatter([r["inst_h"] for r in rr], [r["p99"] for r in rr], s=4, color=col, alpha=0.25, linewidths=0)
        h = [np.mean([r["inst_h"] for r in rr if r["target"] == t]) for t in ts]
        p = [np.mean([r["p99"] for r in rr if r["target"] == t]) for t in ts]
        a.plot(h, p, ds, color=col, lw=1.4, marker=mk, ms=3.2, mec="white", mew=0.4, label=lab)
    a.set_xlabel("instance-hours (48 h)", color=INK); a.set_ylabel("p99 worst-UPF UpfOI", color=INK)
    a.set_title("(a) p99 load against instance-hours", fontsize=7.5, color=INK, loc="left")
    a.legend(fontsize=6, frameon=False, loc="center right", bbox_to_anchor=(1.03, 0.42), handlelength=1.8,
             labelspacing=0.25)
    style(a)
    # (b, c) rush trace
    if TRACE.exists():
        T = json.load(open(TRACE))
        t0 = min(T[k]["t_h"][0] for k, *_ in TR)
        for k, lab, col, ds in TR:
            x = np.array(T[k]["t_h"]) - t0
            ax[1].plot(x, T[k]["worst"], ds, color=col, lw=0.8, label=lab)
            ax[2].plot(x, T[k]["upfs"], ds, color=col, lw=1.0, label=lab)
        for b in ax[1:]:
            b.set_xlabel("time in measured window (h)", color=INK); b.set_xticks(range(0, 49, 12)); style(b)
            b.axvspan(8, 10, color=GRID, alpha=0.8, lw=0, zorder=0)          # site-0 rush (38-40 h of the run)
        ax[1].text(10.4, 0.03, "rush", ha="left", transform=ax[1].get_xaxis_transform(), va="bottom", fontsize=6,
                   color=MUTED)
        ax[1].axhline(48, color=MUTED, lw=0.6, ls=":")
        ax[1].set_ylabel("worst-UPF UpfOI", color=INK); ax[2].set_ylabel("serving UPFs (region)", color=INK)
        ax[1].set_title("(b) worst UPF, seed 1, REACT", fontsize=7.5, color=INK, loc="left")
        ax[2].set_title("(c) serving UPFs", fontsize=7.5, color=INK, loc="left")
        ax[1].legend(fontsize=6, frameon=False, loc="upper right", handlelength=1.8)
    fig.savefig(OUT, bbox_inches="tight", pad_inches=0.02)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
