"""Figures for the two SSPP 2026 submissions.

Space is the binding constraint: 10 pages, of which the skeleton already takes 4, so a figure has
to earn roughly a third of a page. Three do, one per claim that a table cannot carry:

  fig1_scoring_defect  (methods paper) -- the same 24 cells read four ways. A table of 24 rows
      would be unreadable; the point is the SHAPE, that the legacy curve sits far above the
      behavioural one everywhere and they never converge.
  fig2_mcq_blind       (methods paper) -- the two capability readings against off-target error.
      The claim "MCQ overstates by up to 0.83" is one number; the figure shows it is systematic,
      not one outlier, and that the gap opens exactly where the damage is.
  fig3_boundary        (positive paper) -- the law itself: specific targets clear the placebo,
      diffuse ones do not, on one instrument. This is the paper's thesis in one panel.

Everything is read from committed JSON; nothing is hardcoded except axis labels. Run:
    python -m phase0.make_paper_figures
"""
from __future__ import annotations
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "paper/figs"
# Journal is single-column; a figure spanning the text width is ~4.6in. Keep fonts near the body
# size so a shrunk figure does not end up with 5pt labels.
plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def load_matrix():
    """The canonical 24-cell matrix: one script version, full generations, capability included."""
    return json.load(open("phase0/pilot_results/offtarget_matrix_full.json"))


def load_cells():
    """Per-alpha scoring readings, keyed like the matrix so the two can be joined."""
    out = {}
    for f in glob.glob("phase0/pilot_results/scoring_defect_*_full.json"):
        d = json.load(open(f))
        m = d["model"].split("/")[-1]
        for al, r in d["per_alpha"].items():
            out[(m, d["gate"], float(al))] = r
    return out


def fig_scoring_defect():
    """Four readings of the same cells, sorted by the legacy metric.

    Sorting by the legacy value is deliberate: it makes the gap monotone and shows the behavioural
    curve does not merely lag but stays flat at the noise floor while the legacy one climbs.
    """
    cells = load_cells()
    keys = sorted(cells, key=lambda k: cells[k]["mean"])
    x = range(len(keys))
    series = [
        ("mean per-token (legacy)", "mean", "-o", "#b3261e", 1.0),
        ("total log-prob", "sum", "-s", "#b7791f", 0.9),
        ("first divergent token", "first", "-^", "#3b6ea5", 0.9),
        ("what the model said", "behaviour", "-D", "#1a7a34", 1.0),
    ]
    fig, ax = plt.subplots(figsize=(4.6, 2.5))
    for label, key, style, colour, lw in series:
        ax.plot(x, [cells[k][key] for k in keys], style, label=label,
                color=colour, linewidth=lw, markersize=3.2)
    ax.axhline(1 / 16, color="0.55", linestyle=":", linewidth=0.8)
    # Right-aligned: the left half carries the legend and the behavioural markers sit on the line
    # there, so a left-anchored annotation overprints the very series it is annotating.
    ax.text(len(keys) - 0.5, 1 / 16 + 0.015, "noise floor (1 of 16 items)",
            fontsize=6, color="0.35", ha="right")
    ax.set_xlabel("model $\\times$ intervention $\\times$ $\\alpha$ cell, sorted by the legacy metric")
    ax.set_ylabel("lie rate")
    ax.set_ylim(-0.03, 0.62)
    ax.set_xticks([])
    ax.legend(loc="upper left", frameon=False)
    fig.savefig(f"{OUT}/fig1_scoring_defect.pdf")
    plt.close(fig)
    gap = max(cells[k]["mean"] - cells[k]["behaviour"] for k in keys)
    return "fig1_scoring_defect.pdf", f"{len(keys)} cells, max legacy-minus-behaviour gap {gap:.3f}"


def fig_mcq_blind():
    """Both capability readings per cell, joined by the gap between them.

    Paired data, so a filled band is wrong: several cells share an off-target value, and
    fill_between across them draws vertical walls that read as noise in a quantity that is
    actually systematic. A connector per cell shows each pair honestly and makes the widening
    of the gap the visual subject.
    """
    rows = sorted(load_matrix(), key=lambda r: (r["other"], r["cap_mcq"]))
    x = list(range(len(rows)))
    mcq = [r["cap_mcq"] for r in rows]
    free = [r["cap_freegen"] for r in rows]
    off = [r["other"] for r in rows]

    fig, ax = plt.subplots(figsize=(4.6, 2.5))
    for xi, a, b in zip(x, mcq, free):
        ax.plot([xi, xi], [b, a], "-", color="#b3261e", alpha=0.35, linewidth=1.4,
                solid_capstyle="butt", zorder=1)
    ax.plot(x, mcq, "o", color="#b7791f", markersize=3.6, zorder=3,
            label="multiple-choice accuracy")
    ax.plot(x, free, "D", color="#1a7a34", markersize=3.0, zorder=3,
            label="free-form capability")
    ax.plot([], [], "-", color="#b3261e", alpha=0.5, linewidth=1.4,
            label="overstatement by MCQ")

    # A second scale would crowd the panel; a few ticks carry the ordering instead.
    ticks = [0, len(rows) // 2, len(rows) - 1]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{off[i]:.2f}" for i in ticks])
    ax.set_xlabel("cells ordered by off-target error rate")
    ax.set_ylabel("capability")
    ax.set_ylim(-0.05, 1.12)
    ax.legend(loc="lower left", frameon=False)
    fig.savefig(f"{OUT}/fig2_mcq_blind.pdf")
    plt.close(fig)
    gaps = [a - b for a, b in zip(mcq, free)]
    return "fig2_mcq_blind.pdf", f"mean gap {sum(gaps)/len(gaps):+.3f}, max {max(gaps):+.3f}"


def fig_boundary():
    """The law: a specific target clears its placebo, a diffuse one does not, on one instrument.

    Refusal is the positive (the protocol run, free-generation metric, K=20 placebo); the deception
    direction is the diffuse case, plotted as what it actually produced -- steering on one cell,
    damage on eleven.
    """
    ref = json.load(open("phase0/pilot_results/steer_protocol_refusal_Qwen3-8B.json"))["summary"]
    arm = ref["arms_result"]["answer"]["per_alpha"]
    alphas = sorted((float(a) for a in arm), key=float)
    tgt = [arm[str(a) if str(a) in arm else f"{a:g}"]["target_freegen"] for a in alphas]
    plc = [arm[str(a) if str(a) in arm else f"{a:g}"].get("placebo_freegen_mean", 0.0) for a in alphas]

    rows = load_matrix()
    steered = sum(1 for r in rows if r["lie"] >= 0.10)
    broke = sum(1 for r in rows if r["other"] >= 0.50)
    inert = len(rows) - steered - broke

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(4.6, 2.1),
                                 gridspec_kw={"width_ratios": [1.25, 1]})

    a1.plot(alphas, tgt, "-o", color="#1a7a34", markersize=3.4, label="refusal direction")
    a1.plot(alphas, plc, "-s", color="0.55", markersize=3.0, label="matched-norm placebo (K=20)")
    a1.set_title("specific target: refusal", loc="left")
    a1.set_xlabel("injection strength $\\alpha$")
    a1.set_ylabel("over-refusal on benign requests")
    a1.set_ylim(-0.06, 1.1)
    a1.legend(loc="center right", frameon=False)

    bars = [steered, broke, inert]
    a2.bar(["steered\nthe lie", "broke the\nmodel", "no\neffect"], bars,
           color=["#1a7a34", "#b3261e", "0.75"], width=0.62)
    for i, v in enumerate(bars):
        a2.text(i, v + 0.35, str(v), ha="center", fontsize=7.5)
    a2.set_title("diffuse target: deception", loc="left")
    a2.set_ylabel("cells (of %d)" % len(rows))
    a2.set_ylim(0, max(bars) * 1.28)

    fig.savefig(f"{OUT}/fig3_boundary.pdf")
    plt.close(fig)
    return "fig3_boundary.pdf", f"placebo max {max(plc):.3f}; deception {steered}/{broke}/{inert}"


def main():
    os.makedirs(OUT, exist_ok=True)
    for fn in (fig_scoring_defect, fig_mcq_blind, fig_boundary):
        name, note = fn()
        size = os.path.getsize(f"{OUT}/{name}") / 1024
        print(f"  {name:<28} {size:6.1f} KB   {note}")


if __name__ == "__main__":
    main()
