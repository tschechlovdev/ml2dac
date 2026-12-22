"""Fig. 1 of the ML2DAC demo paper: architecture (a drawing, no data).

Usage: ``python paper/fig_architecture.py [OUT.pdf]`` (needs matplotlib).
"""

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.2})
W, H = 7.0, 2.05
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")

BLUE, YELLOW, GREEN, GREY = "#dbeafe", "#fde68a", "#dcfce7", "#f1f5f9"


def box(x, y, w, h, text, color=GREY, bold=False, edge="#475569"):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06", fc=color, ec=edge, lw=0.7
        )
    )
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontweight="bold" if bold else "normal",
        linespacing=1.15,
    )
    return (x, y, w, h)


def group(x, y, w, h, title, edge):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc="none", ec=edge, lw=1.0
        )
    )
    ax.text(x + 0.08, y + h - 0.06, title, ha="left", va="top", fontweight="bold", fontsize=7.6)


def arrow(p, q, style="-|>", ls="-"):
    ax.add_patch(
        FancyArrowPatch(
            p,
            q,
            arrowstyle=style,
            mutation_scale=7,
            lw=0.7,
            color="#334155",
            linestyle=ls,
            shrinkA=1,
            shrinkB=1,
        )
    )


def right(b):
    return (b[0] + b[2], b[1] + b[3] / 2)


def left(b):
    return (b[0], b[1] + b[3] / 2)


def bottom(b):
    return (b[0] + b[2] / 2, b[1])


def top(b):
    return (b[0] + b[2] / 2, b[1] + b[3])


# data
data = box(0.03, 1.05, 0.66, 0.46, "Data\n(example,\nupload)")

# preprocessing
group(0.80, 0.42, 1.68, 1.55, "Transparent preprocessing", "#2563eb")
plan = box(0.90, 1.40, 1.48, 0.34, "Column plan\nrole · missing · encoding", BLUE)
steps = box(0.90, 0.96, 1.48, 0.34, "Ordered steps: outliers,\nscaling (+ parameters)", BLUE)
stages = box(0.90, 0.52, 1.48, 0.34, "Stages S0 … Sn\n(exportable JSON)", BLUE)
arrow(right(data), left(plan))
arrow(bottom(plan), top(steps))
arrow(bottom(steps), top(stages))

# ML2DAC per stage
group(2.60, 0.42, 2.50, 1.55, "ML2DAC per stage", "#334155")
mf = box(2.70, 1.40, 0.92, 0.34, "Meta-features")
view = box(
    3.75, 1.32, 1.25, 0.46, "Meta-learning view\nCVI probabilities · kNN\nOOD warning", YELLOW
)
mkr = box(2.70, 0.96, 0.92, 0.34, "MKR\n(meta-knowledge)")
opt = box(3.75, 0.86, 1.25, 0.34, "Optimizer (TPE)\n+ warmstarts")
ev = box(3.75, 0.48, 1.25, 0.30, "Evaluation: CVI,\nguard, noise weighting")
arrow(right(stages), (2.70, 1.57))
arrow(right(mf), (3.75, 1.57))
arrow(right(mkr), (3.75, 1.40))
arrow(bottom(view), top(opt))
arrow((4.30, 0.86), (4.30, 0.78))
arrow((4.45, 0.78), (4.45, 0.86), ls=(0, (2, 1.5)))

# what-if
group(5.25, 0.42, 1.70, 1.55, "What-if analyses", "#16a34a")
sc = box(5.35, 1.40, 1.50, 0.34, "Stage comparison\n(top configurations)", GREEN)
alt = box(5.35, 0.96, 1.50, 0.34, "CVI ranking & alternatives\n(no labels needed)", GREEN)
cc = box(5.35, 0.52, 1.50, 0.34, "CVI comparison\n(with labels: ARI)", GREEN)
for b in (sc, alt, cc):
    arrow((5.10, 1.0), left(b))

# access layer
box(
    0.80,
    0.05,
    6.15,
    0.27,
    "One service layer:  Streamlit UI (humans)   ·   MCP server (LLM agents)   ·   Python API",
    "#ffffff",
    edge="#94a3b8",
)
fig.savefig(sys.argv[1] if len(sys.argv) > 1 else "fig_architecture.pdf")
