"""Deterministic chart rendering from stored query results.

The model only *chooses* a chart (query id, columns, type). The data comes from
the QueryLog, so a chart cannot show numbers that no query returned.
"""

from __future__ import annotations

from pathlib import Path

from .schemas import ChartSpec
from .tools import QueryRecord

# Reference categorical palette (first three slots validate all-pairs for CVD),
# recessive axes and text inks. Charts are capped at three series.
SERIES = ["#257de0", "#f47230", "#00b894"]
TEXT_PRIMARY, TEXT_SECONDARY, GRID = "#191919", "#666666", "#e6e6e6"
MAX_POINTS = 36


def render_chart(spec: ChartSpec, rec: QueryRecord, out_path: Path) -> Path | None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    if spec.x not in rec.columns or not rec.rows:
        return None
    ys = [c for c in spec.y if c in rec.columns][: len(SERIES)]
    if not ys:
        return None
    rows = rec.rows[:MAX_POINTS]
    xi = rec.columns.index(spec.x)
    labels = [str(r[xi]) for r in rows]
    positions = list(range(len(rows)))

    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    fig.patch.set_facecolor("white")
    width = 0.8 / len(ys)
    for k, col in enumerate(ys):
        yi = rec.columns.index(col)
        values = [float(r[yi]) if r[yi] is not None else 0.0 for r in rows]
        color = SERIES[k]
        if spec.type == "line":
            ax.plot(positions, values, color=color, linewidth=2, marker="o", markersize=5,
                    markeredgecolor="white", markeredgewidth=1.5, label=col, zorder=3)
        else:
            offs = [p - 0.4 + width * (k + 0.5) for p in positions]
            ax.bar(offs, values, width=width, color=color, edgecolor="white", linewidth=2,
                   label=col, zorder=3)

    ax.set_title(spec.title, loc="left", fontsize=12, color=TEXT_PRIMARY, pad=12)
    ax.set_xticks(positions)
    rotate = len(labels) > 8 or max(len(s) for s in labels) > 10
    ax.set_xticklabels(labels, rotation=45 if rotate else 0, ha="right" if rotate else "center",
                       fontsize=8, color=TEXT_SECONDARY)
    ax.tick_params(axis="y", labelsize=8, colors=TEXT_SECONDARY, length=0)
    ax.tick_params(axis="x", length=0)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}" if abs(v) >= 100 else f"{v:,.2g}"))
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.set_xlabel(spec.x, fontsize=9, color=TEXT_SECONDARY)
    if len(ys) > 1:
        ax.legend(frameon=False, fontsize=8, labelcolor=TEXT_PRIMARY, loc="upper left",
                  bbox_to_anchor=(0, 1.02), ncol=len(ys))
    else:
        ax.set_ylabel(ys[0], fontsize=9, color=TEXT_SECONDARY)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor="white")
    plt.close(fig)
    return out_path
