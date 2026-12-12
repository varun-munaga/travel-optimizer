"""Visualization module using Matplotlib (Agg backend) with an editorial minimalist aesthetic.

Generates high-DPI base64-encoded charts:
1. Budget allocation breakdown (transport, accommodation, activities vs. remaining budget).
2. Segment-by-segment route cost, distance, and transit time comparison.
3. Budget vs. Utility Pareto frontier curve with trade-off tiers.
"""

from __future__ import annotations

import base64
import io
from typing import Any, Sequence

import matplotlib

# Set non-GUI backend before importing pyplot
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Editorial Minimalist Palette
_CANVAS = "#FAFAFA"
_INK = "#111827"
_MUTED = "#6B7280"
_HAIRLINE = "#E5E7EB"
_TEAL = "#0F766E"
_AMBER = "#D97706"
_INDIGO = "#4F46E5"
_SKY = "#0284C7"
_CORAL = "#E11D48"

_CATEGORY_COLORS = [
    "#0F766E",  # Teal - Accommodation
    "#0284C7",  # Sky - Inter-city Transit
    "#D97706",  # Amber - Activities
    "#4F46E5",  # Indigo - Local Transport
    "#9CA3AF",  # Muted Gray - Remaining Budget
    "#64748B",
]


def _apply_editorial_style(ax: matplotlib.axes.Axes) -> None:
    """Apply editorial minimalist styling to a Matplotlib axes."""
    ax.set_facecolor(_CANVAS)
    for spine_name, spine in ax.spines.items():
        if spine_name in ("top", "right"):
            spine.set_visible(False)
        else:
            spine.set_color(_HAIRLINE)
            spine.set_linewidth(1.0)
    ax.tick_params(colors=_MUTED, labelsize=9, width=0.8, length=3)
    ax.grid(True, linestyle="--", linewidth=0.5, color=_HAIRLINE, alpha=0.8)


def generate_summary_chart(
    budget_breakdown: dict[str, int],
    route_segments: list[dict[str, Any]],
    max_budget: int,
    total_cost: int,
    pareto_points: Sequence[tuple[int, float, str]] | None = None,
) -> str:
    """Generate an editorial minimalist summary chart encoded as base64 PNG.

    Panels:
    1. Budget allocation donut breakdown (spent vs. remaining).
    2. Segment-by-segment transit cost and distance comparison.
    3. (Optional) Budget vs. Utility Pareto curve across candidate plans.

    Args:
        budget_breakdown: Dict mapping category/item to cost in INR.
        route_segments: List of segment dicts with 'origin', 'destination', 'distance_km', 'cost', 'duration_hrs'.
        max_budget: Total INR budget.
        total_cost: Total trip cost spent in INR.
        pareto_points: Optional sequence of (cost, utility, tier_label) points.

    Returns:
        Base64 data URI string suitable for HTML <img src="...">.
    """
    has_pareto = bool(pareto_points and len(pareto_points) > 0)
    ncols = 3 if has_pareto else 2
    figsize = (16.5, 4.8) if has_pareto else (12.0, 4.8)

    plt.rcParams["font.family"] = "sans-serif"
    fig, axes = plt.subplots(1, ncols, figsize=figsize, dpi=160)
    fig.patch.set_facecolor(_CANVAS)

    ax1 = axes[0]
    ax2 = axes[1]
    ax3 = axes[2] if has_pareto else None

    # =========================================================================
    # Panel 1: Budget Allocation Donut Chart
    # =========================================================================
    _apply_editorial_style(ax1)
    ax1.set_axis_off()

    labels: list[str] = []
    sizes: list[int] = []

    for cat, cost in budget_breakdown.items():
        if cost > 0:
            labels.append(cat)
            sizes.append(cost)

    remaining = max(0, max_budget - total_cost)
    if remaining > 0:
        labels.append("Remaining")
        sizes.append(remaining)

    if not sizes:
        labels = ["No Data"]
        sizes = [1]

    colors = _CATEGORY_COLORS[: len(sizes)]

    wedges, texts, autotexts = ax1.pie(
        sizes,
        labels=None,
        autopct="%1.0f%%",
        startangle=90,
        pctdistance=0.76,
        colors=colors,
        wedgeprops={"width": 0.38, "edgecolor": _CANVAS, "linewidth": 2.0},
    )

    for autotext in autotexts:
        autotext.set_fontsize(8.5)
        autotext.set_fontweight("semibold")
        autotext.set_color(_INK)

    # Center label showing total spent
    ax1.text(
        0, 0,
        f"₹{total_cost:,}\nSPENT",
        ha="center", va="center",
        fontsize=10, fontweight="bold",
        color=_INK,
        linespacing=1.3,
    )

    ax1.legend(
        wedges,
        [f"{l} (₹{s:,})" for l, s in zip(labels, sizes)],
        loc="lower center",
        bbox_to_anchor=(0.5, -0.16),
        frameon=False,
        fontsize=8,
        ncol=2 if len(labels) > 3 else len(labels),
    )
    ax1.set_title("BUDGET BREAKDOWN", fontsize=10, fontweight="bold", color=_INK, pad=12, loc="center")

    # =========================================================================
    # Panel 2: Segment Comparison (Grouped Bar Chart)
    # =========================================================================
    _apply_editorial_style(ax2)

    if route_segments:
        seg_labels = [f"{s.get('origin', '')[:3]}→{s.get('destination', '')[:3]}" for s in route_segments]
        costs = [float(s.get("cost", 0.0)) for s in route_segments]
        distances = [float(s.get("distance_km", 0.0)) for s in route_segments]

        x = np.arange(len(seg_labels))
        bar_width = 0.36

        # Distance bars (Primary Axis)
        bars_dist = ax2.bar(
            x - bar_width / 2,
            distances,
            width=bar_width,
            label="Distance (km)",
            color=_TEAL,
            alpha=0.9,
            edgecolor=_CANVAS,
            linewidth=1.0,
        )

        ax2.set_ylabel("Distance (km)", color=_TEAL, fontsize=9, fontweight="medium")
        ax2.tick_params(axis="y", labelcolor=_TEAL)
        ax2.set_xticks(x)
        ax2.set_xticklabels(seg_labels, fontsize=8.5, fontweight="semibold", color=_INK)

        # Cost bars (Secondary Axis)
        ax2_cost = ax2.twinx()
        _apply_editorial_style(ax2_cost)
        ax2_cost.grid(False)  # Avoid overlapping gridlines

        bars_cost = ax2_cost.bar(
            x + bar_width / 2,
            costs,
            width=bar_width,
            label="Transit Fare (₹)",
            color=_AMBER,
            alpha=0.9,
            edgecolor=_CANVAS,
            linewidth=1.0,
        )

        ax2_cost.set_ylabel("Fare (₹ INR)", color=_AMBER, fontsize=9, fontweight="medium")
        ax2_cost.tick_params(axis="y", labelcolor=_AMBER)

        # Combined Legend
        lines = [bars_dist, bars_cost]
        leg_labels = ["Distance (km)", "Fare (₹)"]
        ax2.legend(
            lines, leg_labels,
            loc="lower center",
            bbox_to_anchor=(0.5, -0.16),
            frameon=False,
            fontsize=8,
            ncol=2,
        )
    else:
        ax2.text(0.5, 0.5, "Single City / No Transit Segments", ha="center", va="center", color=_MUTED)

    ax2.set_title("ROUTE SEGMENTS", fontsize=10, fontweight="bold", color=_INK, pad=12, loc="center")

    # =========================================================================
    # Panel 3: Pareto Frontier (Budget vs. Utility)
    # =========================================================================
    if ax3 is not None and pareto_points:
        _apply_editorial_style(ax3)

        pts_sorted = sorted(pareto_points, key=lambda p: p[0])
        p_costs = [p[0] for p in pts_sorted]
        p_utils = [p[1] for p in pts_sorted]
        p_names = [p[2] for p in pts_sorted]

        # Draw connecting frontier curve
        ax3.plot(p_costs, p_utils, color=_TEAL, linestyle="-", linewidth=1.8, alpha=0.8, zorder=2)

        # Scatter points with distinct styling
        colors_pts = [_SKY, _TEAL, _INDIGO][: len(pts_sorted)]
        for i, (c, u, name) in enumerate(pts_sorted):
            color = colors_pts[i % len(colors_pts)]
            ax3.scatter(c, u, s=90, color=color, edgecolor=_CANVAS, linewidth=1.5, zorder=3)
            ax3.annotate(
                f"{name}\n₹{c:,} · {u:.1f}★",
                (c, u),
                textcoords="offset points",
                xytext=(0, 9),
                ha="center",
                fontsize=7.5,
                fontweight="semibold",
                color=_INK,
            )

        ax3.set_xlabel("Cost (₹ INR)", fontsize=9, color=_MUTED)
        ax3.set_ylabel("Utility Score (★)", fontsize=9, color=_MUTED)
        ax3.set_title("PARETO TRADE-OFFS", fontsize=10, fontweight="bold", color=_INK, pad=12, loc="center")

        # Add budget reference line if within bounds
        if min(p_costs) <= max_budget <= max(p_costs) * 1.2:
            ax3.axvline(max_budget, color=_CORAL, linestyle=":", linewidth=1.2, alpha=0.7, label=f"Cap ₹{max_budget:,}")
            ax3.legend(loc="lower right", frameon=False, fontsize=7.5)

    plt.tight_layout()

    # Save to Base64 buffer
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", facecolor=_CANVAS, edgecolor="none", dpi=160)
    plt.close(fig)
    buf.seek(0)

    encoded = base64.b64encode(buf.read()).decode("utf-8")
    return f"data:image/png;base64,{encoded}"
