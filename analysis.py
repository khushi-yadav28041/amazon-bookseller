"""Generate static Matplotlib charts from the Amazon Bestselling Books dataset.

Outputs three 150-dpi PNGs into assets/:
  - top_authors.png
  - genre_comparison.png
  - price_rating_trends.png
"""

from __future__ import annotations

from pathlib import Path
from typing import List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from data_utils import (
    clean_data,
    find_local_csv,
    genre_summary,
    load_data,
    top_authors,
    yearly_trends,
)

COLOR_FICTION = "#3B82F6"
COLOR_NON_FICTION = "#10B981"
COLOR_ACCENT = "#F59E0B"
COLOR_INDIGO = "#6366F1"
COLOR_TEXT = "#0F172A"
COLOR_MUTED = "#64748B"
COLOR_BORDER = "#E2E8F0"
COLOR_BG = "#FFFFFF"


def _apply_style() -> None:
    """Apply a clean, consistent visual theme across all saved figures."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Inter", "Segoe UI", "DejaVu Sans", "Arial"],
            "axes.edgecolor": COLOR_BORDER,
            "axes.linewidth": 0.9,
            "axes.titlecolor": COLOR_TEXT,
            "axes.labelcolor": COLOR_TEXT,
            "xtick.color": COLOR_MUTED,
            "ytick.color": COLOR_TEXT,
            "figure.facecolor": COLOR_BG,
            "axes.facecolor": COLOR_BG,
        }
    )


def save_top_authors_chart(df, output_path: Path) -> Path:
    """Save horizontal bar chart of the top 10 authors by appearances."""
    authors_df = top_authors(df, n=10).iloc[::-1].reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    y_pos = np.arange(len(authors_df))
    bars = ax.barh(y_pos, authors_df["Appearances"], color=COLOR_ACCENT, height=0.66, edgecolor="none")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(authors_df["Author"], fontsize=10)
    ax.set_xlabel("Bestseller Appearances (2009–2019)", fontsize=10, labelpad=8)
    ax.set_title("Top 10 Authors by Bestseller Appearances", fontsize=13, fontweight="bold", loc="left", pad=14)
    ax.grid(axis="x", color=COLOR_BORDER, linestyle="--", linewidth=0.7, alpha=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    max_count = int(authors_df["Appearances"].max()) if not authors_df.empty else 1
    ax.set_xlim(0, max_count * 1.18)

    for bar, count, rating in zip(bars, authors_df["Appearances"], authors_df["Avg Rating"]):
        ax.text(
            bar.get_width() + max_count * 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"{int(count)}  (avg {rating:.2f})",
            va="center",
            ha="left",
            fontsize=8.8,
            color=COLOR_TEXT,
        )

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_genre_comparison_chart(df, output_path: Path) -> Path:
    """Save side-by-side comparison of record count and average price by genre."""
    summary = genre_summary(df)
    color_map = {"Fiction": COLOR_FICTION, "Non Fiction": COLOR_NON_FICTION}
    colors = [color_map.get(g, COLOR_ACCENT) for g in summary["Genre"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.6))

    # Left panel: Record count
    bars1 = ax1.bar(summary["Genre"], summary["Records"], color=colors, width=0.52)
    ax1.set_title("Bestseller Appearances by Genre", fontsize=11.5, fontweight="bold", pad=12)
    ax1.set_ylabel("Number of Records", fontsize=10)
    ax1.grid(axis="y", color=COLOR_BORDER, linestyle="--", linewidth=0.7, alpha=0.8)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    total = int(summary["Records"].sum()) or 1
    ax1.set_ylim(0, float(summary["Records"].max()) * 1.22)
    for bar, count in zip(bars1, summary["Records"]):
        pct = count / total * 100
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + total * 0.015,
            f"{int(count)}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color=COLOR_TEXT,
        )

    # Right panel: Average price
    bars2 = ax2.bar(summary["Genre"], summary["Avg Price"], color=colors, width=0.52)
    ax2.set_title("Average Price by Genre (USD)", fontsize=11.5, fontweight="bold", pad=12)
    ax2.set_ylabel("Average Price ($)", fontsize=10)
    ax2.grid(axis="y", color=COLOR_BORDER, linestyle="--", linewidth=0.7, alpha=0.8)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    max_price = float(summary["Avg Price"].max()) if not summary.empty else 1.0
    ax2.set_ylim(0, max_price * 1.22)
    for bar, price in zip(bars2, summary["Avg Price"]):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max_price * 0.03,
            f"${price:.2f}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            color=COLOR_TEXT,
        )

    fig.suptitle("Genre Comparison: Fiction vs Non Fiction", fontsize=13.5, fontweight="bold", y=1.02, color=COLOR_TEXT)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_price_rating_trends_chart(df, output_path: Path) -> Path:
    """Save dual-axis line chart of average price and average rating by year."""
    trends = yearly_trends(df)
    years = trends["Year"].astype(int).tolist()

    fig, ax1 = plt.subplots(figsize=(9.8, 5.0))
    ax2 = ax1.twinx()

    line1 = ax1.plot(
        years,
        trends["Avg Price"],
        color=COLOR_ACCENT,
        marker="o",
        linewidth=2.4,
        markersize=7,
        label="Average Price (USD)",
    )
    line2 = ax2.plot(
        years,
        trends["Avg Rating"],
        color=COLOR_INDIGO,
        marker="s",
        linewidth=2.4,
        markersize=6.5,
        label="Average User Rating",
    )

    ax1.set_xlabel("Year", fontsize=10, labelpad=8)
    ax1.set_ylabel("Average Price (USD)", fontsize=10, color=COLOR_ACCENT, fontweight="bold")
    ax2.set_ylabel("Average User Rating (out of 5.0)", fontsize=10, color=COLOR_INDIGO, fontweight="bold")
    ax1.tick_params(axis="y", labelcolor=COLOR_ACCENT)
    ax2.tick_params(axis="y", labelcolor=COLOR_INDIGO)
    ax1.set_xticks(years)
    ax1.set_xticklabels([str(y) for y in years], fontsize=9.5)
    ax1.grid(axis="y", color=COLOR_BORDER, linestyle="--", linewidth=0.7, alpha=0.8)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax2.spines["top"].set_visible(False)

    rating_min = float(trends["Avg Rating"].min())
    rating_max = float(trends["Avg Rating"].max())
    pad = max((rating_max - rating_min) * 0.25, 0.05)
    ax2.set_ylim(rating_min - pad, min(5.0, rating_max + pad))

    lines = line1 + line2
    labels = [ln.get_label() for ln in lines]
    ax1.legend(
        lines,
        labels,
        loc="lower right",
        bbox_to_anchor=(1.0, 1.01),
        ncol=2,
        frameon=False,
        fontsize=9.2,
    )

    ax1.set_title("Yearly Average Price & User Rating Trends (2009–2019)", fontsize=13, fontweight="bold", loc="left", pad=22)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def generate_charts(base_dir: Path | None = None) -> List[Path]:
    """Load, clean, and export all three static Matplotlib charts into assets/."""
    root = base_dir or Path(__file__).resolve().parent
    csv_path = find_local_csv(root)
    if csv_path is None:
        raise FileNotFoundError(
            "Could not find 'bestsellers with categories.csv' (or a CSV with all 7 required columns) "
            f"in {root}."
        )

    raw_df = load_data(csv_path)
    clean_df, _ = clean_data(raw_df)

    assets_dir = root / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    _apply_style()
    saved = [
        save_top_authors_chart(clean_df, assets_dir / "top_authors.png"),
        save_genre_comparison_chart(clean_df, assets_dir / "genre_comparison.png"),
        save_price_rating_trends_chart(clean_df, assets_dir / "price_rating_trends.png"),
    ]
    return saved


def main() -> None:
    """Entry point for running analysis.py from the command line."""
    saved_paths = generate_charts()
    print("Saved static charts:")
    for path in saved_paths:
        print(f"  - {path}")


if __name__ == "__main__":
    main()
