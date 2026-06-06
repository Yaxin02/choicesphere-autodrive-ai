"""Visualize choice forks on video timeline."""

from __future__ import annotations

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from choice_sphere.data.schemas import ChoiceFork


CATEGORY_COLORS = {
    "navigation": "#4C9AFF",
    "interaction": "#57D9A3",
    "dialogue": "#FFC400",
    "moral": "#FF5630",
    "strategic": "#8777D9",
    "aesthetic": "#00B8D9",
    "economic": "#36B37E",
    "unknown": "#97A0AF",
}


def render_timeline(forks: list[ChoiceFork], duration_sec: float, output_path: str) -> None:
    fig, ax = plt.subplots(figsize=(14, 4 + len(set(f.category for f in forks)) * 0.3))

    categories = sorted(set(f.category.value for f in forks))
    cat_y = {cat: i for i, cat in enumerate(categories)}

    for fork in forks:
        y = cat_y.get(fork.category.value, 0)
        color = CATEGORY_COLORS.get(fork.category.value, "#97A0AF")
        ax.barh(
            y,
            fork.timestamp_end - fork.timestamp_start,
            left=fork.timestamp_start,
            height=0.6,
            color=color,
            alpha=0.4 + 0.5 * fork.confidence,
            edgecolor="white",
        )
        ax.text(
            fork.timestamp_start + 0.1,
            y,
            fork.selected_option[:12],
            va="center",
            fontsize=7,
            color="white",
            fontweight="bold",
        )

    ax.set_xlim(0, max(duration_sec, 1))
    ax.set_yticks(list(cat_y.values()))
    ax.set_yticklabels(list(cat_y.keys()))
    ax.set_xlabel("Time (seconds)")
    ax.set_title("ChoiceSphere — Parallel Fork Timeline", fontsize=14, fontweight="bold")

    patches = [
        mpatches.Patch(color=CATEGORY_COLORS.get(c, "#97A0AF"), label=c)
        for c in categories
    ]
    ax.legend(handles=patches, loc="upper right", fontsize=8)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
