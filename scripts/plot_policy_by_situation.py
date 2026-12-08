from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch


INPUT_DIR = Path("results/policy_behavior")
OUTPUT_PATH = Path("figures/policy_by_situation.png")
PDF_PATH = OUTPUT_PATH.with_suffix(".pdf")
ACTION_SPECS = (
    ("go", "Go", "#377eb8"),
    ("field_goal", "Field goal", "#ff9f35"),
    ("punt", "Punt", "#4daf4a"),
)
GROUPS = (
    (
        "score_situation",
        "By score situation",
        ("Trailing", "Tied", "Leading"),
    ),
    (
        "field_position",
        "By field position",
        (
            "Opponent red zone (1-20)",
            "Opponent 21-40",
            "Midfield (41-60)",
            "Own 21-40",
            "Own 20-1",
        ),
    ),
)
LABEL_THRESHOLD = 8.0


def load_group_counts(name, categories):
    input_path = INPUT_DIR / f"{name}_counts.csv"
    df = pd.read_csv(input_path, index_col=0)
    required_columns = {
        *(action for action, _, _ in ACTION_SPECS),
        "total",
    }
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(
            f"{input_path} is missing columns: {sorted(missing)}"
        )

    missing_categories = set(categories) - set(df.index)
    if missing_categories:
        raise ValueError(
            f"{input_path} is missing categories: "
            f"{sorted(missing_categories)}"
        )

    return df.loc[list(categories)]


def add_panel(ax, counts, title):
    categories = list(counts.index)
    positions = range(len(categories))
    left = [0.0] * len(categories)
    totals = counts["total"].to_numpy(dtype=float)

    for action, _, color in ACTION_SPECS:
        values = counts[action].to_numpy(dtype=float)
        percentages = 100 * values / totals
        bars = ax.barh(
            positions,
            percentages,
            left=left,
            height=0.58,
            color=color,
            edgecolor="white",
            linewidth=0.8,
            zorder=3,
        )

        for bar, start, width in zip(bars, left, percentages):
            if width >= LABEL_THRESHOLD:
                ax.text(
                    start + width / 2,
                    bar.get_y() + bar.get_height() / 2,
                    f"{width:.0f}%",
                    ha="center",
                    va="center",
                    fontsize=9,
                    fontweight="bold",
                    color="#17212b" if action == "field_goal" else "white",
                )

        left = [start + width for start, width in zip(left, percentages)]

    ax.set_yticks(positions, categories)
    ax.invert_yaxis()
    ax.set_xlim(0, 114)
    ax.set_xticks(range(0, 101, 20))
    ax.set_xlabel("Share of recommendations (%)", labelpad=9)
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
    ax.set_axisbelow(True)
    ax.xaxis.grid(color="#dedede", linestyle="--", linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", labelsize=9.5)

    for position, total in zip(positions, totals):
        ax.text(
            102,
            position,
            f"n={int(total)}",
            ha="left",
            va="center",
            fontsize=9,
            clip_on=False,
        )


def main():
    group_counts = [
        load_group_counts(name, categories)
        for name, _, categories in GROUPS
    ]
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(13.2, 7.2),
        gridspec_kw={"width_ratios": (1.0, 1.35)},
    )

    for ax, counts, (_, title, _) in zip(axes, group_counts, GROUPS):
        add_panel(ax, counts, title)

    fig.suptitle(
        "Bellman Policy Recommendations by Game Situation",
        fontsize=16,
        fontweight="bold",
        y=0.98,
    )
    legend_handles = [
        Patch(facecolor=color, edgecolor="white", label=label)
        for _, label, color in ACTION_SPECS
    ]
    fig.legend(
        handles=legend_handles,
        title="Recommended action",
        loc="upper center",
        bbox_to_anchor=(0.5, 0.91),
        ncol=3,
        frameon=False,
        fontsize=10,
        title_fontsize=10,
        columnspacing=2,
    )
    fig.text(
        0.5,
        0.035,
        "Percentages are within each group; n is the number of held-out "
        "decisions. Segment labels below 8% are omitted for clarity.",
        ha="center",
        fontsize=9,
    )
    fig.subplots_adjust(
        left=0.16,
        right=0.97,
        top=0.80,
        bottom=0.16,
        wspace=0.38,
    )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PATH, dpi=400, bbox_inches="tight")
    fig.savefig(PDF_PATH, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUTPUT_PATH} and {PDF_PATH}")


if __name__ == "__main__":
    main()
