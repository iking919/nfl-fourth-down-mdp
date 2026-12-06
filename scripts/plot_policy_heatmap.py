
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


INPUT_PATH = Path(
    "results/split_robustness/seed_42_bellman_test_values.csv"
)
OUTPUT_PATH = Path("figures/policy_heatmap.png")

df = pd.read_csv(INPUT_PATH)

# Validate the columns used in the figure.
required = {"yardline_100", "ydstogo", "optimal_action"}
missing = required - set(df.columns)

if missing:
    raise ValueError(f"Missing columns: {sorted(missing)}")

df = df.copy()

# Field position, measured in yards to the opponent's end zone.
field_bins = [0, 20, 40, 60, 80, 100]
field_labels = [
    "Opponent 1–20",
    "Opponent 21–40",
    "Midfield 41–60",
    "Own 21–40",
    "Own 1–20",
]

df["field_position"] = pd.cut(
    df["yardline_100"],
    bins=field_bins,
    labels=field_labels,
    include_lowest=True,
)

# Distance needed for a first down.
distance_bins = [0, 3, 6, 10, np.inf]
distance_labels = ["1–3", "4–6", "7–10", "11+"]

df["yards_to_go_bin"] = pd.cut(
    df["ydstogo"],
    bins=distance_bins,
    labels=distance_labels,
    include_lowest=True,
)

df["optimal_action"] = (
    df["optimal_action"].astype(str).str.strip().str.lower()
)

actions = [
    ("go", "Go for it"),
    ("field_goal", "Field goal"),
    ("punt", "Punt"),
]

# Confirm that all actions are recognized.
expected_actions = {action for action, _ in actions}
observed_actions = set(df["optimal_action"].dropna())

if not observed_actions.issubset(expected_actions):
    raise ValueError(
        f"Unexpected action labels: {observed_actions - expected_actions}"
    )

# Preserve a consistent order on both axes.
field_order = field_labels
distance_order = distance_labels

fig, axes = plt.subplots(
    1, 3,
    figsize=(16, 6),
    sharey=True,
)

for ax, (action, title) in zip(axes, actions):

    # Count recommendations and total decisions in each cell.
    grouped = (
        df.assign(
            selected=(df["optimal_action"] == action).astype(int)
        )
        .groupby(
            ["field_position", "yards_to_go_bin"],
            observed=False,
        )
        .agg(
            selected=("selected", "sum"),
            total=("selected", "size"),
        )
        .reindex(
            pd.MultiIndex.from_product(
                [field_order, distance_order],
                names=["field_position", "yards_to_go_bin"],
            )
        )
    )

    grouped["percentage"] = (
        100 * grouped["selected"] / grouped["total"].replace(0, np.nan)
    )

    percentages = grouped["percentage"].unstack().reindex(
        index=field_order,
        columns=distance_order,
    )

    counts = grouped["total"].unstack().reindex(
        index=field_order,
        columns=distance_order,
    )

    values = percentages.to_numpy(dtype=float)

    image = ax.imshow(
        np.ma.masked_invalid(values),
        cmap="Greys",
        vmin=0,
        vmax=100,
        aspect="auto",
    )

    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xticks(range(len(distance_order)))
    ax.set_xticklabels(distance_order)
    ax.set_yticks(range(len(field_order)))
    ax.set_yticklabels(field_order)
    ax.set_xlabel("Yards to go")

    # Display percentage and sample size in each cell.
    for row in range(len(field_order)):
        for col in range(len(distance_order)):
            percentage = percentages.iloc[row, col]
            count = counts.iloc[row, col]

            if pd.notna(percentage) and pd.notna(count):
                text_color = (
                    "white" if percentage >= 65 else "black"
                )

                ax.text(
                    col,
                    row,
                    f"{percentage:.0f}%\n(n={int(count)})",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color=text_color,
                )

    # Cell boundaries.
    ax.set_xticks(np.arange(-0.5, len(distance_order), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(field_order), 1), minor=True)
    ax.grid(which="minor", color="black", linewidth=0.7)
    ax.tick_params(which="minor", bottom=False, left=False)

axes[0].set_ylabel("Field position")

fig.suptitle(
    "Learned Fourth-Down Policy by Field Position and Distance",
    fontsize=15,
    fontweight="bold",
)

fig.text(
    0.5,
    0.025,
    "Cell values show the percentage of held-out states assigned "
    "to each action; n denotes the number of observations.",
    ha="center",
    fontsize=9,
)

colorbar = fig.colorbar(
    image,
    ax=axes,
    fraction=0.025,
    pad=0.03,
)
colorbar.set_label("States assigned to action (%)")

fig.subplots_adjust(
    left=0.16,
    right=0.90,
    bottom=0.17,
    top=0.85,
    wspace=0.15,
)

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")
plt.close(fig)

print(f"Saved {OUTPUT_PATH}")
