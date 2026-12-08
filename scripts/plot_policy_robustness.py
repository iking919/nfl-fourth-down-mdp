from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


SEEDS = (21, 42, 84, 123)
ACTION_SPECS = (
    ("go", "Go", "#377eb8"),
    ("field_goal", "Field goal", "#ff9f35"),
    ("punt", "Punt", "#4daf4a"),
)
INPUT_DIR = Path("results/split_robustness")
OUTPUT_PATH = Path("figures/policy_robustness.png")
PDF_PATH = OUTPUT_PATH.with_suffix(".pdf")


def load_seed_results():
    rows = []

    for seed in SEEDS:
        input_path = INPUT_DIR / f"seed_{seed}_bellman_test_values.csv"
        df = pd.read_csv(input_path)

        if "optimal_action" not in df.columns:
            raise ValueError(f"{input_path} is missing the optimal_action column")
        if df.empty:
            raise ValueError(f"{input_path} contains no held-out decisions")

        observed_actions = set(df["optimal_action"].dropna())
        expected_actions = {action for action, _, _ in ACTION_SPECS}
        if not observed_actions.issubset(expected_actions):
            raise ValueError(
                f"{input_path} contains unexpected actions: "
                f"{sorted(observed_actions - expected_actions)}"
            )

        shares = df["optimal_action"].value_counts(normalize=True).mul(100)
        rows.append(
            {
                "seed": seed,
                "count": len(df),
                **{action: shares.get(action, 0.0) for action, _, _ in ACTION_SPECS},
            }
        )

    return rows


def main():
    rows = load_seed_results()
    fig, ax = plt.subplots(figsize=(11.5, 7.2))

    bar_height = 0.22
    action_offsets = (bar_height, 0, -bar_height)

    for row_index, row in enumerate(rows):
        y = len(rows) - 1 - row_index
        for (action, label, color), offset in zip(ACTION_SPECS, action_offsets):
            share = row[action]
            ax.barh(
                y + offset,
                share,
                height=bar_height * 0.88,
                color=color,
                edgecolor="white",
                linewidth=0.7,
                label=label if row_index == 0 else None,
                zorder=3,
            )
            ax.annotate(
                f"{share:.1f}%",
                (share, y + offset),
                xytext=(6, 0),
                textcoords="offset points",
                ha="left",
                va="center",
                fontsize=10,
            )

    tick_positions = [
        len(rows) - 1 - index for index in range(len(rows))
    ]
    ax.set_yticks(
        tick_positions,
        [
            f"Seed {row['seed']} (n={row['count']})"
            for row in rows
        ],
    )
    ax.set_xlim(0, 82)
    ax.set_ylim(-0.65, len(rows) - 0.35)
    ax.set_xlabel("Share of held-out decisions (%)", labelpad=10)
    fig.suptitle(
        "Bellman Policy Recommendations Across Four Game-Level Splits",
        fontsize=16,
        fontweight="bold",
        y=0.98,
    )
    ax.set_axisbelow(True)
    ax.xaxis.grid(color="#d9d9d9", linestyle="--", linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", labelsize=10)

    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.91),
        ncol=3,
        frameon=False,
        fontsize=10,
        columnspacing=2,
    )
    fig.text(
        0.5,
        0.035,
        "Each split uses a different game-level train/test partition.",
        ha="center",
        fontsize=9.5,
    )
    fig.subplots_adjust(left=0.19, right=0.97, top=0.80, bottom=0.16)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PATH, dpi=400, bbox_inches="tight")
    fig.savefig(PDF_PATH, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUTPUT_PATH} and {PDF_PATH}")


if __name__ == "__main__":
    main()
