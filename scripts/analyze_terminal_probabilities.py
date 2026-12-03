
from pathlib import Path

import pandas as pd

INPUT_PATH = Path("results/bellman_test_values.csv")
OUTPUT_DIR = Path("results/terminal_diagnostics")


def main():
    df = pd.read_csv(INPUT_PATH)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Select the terminal probability associated with the recommended action.
    df["recommended_terminal_probability"] = [
        row[f"p_terminal_{row['optimal_action']}"]
        for _, row in df.iterrows()
    ]

    # 1. Terminal probabilities by action and quarter.
    quarter_tables = []

    for action in ["go", "field_goal", "punt"]:
        column = f"p_terminal_{action}"

        summary = (
            df.groupby("qtr")[column]
            .agg(["count", "mean", "median", "max"])
            .reset_index()
        )
        summary.insert(1, "action", action)
        quarter_tables.append(summary)

        print(f"\n{action.upper()} — TERMINAL PROBABILITY BY QUARTER")
        print(summary.round(4).to_string(index=False))

    quarter_results = pd.concat(quarter_tables, ignore_index=True)
    quarter_results.to_csv(
        OUTPUT_DIR / "terminal_probability_by_quarter.csv",
        index=False,
    )

    # 2. Recommended-action terminal probability by game clock.
    df["clock_bucket"] = pd.cut(
        df["game_seconds_remaining"],
        bins=[0, 60, 120, 300, 600, 1200, 2400, 3600],
        labels=[
            "0-1 min",
            "1-2 min",
            "2-5 min",
            "5-10 min",
            "10-20 min",
            "20-40 min",
            "40-60 min",
        ],
        include_lowest=True,
    )

    clock_results = (
        df.groupby("clock_bucket", observed=True)[
            "recommended_terminal_probability"
        ]
        .agg(["count", "mean", "median", "max"])
        .reset_index()
    )

    print("\nRECOMMENDED-ACTION TERMINAL PROBABILITY BY CLOCK")
    print(clock_results.round(4).to_string(index=False))

    clock_results.to_csv(
        OUTPUT_DIR / "recommended_terminal_probability_by_clock.csv",
        index=False,
    )

    # 3. Recommended-action terminal probability by recommended action.
    action_results = (
        df.groupby("optimal_action")["recommended_terminal_probability"]
        .agg(["count", "mean", "median", "std", "min", "max"])
        .reset_index()
    )

    print("\nRECOMMENDED-ACTION TERMINAL PROBABILITY BY ACTION")
    print(action_results.round(4).to_string(index=False))

    action_results.to_csv(
        OUTPUT_DIR / "recommended_terminal_probability_by_action.csv",
        index=False,
    )

    # 4. Ten highest recommended-action terminal probabilities.
    columns = [
        "game_id",
        "play_id",
        "qtr",
        "game_seconds_remaining",
        "score_diff_team",
        "yardline_100",
        "ydstogo",
        "optimal_action",
        "recommended_terminal_probability",
    ]

    top10 = df.nlargest(
        10, "recommended_terminal_probability"
    )[columns]

    print("\nTOP 10 RECOMMENDED-ACTION TERMINAL PROBABILITIES")
    print(top10.to_string(index=False))

    top10.to_csv(
        OUTPUT_DIR / "top_10_terminal_probabilities.csv",
        index=False,
    )

    print("\nSaved terminal diagnostics to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
