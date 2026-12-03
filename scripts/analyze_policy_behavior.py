
from pathlib import Path

import pandas as pd


INPUT_PATH = Path("results/bellman_test_values.csv")
OUTPUT_DIR = Path("results/policy_behavior")


def add_buckets(df):
    df = df.copy()

    df["score_situation"] = pd.cut(
        df["score_diff_team"],
        bins=[-float("inf"), -0.5, 0.5, float("inf")],
        labels=["Trailing", "Tied", "Leading"],
    )

    df["field_position"] = pd.cut(
        df["yardline_100"],
        bins=[0, 20, 40, 60, 80, 100],
        labels=[
            "Opponent red zone (1-20)",
            "Opponent 21-40",
            "Midfield (41-60)",
            "Own 21-40",
            "Own 20-1",
        ],
        include_lowest=True,
    )

    df["yards_to_go_bucket"] = pd.cut(
        df["ydstogo"],
        bins=[0, 2, 5, 10, float("inf")],
        labels=["1-2", "3-5", "6-10", "11+"],
        include_lowest=True,
    )

    df["time_bucket"] = pd.cut(
        df["game_seconds_remaining"] / 60,
        bins=[0, 2, 5, 10, 15, 20, 30, 60],
        labels=[
            "0-2 min",
            "2-5 min",
            "5-10 min",
            "10-15 min",
            "15-20 min",
            "20-30 min",
            "30+ min",
        ],
        include_lowest=True,
    )

    return df


def save_breakdown(df, feature, name):
    counts = pd.crosstab(
        df[feature],
        df["optimal_action"],
        dropna=False,
    )

    percentages = pd.crosstab(
        df[feature],
        df["optimal_action"],
        normalize="index",
        dropna=False,
    ).mul(100)

    # Include all action columns, even if a group has zero selections.
    for action in ["field_goal", "go", "punt"]:
        if action not in counts.columns:
            counts[action] = 0
        if action not in percentages.columns:
            percentages[action] = 0.0

    counts = counts[["field_goal", "go", "punt"]]
    percentages = percentages[["field_goal", "go", "punt"]]

    counts["total"] = counts.sum(axis=1)
    percentages = percentages.round(2)

    counts.to_csv(OUTPUT_DIR / f"{name}_counts.csv")
    percentages.to_csv(OUTPUT_DIR / f"{name}_percentages.csv")

    print(f"\n{name.upper()} — COUNTS")
    print(counts.to_string())

    print(f"\n{name.upper()} — PERCENTAGES")
    print(percentages.to_string())


def main():
    df = pd.read_csv(INPUT_PATH)
    df = add_buckets(df)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("POLICY BEHAVIOR ANALYSIS")
    print("=" * 65)
    print("Test decisions:", len(df))
    print("Test games:", df["game_id"].nunique())

    features = {
        "quarter": "qtr",
        "score_situation": "score_situation",
        "field_position": "field_position",
        "yards_to_go": "yards_to_go_bucket",
        "game_clock": "time_bucket",
    }

    for name, feature in features.items():
        save_breakdown(df, feature, name)

    print("\nSaved behavior tables to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
