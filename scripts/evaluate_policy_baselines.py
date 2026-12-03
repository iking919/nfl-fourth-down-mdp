
from pathlib import Path

import numpy as np
import pandas as pd


INPUT_PATH = Path("results/bellman_test_values.csv")
OUTPUT_PATH = Path("results/policy_baseline_comparison.csv")


def main():
    df = pd.read_csv(INPUT_PATH)

    required_columns = {
        "optimal_action",
        "fourth_down_action",
        "yardline_100",
        "ydstogo",
        "q_go",
        "q_field_goal",
        "q_punt",
    }

    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    # Fixed heuristic: FG within 40 yards, otherwise go on <= 2 yards,
    # otherwise punt.
    estimated_fg_distance = df["yardline_100"] + 17

    heuristic = pd.Series("punt", index=df.index)
    heuristic.loc[df["ydstogo"] <= 2] = "go"
    heuristic.loc[estimated_fg_distance <= 40] = "field_goal"

    policies = {
        "learned": df["optimal_action"],
        "always_go": pd.Series("go", index=df.index),
        "always_punt": pd.Series("punt", index=df.index),
        "historical": df["fourth_down_action"],
        "heuristic": heuristic,
    }

    q_columns = {
        "go": "q_go",
        "field_goal": "q_field_goal",
        "punt": "q_punt",
    }

    rows = []

    for policy_name, actions in policies.items():
        selected_q = np.array([
            df.loc[i, q_columns[action]]
            for i, action in enumerate(actions)
        ], dtype=float)

        rows.append({
            "policy": policy_name,
            "go_count": int((actions == "go").sum()),
            "field_goal_count": int((actions == "field_goal").sum()),
            "punt_count": int((actions == "punt").sum()),
            "historical_agreement": float(
                (actions == df["fourth_down_action"]).mean()
            ),
            "learned_policy_agreement": float(
                (actions == df["optimal_action"]).mean()
            ),
            "mean_estimated_q": float(np.nanmean(selected_q)),
            "median_estimated_q": float(np.nanmedian(selected_q)),
            "infeasible_count": int(np.isnan(selected_q).sum()),
        })

    comparison = pd.DataFrame(rows)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(OUTPUT_PATH, index=False)

    print("POLICY BASELINE COMPARISON")
    print("=" * 75)
    print(comparison.round(4).to_string(index=False))
    print("\nTest decisions:", len(df))
    print("Test games:", df["game_id"].nunique())
    print("Saved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
