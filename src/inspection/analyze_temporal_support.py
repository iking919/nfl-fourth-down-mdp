import numpy as np
import pandas as pd

from src.models.transition_kernel import (
    ACTIONS,
    STATE_FEATURES,
    EmpiricalTransitionKernel,
    load_data,
    make_game_split,
)


def main():
    df = load_data()
    train, test = make_game_split(df)

    kernel = EmpiricalTransitionKernel(k=30)
    kernel.fit(train)

    test = test.loc[~test["terminal"]].copy()

    results = []

    for _, row in test.iterrows():
        state = row[STATE_FEATURES].to_dict()

        for action in ACTIONS:
            candidates = kernel.candidates[action]

            # A historical transition cannot move backward
            # in game time, except for Q4 -> Q5 overtime.
            valid_quarter = (
                candidates["next_qtr"] >= state["qtr"]
            )

            valid_clock = (
                (candidates["next_qtr"] > state["qtr"])
                | (
                    (candidates["next_qtr"] == state["qtr"])
                    & (
                        candidates["next_time"]
                        <= state["game_seconds_remaining"]
                    )
                )
            )

            eligible = candidates.loc[
                valid_quarter & valid_clock
            ]

            results.append({
                "observed_action": row["fourth_down_action"],
                "candidate_action": action,
                "eligible_count": len(eligible),
                "total_candidates": len(candidates),
                "eligible_fraction": len(eligible) / len(candidates),
            })

    results = pd.DataFrame(results)

    print("TEMPORAL SUPPORT ANALYSIS")
    print("=" * 70)
    print("Held-out nonterminal states:", len(test))

    print("\nSUPPORT BY CANDIDATE ACTION")
    print("=" * 70)

    summary = results.groupby("candidate_action").agg(
        mean_eligible=("eligible_count", "mean"),
        median_eligible=("eligible_count", "median"),
        minimum_eligible=("eligible_count", "min"),
        zero_support=("eligible_count", lambda x: (x == 0).sum()),
        mean_fraction=("eligible_fraction", "mean"),
    )

    print(summary.round(3).to_string())

    print("\nSUPPORT BY OBSERVED ACTION")
    print("=" * 70)

    by_observed = results.groupby(
        ["observed_action", "candidate_action"]
    )["eligible_count"].agg(
        ["mean", "median", "min"]
    )

    print(by_observed.round(2).to_string())

    print("\nSTATES WITH NO VALID CANDIDATES")
    print("=" * 70)

    for action in ACTIONS:
        count = (
            results.loc[
                results["candidate_action"] == action,
                "eligible_count",
            ] == 0
        ).sum()

        print(f"{action:12s}: {count}")

    print("\nTEMPORAL SUPPORT ANALYSIS COMPLETE")


if __name__ == "__main__":
    main()
