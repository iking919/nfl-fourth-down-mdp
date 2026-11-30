
import numpy as np
import pandas as pd

from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from src.models.transition_kernel import (
    ACTIONS,
    STATE_FEATURES,
    load_data,
    make_game_split,
)


THRESHOLD_PERCENTILES = [50, 75, 90]
K_NEIGHBORS = 30


def count_temporally_valid_candidates(candidates, state):
    """Apply the same temporal conditions as the transition kernel."""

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

    return int((valid_quarter & valid_clock).sum())


def main():
    df = load_data()
    train, test = make_game_split(df)

    train = train.loc[~train["terminal"]].copy()
    test = test.loc[~test["terminal"]].copy()

    print("\nTRANSITION ACTION-SUPPORT ANALYSIS")
    print("=" * 75)
    print("Training nonterminal observations:", len(train))
    print("Testing nonterminal observations:", len(test))
    print("Training games:", train["game_id"].nunique())
    print("Testing games:", test["game_id"].nunique())

    if train[STATE_FEATURES].isna().any().any():
        raise ValueError("Missing values found in training state features.")

    if test[STATE_FEATURES].isna().any().any():
        raise ValueError("Missing values found in test state features.")

    # Match the scaling approach used by EmpiricalTransitionKernel.
    scaler = StandardScaler()
    scaler.fit(train[STATE_FEATURES])

    train_scaled = scaler.transform(train[STATE_FEATURES])
    test_scaled = scaler.transform(test[STATE_FEATURES])

    distances_by_action = {}
    thresholds_by_action = {}
    temporal_counts_by_action = {}

    # Keep action-specific candidate pools.
    candidates_by_action = {
        action: train.loc[
            train["fourth_down_action"] == action
        ].copy()
        for action in ACTIONS
    }

    print("\nTRAINING ACTION SUPPORT")
    print("=" * 75)

    for action in ACTIONS:
        mask = train["fourth_down_action"].to_numpy() == action
        action_states = train_scaled[mask]

        if len(action_states) < 2:
            raise ValueError(
                f"Not enough training observations for {action}."
            )

        # Fit on same-action training states.
        neighbors = NearestNeighbors(
            n_neighbors=1,
            metric="euclidean",
        )
        neighbors.fit(action_states)

        # Exclude each observation from its own nearest neighbor.
        leave_one_out_distances, _ = neighbors.kneighbors(
            n_neighbors=1
        )
        reference_distances = leave_one_out_distances[:, 0]

        # Measure held-out states against this action's training data.
        test_distances, _ = neighbors.kneighbors(
            test_scaled,
            n_neighbors=1,
        )

        distances_by_action[action] = test_distances[:, 0]

        thresholds_by_action[action] = {
            percentile: np.percentile(
                reference_distances,
                percentile,
            )
            for percentile in THRESHOLD_PERCENTILES
        }

        print(
            f"{action:12s} "
            f"training={len(action_states):4d} "
            f"reference median={np.median(reference_distances):.4f} "
            f"reference p90={np.percentile(reference_distances, 90):.4f}"
        )

    # ---------------------------------------------------------------
    # Temporal support
    # ---------------------------------------------------------------

    print("\nTEMPORALLY ELIGIBLE TRANSITION SUPPORT")
    print("=" * 75)
    print(
        f"Counts represent historical nonterminal transitions "
        f"remaining after temporal filtering (k={K_NEIGHBORS})."
    )

    temporal_results = pd.DataFrame(
        index=np.arange(len(test))
    )

    for action in ACTIONS:
        candidates = candidates_by_action[action]

        counts = []

        for _, row in test.iterrows():
            state = row[STATE_FEATURES].to_dict()

            eligible_count = count_temporally_valid_candidates(
                candidates,
                state,
            )

            counts.append(eligible_count)

        temporal_counts_by_action[action] = np.asarray(counts)
        temporal_results[action] = counts

        values = temporal_counts_by_action[action]

        print(f"\n{action.upper()}")
        print("Minimum eligible candidates:", int(values.min()))
        print("10th percentile:", float(np.percentile(values, 10)))
        print("Median:", float(np.median(values)))
        print("90th percentile:", float(np.percentile(values, 90)))
        print("Maximum:", int(values.max()))
        print("Zero eligible candidates:", int((values == 0).sum()))
        print(
            f"Fewer than {K_NEIGHBORS} candidates:",
            int((values < K_NEIGHBORS).sum()),
        )

    print("\nCOMBINED TEMPORAL SUPPORT")
    print("=" * 75)

    all_three_supported = np.logical_and.reduce([
        temporal_counts_by_action[action] >= 1
        for action in ACTIONS
    ])

    all_three_at_least_k = np.logical_and.reduce([
        temporal_counts_by_action[action] >= K_NEIGHBORS
        for action in ACTIONS
    ])

    print(
        "States with at least one eligible candidate for all actions:",
        f"{all_three_supported.sum()}/{len(test)}",
        f"({all_three_supported.mean():.1%})",
    )

    print(
        f"States with at least {K_NEIGHBORS} eligible candidates "
        "for all actions:",
        f"{all_three_at_least_k.sum()}/{len(test)}",
        f"({all_three_at_least_k.mean():.1%})",
    )

    # ---------------------------------------------------------------
    # Existing geometric support analysis
    # ---------------------------------------------------------------

    results = pd.DataFrame({
        "action": test["fourth_down_action"].to_numpy(),
    })

    for action in ACTIONS:
        results[f"distance_{action}"] = distances_by_action[action]

    print("\nHELD-OUT NEAREST-NEIGHBOR DISTANCES")
    print("=" * 75)

    for action in ACTIONS:
        distances = distances_by_action[action]

        print(f"\n{action.upper()}")
        print("Median:", round(np.median(distances), 4))
        print("75th percentile:", round(np.percentile(distances, 75), 4))
        print("90th percentile:", round(np.percentile(distances, 90), 4))
        print("95th percentile:", round(np.percentile(distances, 95), 4))

    print("\nACTION-SPECIFIC GEOMETRIC SUPPORT COVERAGE")
    print("=" * 75)
    print(
        "Thresholds are calibrated from within-action, "
        "leave-one-out training distances."
    )

    for percentile in THRESHOLD_PERCENTILES:
        print(f"\nREFERENCE THRESHOLD: TRAINING P{percentile}")

        supported = {}

        for action in ACTIONS:
            threshold = thresholds_by_action[action][percentile]
            distances = distances_by_action[action]
            supported[action] = distances <= threshold

            print(
                f"{action:12s} "
                f"threshold={threshold:.4f} "
                f"supported={supported[action].sum():4d}/"
                f"{len(test):4d} "
                f"({supported[action].mean():.1%})"
            )

        all_three = np.logical_and.reduce(
            [supported[action] for action in ACTIONS]
        )

        print(
            f"{'ALL THREE':12s} "
            f"supported={all_three.sum():4d}/"
            f"{len(test):4d} "
            f"({all_three.mean():.1%})"
        )

    print("\nSUPPORT BY OBSERVED TEST ACTION")
    print("=" * 75)

    for observed_action in ACTIONS:
        subset = results.loc[results["action"] == observed_action]
        temporal_subset = temporal_results.loc[
            results["action"] == observed_action
        ]

        print(
            f"\nObserved action: {observed_action.upper()} "
            f"(n={len(subset)})"
        )

        for alternative_action in ACTIONS:
            column = f"distance_{alternative_action}"
            temporal_values = temporal_subset[alternative_action]

            print(
                f"  {alternative_action:12s} "
                f"geometric median={subset[column].median():.4f} "
                f"geometric p90={subset[column].quantile(0.90):.4f} "
                f"temporal median={temporal_values.median():.1f} "
                f"temporal min={temporal_values.min()}"
            )

    print("\nACTION-SUPPORT ANALYSIS COMPLETE")


if __name__ == "__main__":
    main()
