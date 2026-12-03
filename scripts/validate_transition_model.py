
import numpy as np
import pandas as pd
from pathlib import Path

from src.models.transition_kernel import (
    ACTIONS,
    NEXT_STATE_FEATURES,
    STATE_FEATURES,
    EmpiricalTransitionKernel,
    load_data,
    make_game_split,
)

OUTPUT_DIR = Path("results/transition_validation")


def weighted_next_state(kernel, state, action):
    """Predict next state using inverse-distance-weighted neighbors."""
    neighbors = kernel.get_neighbors(state, action)

    distances = neighbors["distance"].to_numpy(dtype=float)

    exact_matches = np.isclose(
        distances,
        0.0,
        atol=1e-10,
    )

    if exact_matches.any():
        weights = exact_matches.astype(float)
    else:
        weights = 1.0 / distances

    weights /= weights.sum()

    predictions = {
        feature: float(
            np.dot(
                weights,
                neighbors[feature].to_numpy(dtype=float),
            )
        )
        for feature in NEXT_STATE_FEATURES
    }

    support = {
        "neighbor_count": len(neighbors),
        "nearest_distance": float(distances.min()),
        "median_neighbor_distance": float(np.median(distances)),
        "mean_neighbor_distance": float(np.mean(distances)),
    }

    return predictions, support


def historical_average_next_state(kernel, state, action):
    """Predict using all temporally eligible training transitions."""
    candidates = kernel.candidates[action]

    valid_quarter = (
        candidates["next_qtr"] >= state["qtr"]
    )

    valid_clock = (
        (candidates["next_qtr"] > state["qtr"])
        | (
            (candidates["next_qtr"] == state["qtr"])
            & (
                candidates["next_time"]
                < state["game_seconds_remaining"]
            )
        )
    )

    eligible = candidates.loc[
        valid_quarter & valid_clock
    ]

    if eligible.empty:
        raise ValueError(
            f"No eligible baseline transitions for {action}"
        )

    return {
        feature: float(eligible[feature].mean())
        for feature in NEXT_STATE_FEATURES
    }


def calculate_metrics(df, features, prediction_prefix="predicted_"):
    """Calculate MAE, RMSE, and mean error."""
    rows = []

    for feature in features:
        errors = (
            df[f"{prediction_prefix}{feature}"]
            - df[f"actual_{feature}"]
        )

        rows.append({
            "feature": feature,
            "mae": float(np.mean(np.abs(errors))),
            "rmse": float(np.sqrt(np.mean(errors ** 2))),
            "mean_error": float(np.mean(errors)),
        })

    return pd.DataFrame(rows)


def calculate_reward_metrics(
    predictions,
    prediction_column,
):
    """Calculate reward prediction metrics."""
    errors = (
        predictions[prediction_column]
        - predictions["actual_reward"]
    )

    return {
        "feature": "reward",
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(errors ** 2))),
        "mean_error": float(np.mean(errors)),
    }


def evaluate_predictions(predictions, prediction_prefix):
    """Calculate next-state and reward metrics."""
    state_metrics = calculate_metrics(
        predictions,
        NEXT_STATE_FEATURES,
        prediction_prefix=prediction_prefix,
    )

    reward_metrics = pd.DataFrame([
        calculate_reward_metrics(
            predictions,
            f"{prediction_prefix}reward",
        )
    ])

    return pd.concat(
        [state_metrics, reward_metrics],
        ignore_index=True,
    )


def main():
    print("Loading transition data...")
    df = load_data()

    train, test = make_game_split(
        df,
        random_state=42,
    )

    train_nonterminal = train.loc[
        ~train["terminal"]
    ].copy()

    test_nonterminal = test.loc[
        ~test["terminal"]
    ].copy()

    print("\nDATA SPLIT")
    print("=" * 60)
    print("Training decisions:", len(train))
    print("Test decisions:", len(test))
    print("Training games:", train["game_id"].nunique())
    print("Test games:", test["game_id"].nunique())
    print("Training nonterminal:", len(train_nonterminal))
    print("Test nonterminal:", len(test_nonterminal))

    print("\nFITTING TRANSITION KERNEL")
    print("=" * 60)

    kernel = EmpiricalTransitionKernel(k=30)
    kernel.fit(train_nonterminal)

    results = []

    for _, observation in test_nonterminal.iterrows():
        state = observation[STATE_FEATURES].to_dict()
        action = observation["fourth_down_action"]

        knn_prediction, support = weighted_next_state(
            kernel,
            state,
            action,
        )

        baseline_prediction = historical_average_next_state(
            kernel,
            state,
            action,
        )

        row = {
            "game_id": observation["game_id"],
            "play_id": observation["play_id"],
            "action": action,
            "actual_reward": float(observation["reward"]),
            "predicted_reward": (
                knn_prediction["next_score_diff_team"]
                - float(observation["score_diff_team"])
            ),
            "baseline_predicted_reward": (
                baseline_prediction["next_score_diff_team"]
                - float(observation["score_diff_team"])
            ),
            **support,
        }

        for feature in NEXT_STATE_FEATURES:
            row[f"actual_{feature}"] = float(
                observation[feature]
            )
            row[f"predicted_{feature}"] = (
                knn_prediction[feature]
            )
            row[f"baseline_predicted_{feature}"] = (
                baseline_prediction[feature]
            )

        results.append(row)

    predictions = pd.DataFrame(results)

    # ---------------------------------------------------------
    # Overall KNN metrics
    # ---------------------------------------------------------
    knn_metrics = evaluate_predictions(
        predictions,
        "predicted_",
    )

    print("\nOVERALL KNN NEXT-STATE PREDICTION")
    print("=" * 60)
    print(
        knn_metrics.to_string(
            index=False,
            float_format="%.4f",
        )
    )

    # ---------------------------------------------------------
    # Historical-average baseline metrics
    # ---------------------------------------------------------
    baseline_metrics = evaluate_predictions(
        predictions,
        "baseline_predicted_",
    )

    # ---------------------------------------------------------
    # Direct comparison
    # ---------------------------------------------------------
    comparison = knn_metrics[
        ["feature", "mae", "rmse"]
    ].merge(
        baseline_metrics[["feature", "mae", "rmse"]],
        on="feature",
        suffixes=("_knn", "_baseline"),
    )

    comparison["mae_improvement_pct"] = (
        100.0
        * (
            comparison["mae_baseline"]
            - comparison["mae_knn"]
        )
        / comparison["mae_baseline"].replace(0, np.nan)
    )

    print("\nKNN VS. ACTION-CONDITIONED HISTORICAL AVERAGE")
    print("=" * 90)
    print(
        comparison.to_string(
            index=False,
            float_format="%.4f",
        )
    )

    # ---------------------------------------------------------
    # Per-action comparison
    # ---------------------------------------------------------
    print("\nPREDICTION METRICS BY ACTION")
    print("=" * 60)

    action_comparisons = []

    for action in ACTIONS:
        subset = predictions.loc[
            predictions["action"] == action
        ].copy()

        if subset.empty:
            continue

        action_knn = evaluate_predictions(
            subset,
            "predicted_",
        )

        action_baseline = evaluate_predictions(
            subset,
            "baseline_predicted_",
        )

        action_comparison = action_knn[
            ["feature", "mae", "rmse"]
        ].merge(
            action_baseline[["feature", "mae", "rmse"]],
            on="feature",
            suffixes=("_knn", "_baseline"),
        )

        action_comparison["mae_improvement_pct"] = (
            100.0
            * (
                action_comparison["mae_baseline"]
                - action_comparison["mae_knn"]
            )
            / action_comparison["mae_baseline"].replace(0, np.nan)
        )

        action_comparison.insert(0, "action", action)
        action_comparisons.append(action_comparison)

        print(f"\n{action.upper()} (n={len(subset)})")
        print(
            action_comparison.to_string(
                index=False,
                float_format="%.4f",
            )
        )

    # ---------------------------------------------------------
    # Neighbor support
    # ---------------------------------------------------------
    print("\nNEIGHBOR SUPPORT")
    print("=" * 60)

    support_summary = predictions.groupby("action")[
        [
            "neighbor_count",
            "nearest_distance",
            "median_neighbor_distance",
            "mean_neighbor_distance",
        ]
    ].agg(["mean", "median", "min", "max"])

    print(support_summary.round(4))

    # ---------------------------------------------------------
    # Save outputs
    # ---------------------------------------------------------
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    predictions.to_csv(
        OUTPUT_DIR / "nonterminal_predictions_seed_42.csv",
        index=False,
    )

    knn_metrics.to_csv(
        OUTPUT_DIR / "knn_metrics_seed_42.csv",
        index=False,
    )

    baseline_metrics.to_csv(
        OUTPUT_DIR / "baseline_metrics_seed_42.csv",
        index=False,
    )

    comparison.to_csv(
        OUTPUT_DIR / "knn_vs_baseline_seed_42.csv",
        index=False,
    )

    if action_comparisons:
        pd.concat(
            action_comparisons,
            ignore_index=True,
        ).to_csv(
            OUTPUT_DIR / "action_comparisons_seed_42.csv",
            index=False,
        )

    support_summary.to_csv(
        OUTPUT_DIR / "neighbor_support_seed_42.csv",
    )

    print("\nSaved validation outputs to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
