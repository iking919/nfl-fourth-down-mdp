import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.models.transition_kernel import (
    ACTIONS,
    STATE_FEATURES,
    TerminalRewardSampler,
    load_data,
    make_game_split,
)


OUTPUT_DIR = "results/transition_validation"
SEED = 42


def weighted_expected_reward(sampler, state, action):
    """Return the exact weighted-mean reward implied by the sampler."""
    state_df = pd.DataFrame([state], columns=STATE_FEATURES)
    scaled_state = sampler.scaler.transform(state_df)

    distances, indices = sampler.models[action].kneighbors(
        scaled_state
    )

    distances = distances[0]
    neighbors = sampler.candidates[action].iloc[indices[0]]

    exact_matches = np.isclose(distances, 0.0, atol=1e-10)

    if exact_matches.any():
        weights = exact_matches.astype(float)
    else:
        weights = 1.0 / distances

    weights = weights / weights.sum()

    rewards = neighbors["reward"].to_numpy(dtype=float)
    prediction = float(np.dot(weights, rewards))

    return prediction, len(neighbors), float(distances[0]), float(
        np.dot(weights, distances)
    )


def regression_metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    return {
        "n": len(actual),
        "mae": mean_absolute_error(actual, predicted),
        "rmse": np.sqrt(mean_squared_error(actual, predicted)),
        "mean_error": float(np.mean(predicted - actual)),
        "actual_mean": float(np.mean(actual)),
        "predicted_mean": float(np.mean(predicted)),
    }



def cluster_bootstrap_mae_improvement(
    predictions,
    n_bootstrap=5000,
    random_state=42,
):
    """
    Bootstrap paired MAE improvement by resampling entire games.

    Positive improvement means KNN has lower MAE than the
    historical action-conditioned mean.
    """
    rng = np.random.default_rng(random_state)

    games = predictions["game_id"].drop_duplicates().to_numpy()

    if len(games) < 2:
        raise ValueError("Need at least two games for cluster bootstrap.")

    game_indices = {
        game: predictions.index[
            predictions["game_id"] == game
        ].to_numpy()
        for game in games
    }

    knn_errors = (
        predictions["knn_expected_reward"]
        - predictions["actual_reward"]
    ).abs().to_numpy()

    baseline_errors = (
        predictions["historical_mean_reward"]
        - predictions["actual_reward"]
    ).abs().to_numpy()

    # Map original DataFrame indices to positional array indices.
    index_to_position = {
        index: position
        for position, index in enumerate(predictions.index)
    }

    game_positions = {
        game: np.array(
            [index_to_position[index] for index in indices],
            dtype=int,
        )
        for game, indices in game_indices.items()
    }

    observed_knn_mae = knn_errors.mean()
    observed_baseline_mae = baseline_errors.mean()
    observed_difference = observed_baseline_mae - observed_knn_mae

    bootstrap_differences = []

    for _ in range(n_bootstrap):
        sampled_games = rng.choice(
            games,
            size=len(games),
            replace=True,
        )

        sampled_positions = np.concatenate(
            [game_positions[game] for game in sampled_games]
        )

        knn_mae = knn_errors[sampled_positions].mean()
        baseline_mae = baseline_errors[sampled_positions].mean()

        bootstrap_differences.append(
            baseline_mae - knn_mae
        )

    bootstrap_differences = np.asarray(bootstrap_differences)

    ci_lower, ci_upper = np.percentile(
        bootstrap_differences,
        [2.5, 97.5],
    )

    return {
        "n_games": len(games),
        "n_observations": len(predictions),
        "n_bootstrap": n_bootstrap,
        "observed_knn_mae": observed_knn_mae,
        "observed_baseline_mae": observed_baseline_mae,
        "observed_mae_improvement": observed_difference,
        "observed_improvement_pct": (
            100.0 * observed_difference / observed_baseline_mae
        ),
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "bootstrap_probability_positive": np.mean(
            bootstrap_differences > 0
        ),
    }


def main():
    import os

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Loading transition data...")
    df = load_data()

    train, test = make_game_split(
        df,
        random_state=SEED,
    )

    train_terminal = train.loc[train["terminal"]].copy()
    test_terminal = test.loc[test["terminal"]].copy()

    print("\nDATA SPLIT")
    print("=" * 60)
    print(f"Training decisions: {len(train):,}")
    print(f"Test decisions: {len(test):,}")
    print(f"Training terminal observations: {len(train_terminal):,}")
    print(f"Test terminal observations: {len(test_terminal):,}")
    print(f"Training games: {train['game_id'].nunique():,}")
    print(f"Test games: {test['game_id'].nunique():,}")

    print("\nFitting terminal reward sampler...")
    sampler = TerminalRewardSampler(k=30)
    sampler.fit(train)

    # Action-conditioned historical mean, fitted on training terminal rows.
    historical_means = (
        train_terminal.groupby("fourth_down_action")["reward"].mean()
    )

    records = []

    for _, row in test_terminal.iterrows():
        action = row["fourth_down_action"]

        state = {
            feature: row[feature]
            for feature in STATE_FEATURES
        }

        prediction, neighbor_count, nearest_distance, mean_distance = (
            weighted_expected_reward(
                sampler,
                state,
                action,
            )
        )

        records.append(
            {
                "game_id": row["game_id"],
                "fourth_down_action": action,
                "actual_reward": float(row["reward"]),
                "knn_expected_reward": prediction,
                "historical_mean_reward": float(
                    historical_means[action]
                ),
                "neighbor_count": neighbor_count,
                "nearest_neighbor_distance": nearest_distance,
                "weighted_mean_neighbor_distance": mean_distance,
            }
        )

    predictions = pd.DataFrame(records)

    if predictions.empty:
        raise RuntimeError("No held-out terminal observations to evaluate.")

    predictions["knn_absolute_error"] = (
        predictions["knn_expected_reward"]
        - predictions["actual_reward"]
    ).abs()

    predictions["baseline_absolute_error"] = (
        predictions["historical_mean_reward"]
        - predictions["actual_reward"]
    ).abs()

    # Overall comparison.
    overall_rows = []

    for model_name, prediction_column in [
        ("knn_expected_reward", "knn_expected_reward"),
        ("historical_action_mean", "historical_mean_reward"),
    ]:
        metrics = regression_metrics(
            predictions["actual_reward"],
            predictions[prediction_column],
        )
        metrics["model"] = model_name
        overall_rows.append(metrics)

    overall = pd.DataFrame(overall_rows)

    # Per-action comparison.
    action_rows = []

    for action in ACTIONS:
        subset = predictions.loc[
            predictions["fourth_down_action"] == action
        ]

        if subset.empty:
            continue

        for model_name, prediction_column in [
            ("knn_expected_reward", "knn_expected_reward"),
            ("historical_action_mean", "historical_mean_reward"),
        ]:
            metrics = regression_metrics(
                subset["actual_reward"],
                subset[prediction_column],
            )
            metrics["action"] = action
            metrics["model"] = model_name
            action_rows.append(metrics)

    by_action = pd.DataFrame(action_rows)

    # Neighbor support by action.
    support = (
        predictions.groupby("fourth_down_action")
        .agg(
            n=("actual_reward", "size"),
            neighbor_count_mean=("neighbor_count", "mean"),
            neighbor_count_min=("neighbor_count", "min"),
            nearest_distance_mean=("nearest_neighbor_distance", "mean"),
            nearest_distance_median=("nearest_neighbor_distance", "median"),
            nearest_distance_p90=(
                "nearest_neighbor_distance",
                lambda x: x.quantile(0.90),
            ),
            weighted_neighbor_distance_mean=(
                "weighted_mean_neighbor_distance",
                "mean",
            ),
        )
        .reset_index()
    )

    # Percentage improvement in MAE over the historical-mean baseline.
    improvement_rows = []

    for action in ["overall"] + list(ACTIONS):
        subset = (
            predictions
            if action == "overall"
            else predictions.loc[
                predictions["fourth_down_action"] == action
            ]
        )

        if subset.empty:
            continue

        knn_mae = mean_absolute_error(
            subset["actual_reward"],
            subset["knn_expected_reward"],
        )
        baseline_mae = mean_absolute_error(
            subset["actual_reward"],
            subset["historical_mean_reward"],
        )

        improvement_rows.append(
            {
                "action": action,
                "n": len(subset),
                "knn_mae": knn_mae,
                "baseline_mae": baseline_mae,
                "mae_improvement_pct": (
                    100.0 * (baseline_mae - knn_mae) / baseline_mae
                    if baseline_mae > 0
                    else np.nan
                ),
            }
        )

    improvements = pd.DataFrame(improvement_rows)

    bootstrap_result = cluster_bootstrap_mae_improvement(
        predictions,
        n_bootstrap=5000,
        random_state=SEED,
    )

    bootstrap_df = pd.DataFrame([bootstrap_result])

    bootstrap_df.to_csv(
        f"{OUTPUT_DIR}/terminal_reward_bootstrap_seed_{SEED}.csv",
        index=False,
    )

    # Save results.
    predictions.to_csv(
        f"{OUTPUT_DIR}/terminal_reward_predictions_seed_{SEED}.csv",
        index=False,
    )
    overall.to_csv(
        f"{OUTPUT_DIR}/terminal_reward_metrics_seed_{SEED}.csv",
        index=False,
    )
    by_action.to_csv(
        f"{OUTPUT_DIR}/terminal_reward_metrics_by_action_seed_{SEED}.csv",
        index=False,
    )
    support.to_csv(
        f"{OUTPUT_DIR}/terminal_reward_neighbor_support_seed_{SEED}.csv",
        index=False,
    )
    improvements.to_csv(
        f"{OUTPUT_DIR}/terminal_reward_improvements_seed_{SEED}.csv",
        index=False,
    )

    print("\nOVERALL HELD-OUT TERMINAL REWARD PERFORMANCE")
    print("=" * 60)
    print(overall.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\nMAE IMPROVEMENT OVER ACTION-CONDITIONED HISTORICAL MEAN")
    print("=" * 60)
    print(
        improvements.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print("\nPER-ACTION METRICS")
    print("=" * 60)
    print(
        by_action.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print("\nGAME-CLUSTER BOOTSTRAP")
    print("=" * 60)
    print(
        f"Games: {bootstrap_result['n_games']}"
    )
    print(
        f"Terminal observations: {bootstrap_result['n_observations']}"
    )
    print(
        f"Bootstrap replicates: {bootstrap_result['n_bootstrap']:,}"
    )
    print(
        f"Observed MAE improvement: "
        f"{bootstrap_result['observed_mae_improvement']:.4f}"
    )
    print(
        f"Observed percentage improvement: "
        f"{bootstrap_result['observed_improvement_pct']:.2f}%"
    )
    print(
        f"95% cluster-bootstrap CI: "
        f"[{bootstrap_result['ci_lower']:.4f}, "
        f"{bootstrap_result['ci_upper']:.4f}]"
    )
    print(
        f"Bootstrap proportion with positive improvement: "
        f"{bootstrap_result['bootstrap_probability_positive']:.4f}"
    )

    print("\nNEIGHBOR SUPPORT")
    print("=" * 60)
    print(
        support.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print("\nSaved terminal reward validation outputs to:")
    print(f"  {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()