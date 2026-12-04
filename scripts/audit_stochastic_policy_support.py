
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from src.models.transition_kernel import (
    ACTIONS,
    load_data,
    make_game_split,
)
from src.models.bellman_solver import is_action_feasible


SEED = 42

EPSILONS = [
    0.0, 0.1, 0.2, 0.3, 0.4,
    0.5, 0.6, 0.7, 0.8, 0.9,
    0.95, 1.0,
]

BELLman_RESULTS = (
    "results/split_robustness/seed_42_bellman_test_values.csv"
)

OUTPUT_DIR = "results/ope_stochasticity"

KEYS = ["game_id", "posteam", "play_id"]

NUMERIC_FEATURES = [
    "game_seconds_remaining",
    "ydstogo",
    "yardline_100",
    "score_diff_team",
]

CATEGORICAL_FEATURES = ["qtr"]


def effective_sample_size(log_weights):
    """Calculate ESS stably from log importance weights."""
    log_weights = np.asarray(log_weights, dtype=float)
    finite = np.isfinite(log_weights)

    if not finite.any():
        return 0.0, 0.0

    values = log_weights[finite]
    shifted = values - values.max()

    weights = np.exp(shifted)
    normalized = weights / weights.sum()

    ess = 1.0 / np.square(normalized).sum()
    max_share = normalized.max()

    return float(ess), float(max_share)


def fit_behavior_model(training_data):
    """Fit the historical action-selection model on training games only."""
    X = training_data[
        NUMERIC_FEATURES + CATEGORICAL_FEATURES
    ]
    y = training_data["fourth_down_action"]

    preprocessing = ColumnTransformer(
        transformers=[
            (
                "numeric",
                StandardScaler(),
                NUMERIC_FEATURES,
            ),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessing", preprocessing),
            (
                "classifier",
                LogisticRegression(max_iter=2000),
            ),
        ]
    )

    model.fit(X, y)

    return model


def main():
    import os

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Loading decision data...")
    data = load_data()

    train, test = make_game_split(
        data,
        random_state=SEED,
    )

    print("\nGAME SPLIT")
    print("=" * 60)
    print("Training decisions:", len(train))
    print("Test decisions:", len(test))
    print("Training games:", train["game_id"].nunique())
    print("Test games:", test["game_id"].nunique())

    print("\nFitting behavior policy on training games only...")
    behavior_model = fit_behavior_model(train)

    probabilities = behavior_model.predict_proba(
        test[
            NUMERIC_FEATURES + CATEGORICAL_FEATURES
        ]
    )

    classes = behavior_model.named_steps[
        "classifier"
    ].classes_

    probability_lookup = {
        action: probabilities[:, index]
        for index, action in enumerate(classes)
    }

    for action in ACTIONS:
        if action not in probability_lookup:
            raise RuntimeError(
                f"Behavior model did not learn action: {action}"
            )

    propensity_data = test[KEYS].copy()

    for action in ACTIONS:
        propensity_data[f"behavior_{action}"] = (
            probability_lookup[action]
        )

    # Load the already-generated Bellman recommendations.
    bellman = pd.read_csv(BELLman_RESULTS)

    if bellman.duplicated(KEYS).any():
        raise ValueError(
            "Duplicate decision identifiers in Bellman results."
        )

    if propensity_data.duplicated(KEYS).any():
        raise ValueError(
            "Duplicate decision identifiers in propensity predictions."
        )

    evaluation = bellman.merge(
        propensity_data,
        on=KEYS,
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    if not (evaluation["_merge"] == "both").all():
        raise ValueError(
            "Bellman results and held-out propensity predictions "
            "do not match."
        )

    evaluation = evaluation.drop(columns="_merge")

    if len(evaluation) != len(test):
        raise ValueError(
            "Held-out evaluation row count does not match the split."
        )

    if evaluation[
        [f"behavior_{a}" for a in ACTIONS]
    ].isna().any().any():
        raise ValueError("Missing behavior probabilities.")

    # Reconstruct the exact Bellman feasibility rule.
    feasible_by_row = []

    for row in evaluation.itertuples(index=False):
        state = {
            "yardline_100": row.yardline_100,
        }

        feasible = [
            action
            for action in ACTIONS
            if is_action_feasible(state, action)
        ]

        feasible_by_row.append(feasible)

    evaluation["feasible_actions"] = feasible_by_row

    # Calculate the behavior distribution conditional on the
    # actions permitted by the Bellman model.
    for action in ACTIONS:
        conditional_probabilities = []

        for index, row in evaluation.iterrows():
            feasible = row["feasible_actions"]

            denominator = sum(
                row[f"behavior_{candidate}"]
                for candidate in feasible
            )

            if denominator <= 0:
                raise ValueError(
                    "Zero behavior probability over feasible actions."
                )

            if action in feasible:
                value = (
                    row[f"behavior_{action}"] / denominator
                )
            else:
                value = 0.0

            conditional_probabilities.append(value)

        evaluation[f"feasible_behavior_{action}"] = (
            conditional_probabilities
        )

    # Confirm every Bellman recommendation is feasible.
    for row in evaluation.itertuples(index=False):
        if row.optimal_action not in row.feasible_actions:
            raise ValueError(
                "Bellman recommendation is not feasible."
            )

    # Summarize the effect of conditioning behavior probabilities.
    evaluation["observed_action_feasible"] = [
        action in feasible
        for action, feasible in zip(
            evaluation["fourth_down_action"],
            evaluation["feasible_actions"],
        )
    ]

    print("\nFEASIBILITY CHECK")
    print("=" * 60)
    print(
        "Observed actions excluded by Bellman feasibility:",
        int((~evaluation["observed_action_feasible"]).sum()),
    )
    print(
        "Observed action feasibility rate:",
        round(evaluation["observed_action_feasible"].mean(), 4),
    )

    # Construct each target policy and its observed-action ratios.
    summary_rows = []
    step_rows = []

    evaluation = evaluation.sort_values(
        ["game_id", "posteam", "play_id"]
    ).copy()

    for epsilon in EPSILONS:
        print(f"\nEvaluating epsilon = {epsilon:.2f}")

        observed_target_probabilities = []
        observed_behavior_probabilities = []
        log_ratios = []

        for row in evaluation.itertuples(index=False):
            observed_action = row.fourth_down_action
            feasible = row.feasible_actions
            recommended = row.optimal_action

            feasible_behavior_probability = getattr(
                row,
                f"feasible_behavior_{observed_action}",
            )

            if observed_action not in feasible:
                target_probability = 0.0
            else:
                target_probability = (
                    (1.0 - epsilon)
                    * float(observed_action == recommended)
                    + epsilon
                    * feasible_behavior_probability
                )

            observed_target_probabilities.append(target_probability)
            observed_behavior_probabilities.append(
                feasible_behavior_probability
            )

            if target_probability <= 0:
                log_ratio = -np.inf
            else:
                log_ratio = (
                    np.log(target_probability)
                    - np.log(feasible_behavior_probability)
                )

            log_ratios.append(log_ratio)

        evaluation[f"target_probability_eps_{epsilon}"] = (
            observed_target_probabilities
        )

        evaluation[f"importance_ratio_eps_{epsilon}"] = [
            np.exp(value)
            if np.isfinite(value) and value < 700
            else (
                np.inf
                if np.isfinite(value)
                else 0.0
            )
            for value in log_ratios
        ]

        evaluation[f"log_ratio_eps_{epsilon}"] = log_ratios

        # Calculate the target policy's probability of selecting
        # each action at every held-out state.
        for action in ACTIONS:
            evaluation[f"target_{action}_eps_{epsilon}"] = (
                (1.0 - epsilon)
                * (
                    evaluation["optimal_action"] == action
                ).astype(float)
                + epsilon
                * evaluation[f"feasible_behavior_{action}"]
            )

        # Average probability of selecting the Bellman-recommended
        # action under this stochastic policy.
        recommended_behavior_probabilities = np.array([
            getattr(
                row,
                f"feasible_behavior_{row.optimal_action}",
            )
            for row in evaluation.itertuples(index=False)
        ])

        mean_bellman_recommendation_probability = (
            (1.0 - epsilon)
            + epsilon
            * recommended_behavior_probabilities.mean()
        )

        # Build cumulative importance weights independently
        # for every held-out team-game episode.
        episode_records = []

        for (game_id, posteam), episode in evaluation.groupby(
            ["game_id", "posteam"],
            sort=False,
        ):
            episode = episode.sort_values(
                "play_id"
            ).copy()

            cumulative_log_weight = 0.0

            for step, (_, row) in enumerate(
                episode.iterrows(),
                start=1,
            ):
                log_ratio = row[f"log_ratio_eps_{epsilon}"]

                if not np.isfinite(log_ratio):
                    cumulative_log_weight = -np.inf
                elif np.isfinite(cumulative_log_weight):
                    cumulative_log_weight += log_ratio

                episode_records.append(
                    {
                        "game_id": game_id,
                        "posteam": posteam,
                        "step": step,
                        "log_cumulative_weight": (
                            cumulative_log_weight
                        ),
                    }
                )

        weights = pd.DataFrame(episode_records)

        # ESS and coverage at each decision depth.
        for step, group in weights.groupby("step"):
            logs = group[
                "log_cumulative_weight"
            ].to_numpy()

            ess, max_share = effective_sample_size(logs)

            active = len(group)
            supported = int(np.isfinite(logs).sum())

            step_rows.append(
                {
                    "epsilon": epsilon,
                    "step": int(step),
                    "active_episodes": active,
                    "supported_prefixes": supported,
                    "prefix_support_rate": (
                        supported / active
                    ),
                    "ess": ess,
                    "ess_fraction": (
                        ess / active if active else 0.0
                    ),
                    "max_normalized_weight": max_share,
                }
            )

        # Full trajectory weights: one cumulative weight
        # per complete held-out episode.
        final_weights = (
            weights.sort_values("step")
            .groupby(
                ["game_id", "posteam"],
                as_index=False,
            )
            .tail(1)
        )

        final_logs = final_weights[
            "log_cumulative_weight"
        ].to_numpy()

        trajectory_ess, trajectory_max_share = (
            effective_sample_size(final_logs)
        )

        supported_episodes = int(
            np.isfinite(final_logs).sum()
        )

        summary_rows.append(
            {
                "epsilon": epsilon,
                "episodes": len(final_logs),
                "supported_full_episodes": supported_episodes,
                "full_episode_coverage": (
                    supported_episodes / len(final_logs)
                ),
                "trajectory_ess": trajectory_ess,
                "trajectory_ess_fraction": (
                    trajectory_ess / len(final_logs)
                ),
                "trajectory_max_weight_share": (
                    trajectory_max_share
                ),
                "decision_action_support_rate": (
                    np.mean(
                        np.array(observed_target_probabilities) > 0
                    )
                ),
                "mean_observed_target_probability": (
                    np.mean(observed_target_probabilities)
                ),
                                "mean_bellman_recommendation_probability": (
                    mean_bellman_recommendation_probability
                ),
                "policy_go_share": (
                    evaluation[f"target_go_eps_{epsilon}"].mean()
                ),
                "policy_field_goal_share": (
                    evaluation[
                        f"target_field_goal_eps_{epsilon}"
                    ].mean()
                ),
                "policy_punt_share": (
                    evaluation[f"target_punt_eps_{epsilon}"].mean()
                ),
            }
        )

    # Save row-level predictions and all summaries.
    evaluation.to_csv(
        f"{OUTPUT_DIR}/heldout_stochastic_policy_probabilities.csv",
        index=False,
    )

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(
        f"{OUTPUT_DIR}/trajectory_support_summary.csv",
        index=False,
    )

    step_summary = pd.DataFrame(step_rows)
    step_summary.to_csv(
        f"{OUTPUT_DIR}/sequential_ess_summary.csv",
        index=False,
    )

    print("\nFULL TRAJECTORY SUPPORT")
    print("=" * 90)
    print(
        summary.round(4).to_string(index=False)
    )

    print("\nSEQUENTIAL IMPORTANCE-WEIGHT SUPPORT")
    print("=" * 90)
    print(
        step_summary.round(4).to_string(index=False)
    )

    print("\nSAVED OUTPUTS")
    print("=" * 60)
    print(OUTPUT_DIR)
    print(" - heldout_stochastic_policy_probabilities.csv")
    print(" - trajectory_support_summary.csv")
    print(" - sequential_ess_summary.csv")


if __name__ == "__main__":
    main()
