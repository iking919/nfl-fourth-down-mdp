import numpy as np
import pandas as pd

from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.models.transition_kernel import (
    ACTIONS,
    NEXT_STATE_FEATURES,
    STATE_FEATURES,
    EmpiricalTransitionKernel,
    TerminalRewardSampler,
    load_data,
    make_game_split,
)


K_VALUES = [10, 30, 50]


def get_weights(distances):
    exact = np.isclose(distances, 0.0, atol=1e-10)

    if exact.any():
        weights = exact.astype(float)
    else:
        weights = 1.0 / distances

    return weights / weights.sum()


def weighted_quarter(neighbors, weights):
    totals = {}

    for quarter, weight in zip(neighbors["next_qtr"], weights):
        totals[quarter] = totals.get(quarter, 0.0) + weight

    return max(totals, key=totals.get)


def rmse(actual, predicted):
    return np.sqrt(mean_squared_error(actual, predicted))


def main():
    df = load_data()
    train, test = make_game_split(df)

    train_nonterminal = train.loc[~train["terminal"]].copy()
    test_nonterminal = test.loc[~test["terminal"]].copy()

    train_terminal = train.loc[train["terminal"]].copy()
    test_terminal = test.loc[test["terminal"]].copy()

    print("NEIGHBOR-COUNT SENSITIVITY")
    print("=" * 75)
    print("Training games:", train["game_id"].nunique())
    print("Testing games:", test["game_id"].nunique())
    print("Held-out nonterminal observations:", len(test_nonterminal))
    print("Held-out terminal observations:", len(test_terminal))

    # Baselines remain identical for every k.
    next_state_baselines = (
        train_nonterminal
        .groupby("fourth_down_action")[NEXT_STATE_FEATURES]
        .mean()
    )

    quarter_baselines = (
        train_nonterminal
        .groupby("fourth_down_action")["next_qtr"]
        .agg(lambda values: values.value_counts().idxmax())
    )

    reward_baselines = (
        train_terminal
        .groupby("fourth_down_action")["reward"]
        .mean()
    )

    summary = []

    for k in K_VALUES:
        print(f"\n{'=' * 75}")
        print(f"EVALUATING k={k}")
        print("=" * 75)

        # Nonterminal transition predictions.
        kernel = EmpiricalTransitionKernel(k=k)
        kernel.fit(train)

        transition_predictions = []

        for _, example in test_nonterminal.iterrows():
            state = example[STATE_FEATURES].to_dict()
            action = example["fourth_down_action"]

            neighbors = kernel.get_neighbors(state, action)
            weights = get_weights(neighbors["distance"].to_numpy())

            prediction = {
                "action": action,
                "actual_next_qtr": example["next_qtr"],
                "predicted_next_qtr": weighted_quarter(
                    neighbors, weights
                ),
            }

            for feature in NEXT_STATE_FEATURES[1:]:
                prediction[f"actual_{feature}"] = example[feature]
                prediction[f"predicted_{feature}"] = np.average(
                    neighbors[feature].to_numpy(),
                    weights=weights,
                )

            transition_predictions.append(prediction)

        transitions = pd.DataFrame(transition_predictions)

        quarter_accuracy = (
            transitions["actual_next_qtr"]
            == transitions["predicted_next_qtr"]
        ).mean()

        quarter_baseline_accuracy = (
            transitions["actual_next_qtr"]
            == transitions["action"].map(quarter_baselines)
        ).mean()

        print("\nNONTERMINAL TRANSITIONS")
        print(
            f"Next-quarter accuracy: {quarter_accuracy:.4f} "
            f"(baseline {quarter_baseline_accuracy:.4f})"
        )

        row = {
            "k": k,
            "quarter_accuracy": quarter_accuracy,
        }

        for feature in NEXT_STATE_FEATURES[1:]:
            actual = transitions[f"actual_{feature}"]
            predicted = transitions[f"predicted_{feature}"]
            baseline = transitions["action"].map(
                next_state_baselines[feature]
            )

            model_mae = mean_absolute_error(actual, predicted)
            model_rmse = rmse(actual, predicted)
            baseline_mae = mean_absolute_error(actual, baseline)
            baseline_rmse = rmse(actual, baseline)

            row[f"{feature}_mae"] = model_mae
            row[f"{feature}_rmse"] = model_rmse

            print(
                f"{feature:25s} "
                f"MAE={model_mae:8.3f} "
                f"RMSE={model_rmse:8.3f} "
                f"| baseline MAE={baseline_mae:8.3f} "
                f"RMSE={baseline_rmse:8.3f}"
            )

        # Terminal reward predictions.
        sampler = TerminalRewardSampler(k=k)
        sampler.fit(train)

        reward_actual = []
        reward_predicted = []
        reward_baseline = []

        for _, example in test_terminal.iterrows():
            state = example[STATE_FEATURES].to_dict()
            action = example["fourth_down_action"]

            scaled_state = sampler.scaler.transform(
                pd.DataFrame([state], columns=STATE_FEATURES)
            )

            distances, indices = sampler.models[action].kneighbors(
                scaled_state
            )

            neighbors = sampler.candidates[action].iloc[indices[0]]
            weights = get_weights(distances[0])

            reward_actual.append(example["reward"])
            reward_predicted.append(
                np.average(neighbors["reward"].to_numpy(), weights=weights)
            )
            reward_baseline.append(reward_baselines.loc[action])

        reward_mae = mean_absolute_error(
            reward_actual, reward_predicted
        )
        reward_rmse = rmse(reward_actual, reward_predicted)
        baseline_mae = mean_absolute_error(
            reward_actual, reward_baseline
        )
        baseline_rmse = rmse(reward_actual, reward_baseline)

        row["reward_mae"] = reward_mae
        row["reward_rmse"] = reward_rmse
        summary.append(row)

        print("\nTERMINAL REWARDS")
        print(
            f"Reward MAE={reward_mae:.4f} "
            f"RMSE={reward_rmse:.4f} "
            f"| baseline MAE={baseline_mae:.4f} "
            f"RMSE={baseline_rmse:.4f}"
        )

    results = pd.DataFrame(summary).set_index("k")

    print("\n\nSENSITIVITY SUMMARY")
    print("=" * 75)
    print(results.round(4).to_string())

    print("\nNEIGHBOR-COUNT SENSITIVITY COMPLETE")


if __name__ == "__main__":
    main()
