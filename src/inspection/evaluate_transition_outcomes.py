
import numpy as np
import pandas as pd

from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.models.transition_kernel import (
    ACTIONS,
    NEXT_STATE_FEATURES,
    STATE_FEATURES,
    EmpiricalTransitionKernel,
    load_data,
    make_game_split,
)


def get_weights(distances):
    exact = np.isclose(distances, 0.0, atol=1e-10)

    if exact.any():
        weights = exact.astype(float)
    else:
        weights = 1.0 / distances

    return weights / weights.sum()


def weighted_quarter(neighbors, weights):
    totals = {}

    for quarter, weight in zip(
        neighbors["next_qtr"], weights
    ):
        totals[quarter] = totals.get(quarter, 0.0) + weight

    return max(totals, key=totals.get)


def main():
    df = load_data()
    train, test = make_game_split(df)

    train_nonterminal = train.loc[
        ~train["terminal"]
    ].copy()

    test_nonterminal = test.loc[
        ~test["terminal"]
    ].copy()

    print("FITTING NONTERMINAL KERNEL")
    print("=" * 65)

    kernel = EmpiricalTransitionKernel(k=30)
    kernel.fit(train)

    baseline_means = (
        train_nonterminal
        .groupby("fourth_down_action")[NEXT_STATE_FEATURES]
        .mean()
    )

    predictions = []

    for _, example in test_nonterminal.iterrows():
        state = example[STATE_FEATURES].to_dict()
        action = example["fourth_down_action"]

        neighbors = kernel.get_neighbors(state, action)
        distances = neighbors["distance"].to_numpy()
        weights = get_weights(distances)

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

            prediction[f"baseline_{feature}"] = (
                baseline_means.loc[action, feature]
            )

        predictions.append(prediction)

    results = pd.DataFrame(predictions)

    print("\nEVALUATION SUPPORT")
    print("=" * 65)
    print("Held-out nonterminal observations:", len(results))

    for action in ACTIONS:
        count = (results["action"] == action).sum()
        print(f"{action:12s}: {count}")

    print("\nNEXT-QUARTER CLASSIFICATION")
    print("=" * 65)

    actual = results["actual_next_qtr"]
    predicted = results["predicted_next_qtr"]

    action_majorities = (
        train_nonterminal
        .groupby("fourth_down_action")["next_qtr"]
        .agg(lambda values: values.value_counts().idxmax())
    )

    majority_predictions = results["action"].map(
        action_majorities
    )

    print(
        "Kernel accuracy:",
        round((actual == predicted).mean(), 4),
    )
    print(
        "Action-majority baseline accuracy:",
        round((actual == majority_predictions).mean(), 4),
    )

    print("\nPER-ACTION QUARTER ACCURACY")

    for action in ACTIONS:
        subset = results[results["action"] == action]

        if subset.empty:
            continue

        print(
            f"{action:12s} "
            f"kernel={(subset['actual_next_qtr'] == subset['predicted_next_qtr']).mean():.4f} "
            f"baseline={(subset['actual_next_qtr'] == action_majorities[action]).mean():.4f}"
        )

    print("Kernel accuracy:", round((actual == predicted).mean(), 4))

    print("\nCONTINUOUS NEXT-STATE ERRORS")
    print("=" * 65)

    for feature in NEXT_STATE_FEATURES[1:]:
        actual = results[f"actual_{feature}"]
        predicted = results[f"predicted_{feature}"]
        baseline = results[f"baseline_{feature}"]

        kernel_mae = mean_absolute_error(actual, predicted)
        baseline_mae = mean_absolute_error(actual, baseline)

        kernel_rmse = np.sqrt(
            mean_squared_error(actual, predicted)
        )
        baseline_rmse = np.sqrt(
            mean_squared_error(actual, baseline)
        )

        print(f"\n{feature}")
        print("Kernel MAE:", round(kernel_mae, 4))
        print("Baseline MAE:", round(baseline_mae, 4))
        print("Kernel RMSE:", round(kernel_rmse, 4))
        print("Baseline RMSE:", round(baseline_rmse, 4))

    print("\nPER-ACTION MAE")
    print("=" * 65)

    for action in ACTIONS:
        subset = results[results["action"] == action]

        print(f"\n{action.upper()} (n={len(subset)})")

        for feature in NEXT_STATE_FEATURES[1:]:
            actual = subset[f"actual_{feature}"]
            predicted = subset[f"predicted_{feature}"]
            baseline = subset[f"baseline_{feature}"]

            print(
                f"{feature:25s} "
                f"kernel={mean_absolute_error(actual, predicted):8.3f} "
                f"baseline={mean_absolute_error(actual, baseline):8.3f}"
            )

    print("\nNONTERMINAL KERNEL EVALUATION COMPLETE")


if __name__ == "__main__":
    main()
