
import numpy as np
import pandas as pd

from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.models.transition_kernel import (
    ACTIONS,
    STATE_FEATURES,
    FourthDownTransitionModel,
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


def main():
    df = load_data()
    train, test = make_game_split(df)

    train_terminal = train.loc[train["terminal"]].copy()
    test_terminal = test.loc[test["terminal"]].copy()

    print("FITTING TRANSITION MODEL")
    print("=" * 65)

    model = FourthDownTransitionModel(k=30)
    model.fit(train)

    baseline_means = (
        train_terminal
        .groupby("fourth_down_action")["reward"]
        .mean()
    )

    predictions = []

    for _, example in test_terminal.iterrows():
        state = example[STATE_FEATURES].to_dict()
        action = example["fourth_down_action"]

        sampler = model.reward_sampler

        scaled_state = sampler.scaler.transform(
            pd.DataFrame([state], columns=STATE_FEATURES)
        )

        distances, indices = sampler.models[action].kneighbors(
            scaled_state
        )

        neighbors = sampler.candidates[action].iloc[indices[0]]
        distances = distances[0]

        weights = get_weights(distances)

        predicted_reward = np.average(
            neighbors["reward"].to_numpy(),
            weights=weights,
        )

        predictions.append({
            "action": action,
            "actual_reward": example["reward"],
            "predicted_reward": predicted_reward,
            "baseline_reward": baseline_means.loc[action],
            "nearest_distance": distances[0],
        })

    results = pd.DataFrame(predictions)

    print("\nEVALUATION SUPPORT")
    print("=" * 65)
    print("Held-out terminal observations:", len(results))

    for action in ACTIONS:
        count = (results["action"] == action).sum()
        train_count = (
            train_terminal["fourth_down_action"] == action
        ).sum()

        print(
            f"{action:12s} test={count:4d} "
            f"training_support={train_count:4d}"
        )

    print("\nOVERALL REWARD ERRORS")
    print("=" * 65)

    actual = results["actual_reward"]
    predicted = results["predicted_reward"]
    baseline = results["baseline_reward"]

    print(
        "Sampler MAE:",
        round(mean_absolute_error(actual, predicted), 4),
    )
    print(
        "Baseline MAE:",
        round(mean_absolute_error(actual, baseline), 4),
    )
    print(
        "Sampler RMSE:",
        round(np.sqrt(mean_squared_error(actual, predicted)), 4),
    )
    print(
        "Baseline RMSE:",
        round(np.sqrt(mean_squared_error(actual, baseline)), 4),
    )

    print("\nPER-ACTION REWARD ERRORS")
    print("=" * 65)

    for action in ACTIONS:
        subset = results[results["action"] == action]

        if subset.empty:
            print(f"\n{action.upper()}: no held-out terminal observations")
            continue

        actual = subset["actual_reward"]
        predicted = subset["predicted_reward"]
        baseline = subset["baseline_reward"]

        print(f"\n{action.upper()} (n={len(subset)})")
        print(
            "Sampler MAE:",
            round(mean_absolute_error(actual, predicted), 4),
        )
        print(
            "Baseline MAE:",
            round(mean_absolute_error(actual, baseline), 4),
        )
        print(
            "Sampler RMSE:",
            round(np.sqrt(mean_squared_error(actual, predicted)), 4),
        )
        print(
            "Baseline RMSE:",
            round(np.sqrt(mean_squared_error(actual, baseline)), 4),
        )
        print(
            "Median nearest-neighbor distance:",
            round(subset["nearest_distance"].median(), 4),
        )

    print("\nTERMINAL REWARD EVALUATION COMPLETE")


if __name__ == "__main__":
    main()
