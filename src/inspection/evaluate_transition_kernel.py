
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)

from src.models.transition_kernel import (
    ACTIONS,
    STATE_FEATURES,
    FourthDownTransitionModel,
    load_data,
    make_game_split,
)


def main():
    df = load_data()
    train, test = make_game_split(df)

    print("FITTING MODEL")
    print("=" * 65)

    model = FourthDownTransitionModel(k=30)
    model.fit(train)

    y_true = test["terminal"].astype(int).to_numpy()

    probabilities = []

    for _, example in test.iterrows():
        state = example[STATE_FEATURES].to_dict()
        action = example["fourth_down_action"]
        is_home_team = int(
            example["posteam"] == example["home_team"]
        )

        probability = model.predict_terminal_probability(
            state,
            action,
            is_home_team,
        )

        probabilities.append(probability)

    y_prob = np.asarray(probabilities)
    y_pred = (y_prob >= 0.5).astype(int)

    print("\nOVERALL TERMINAL MODEL PERFORMANCE")
    print("=" * 65)
    print("Test observations:", len(test))
    print("Actual terminal rate:", round(y_true.mean(), 4))
    print("Mean predicted probability:", round(y_prob.mean(), 4))
    print("Accuracy:", round(accuracy_score(y_true, y_pred), 4))
    print(
        "Balanced accuracy:",
        round(balanced_accuracy_score(y_true, y_pred), 4),
    )
    print("ROC AUC:", round(roc_auc_score(y_true, y_prob), 4))
    print("Brier score:", round(brier_score_loss(y_true, y_prob), 4))
    print("Log loss:", round(log_loss(y_true, y_prob), 4))

    print("\nPER-ACTION CALIBRATION")
    print("=" * 65)

    results = test[["fourth_down_action"]].copy()
    results["actual"] = y_true
    results["predicted"] = y_prob

    for action in ACTIONS:
        subset = results[
            results["fourth_down_action"] == action
        ]

        actual = subset["actual"].to_numpy()
        predicted = subset["predicted"].to_numpy()

        print(f"\n{action.upper()}")
        print("Observations:", len(subset))
        print("Actual terminal rate:", round(actual.mean(), 4))
        print("Mean predicted probability:", round(predicted.mean(), 4))
        print("Brier score:", round(
            brier_score_loss(actual, predicted), 4
        ))
        print("Log loss:", round(
            log_loss(actual, predicted, labels=[0, 1]), 4
        ))

        if len(np.unique(actual)) == 2:
            print("ROC AUC:", round(
                roc_auc_score(actual, predicted), 4
            ))
        else:
            print("ROC AUC: unavailable (only one outcome class)")

    print("\nTERMINAL PROBABILITY EVALUATION COMPLETE")


if __name__ == "__main__":
    main()
