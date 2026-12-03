
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.metrics import (
    brier_score_loss,
    log_loss,
    roc_auc_score,
)

from src.models.transition_kernel import (
    ACTIONS,
    TerminalOutcomeModel,
    STATE_FEATURES,
    load_data,
    make_game_split,
)


OUTPUT_DIR = Path("results/transition_validation")
SEED = 42

CALIBRATION_BINS = [
    0.0,
    0.01,
    0.025,
    0.05,
    0.10,
    0.20,
    0.40,
    0.60,
    0.80,
    1.0,
]


def calculate_metrics(df, group_name, group_value):
    """Calculate binary classification and probability metrics."""
    y_true = df["actual_terminal"].astype(int)
    y_prob = df["predicted_terminal_probability"].astype(float)

    if len(df) == 0:
        return None

    auc = (
        roc_auc_score(y_true, y_prob)
        if y_true.nunique() == 2
        else np.nan
    )

    return {
        "group": group_name,
        "value": group_value,
        "n": len(df),
        "terminal_count": int(y_true.sum()),
        "terminal_rate": float(y_true.mean()),
        "mean_predicted_probability": float(y_prob.mean()),
        "roc_auc": float(auc) if not np.isnan(auc) else np.nan,
        "brier_score": float(
            brier_score_loss(y_true, y_prob)
        ),
        "log_loss": float(
            log_loss(y_true, y_prob, labels=[0, 1])
        ),
        "mean_probability_error": float(
            y_prob.mean() - y_true.mean()
        ),
    }


def calibration_table(df, bins):
    """Compare predicted probability with observed terminal frequency."""
    result = df.copy()

    result["probability_bin"] = pd.cut(
        result["predicted_terminal_probability"],
        bins=bins,
        include_lowest=True,
        right=True,
    )

    table = (
        result.groupby(
            "probability_bin",
            observed=False,
        )
        .agg(
            n=("actual_terminal", "size"),
            mean_predicted_probability=(
                "predicted_terminal_probability",
                "mean",
            ),
            observed_terminal_rate=(
                "actual_terminal",
                "mean",
            ),
            terminal_count=("actual_terminal", "sum"),
        )
        .reset_index()
    )

    return table


def main():
    print("Loading transition data...")
    df = load_data()

    train, test = make_game_split(
        df,
        random_state=SEED,
    )

    print("\nDATA SPLIT")
    print("=" * 60)
    print("Training decisions:", len(train))
    print("Test decisions:", len(test))
    print("Training games:", train["game_id"].nunique())
    print("Test games:", test["game_id"].nunique())

    print("\nTERMINAL LABEL DISTRIBUTION")
    print("=" * 60)

    for name, subset in [
        ("Training", train),
        ("Test", test),
    ]:
        print(f"\n{name}:")
        print(
            subset["terminal"]
            .value_counts()
            .sort_index()
            .rename(index={
                False: "Nonterminal",
                True: "Terminal",
            })
            .to_string()
        )

        print(
            "Terminal rate:",
            f"{subset['terminal'].mean():.4f}",
        )

    # ---------------------------------------------------------
    # Fit terminal model using training games only.
    # Its internal calibration split is also grouped by game.
    # ---------------------------------------------------------
    print("\nFITTING TERMINAL OUTCOME MODEL")
    print("=" * 60)

    model = TerminalOutcomeModel(
        calibration_fraction=0.20,
        random_state=SEED,
    )

    model.fit(train)

    print("Classifier fit games:", model.fit_games)
    print("Calibration games:", model.calibration_games)

    # ---------------------------------------------------------
    # Predict probabilities for held-out decisions.
    # ---------------------------------------------------------
    print("\nPREDICTING HELD-OUT TERMINAL PROBABILITIES")
    print("=" * 60)

    predictions = []

    for _, observation in test.iterrows():
        state = observation[STATE_FEATURES].to_dict()
        action = observation["fourth_down_action"]

        is_home_team = int(
            observation["posteam"] == observation["home_team"]
        )

        probability = model.predict_probability(
            state=state,
            action=action,
            is_home_team=is_home_team,
        )

        predictions.append({
            "game_id": observation["game_id"],
            "play_id": observation["play_id"],
            "action": action,
            "qtr": int(observation["qtr"]),
            "game_seconds_remaining": float(
                observation["game_seconds_remaining"]
            ),
            "yardline_100": float(
                observation["yardline_100"]
            ),
            "ydstogo": float(observation["ydstogo"]),
            "score_diff_team": float(
                observation["score_diff_team"]
            ),
            "is_home_team": is_home_team,
            "actual_terminal": int(observation["terminal"]),
            "predicted_terminal_probability": probability,
        })

    predictions = pd.DataFrame(predictions)

    # ---------------------------------------------------------
    # Overall metrics.
    # ---------------------------------------------------------
    overall = calculate_metrics(
        predictions,
        "overall",
        "all",
    )

    print("\nOVERALL HELD-OUT PERFORMANCE")
    print("=" * 60)

    print(
        pd.DataFrame([overall]).to_string(
            index=False,
            float_format="%.4f",
        )
    )

    # ---------------------------------------------------------
    # Metrics by action and quarter.
    # ---------------------------------------------------------
    metric_rows = [overall]

    print("\nPERFORMANCE BY ACTION")
    print("=" * 60)

    for action in ACTIONS:
        subset = predictions.loc[
            predictions["action"] == action
        ]

        metrics = calculate_metrics(
            subset,
            "action",
            action,
        )

        metric_rows.append(metrics)

        print(f"\n{action.upper()} (n={len(subset)})")
        print(
            pd.DataFrame([metrics]).to_string(
                index=False,
                float_format="%.4f",
            )
        )

    print("\nPERFORMANCE BY QUARTER")
    print("=" * 60)

    for quarter in sorted(predictions["qtr"].unique()):
        subset = predictions.loc[
            predictions["qtr"] == quarter
        ]

        metrics = calculate_metrics(
            subset,
            "quarter",
            int(quarter),
        )

        metric_rows.append(metrics)

        print(f"\nQUARTER {quarter} (n={len(subset)})")
        print(
            pd.DataFrame([metrics]).to_string(
                index=False,
                float_format="%.4f",
            )
        )

    # ---------------------------------------------------------
    # Calibration.
    # ---------------------------------------------------------
    print("\nPROBABILITY CALIBRATION")
    print("=" * 60)

    calibration = calibration_table(
        predictions,
        CALIBRATION_BINS,
    )

    print(
        calibration.to_string(
            index=False,
            float_format="%.4f",
        )
    )

    # ---------------------------------------------------------
    # Calibration by action.
    # ---------------------------------------------------------
    action_calibrations = []

    print("\nCALIBRATION BY ACTION")
    print("=" * 60)

    for action in ACTIONS:
        subset = predictions.loc[
            predictions["action"] == action
        ].copy()

        table = calibration_table(
            subset,
            CALIBRATION_BINS,
        )

        table.insert(0, "action", action)
        action_calibrations.append(table)

        print(f"\n{action.upper()}")
        print(
            table.to_string(
                index=False,
                float_format="%.4f",
            )
        )

    # ---------------------------------------------------------
    # Probability distribution.
    # ---------------------------------------------------------
    print("\nPREDICTED PROBABILITY DISTRIBUTION")
    print("=" * 60)

    probability_summary = (
        predictions.groupby("action")[
            "predicted_terminal_probability"
        ]
        .describe(
            percentiles=[
                0.10,
                0.25,
                0.50,
                0.75,
                0.90,
            ]
        )
    )

    print(probability_summary.round(4))

    # ---------------------------------------------------------
    # Save outputs.
    # ---------------------------------------------------------
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    predictions.to_csv(
        OUTPUT_DIR / "terminal_predictions_seed_42.csv",
        index=False,
    )

    pd.DataFrame(metric_rows).to_csv(
        OUTPUT_DIR / "terminal_metrics_seed_42.csv",
        index=False,
    )

    calibration.to_csv(
        OUTPUT_DIR / "terminal_calibration_seed_42.csv",
        index=False,
    )

    pd.concat(
        action_calibrations,
        ignore_index=True,
    ).to_csv(
        OUTPUT_DIR / "terminal_calibration_by_action_seed_42.csv",
        index=False,
    )

    probability_summary.to_csv(
        OUTPUT_DIR / "terminal_probability_summary_seed_42.csv",
    )

    print("\nSaved terminal validation outputs to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
