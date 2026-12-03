
from pathlib import Path

import pandas as pd
import argparse

from src.models.transition_kernel import (
    load_data,
    make_game_split,
    FourthDownTransitionModel,
)

from src.models.bellman_solver import BellmanSolver


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for the game-level train/test split.",
    )
    args = parser.parse_args()

    print("Loading transition data...")
    df = load_data()

    train, test = make_game_split(
        df,
        random_state=args.seed,
    )

    print("Split seed:", args.seed)

    print("\nDATA SPLIT")
    print("=" * 60)
    print("Training decisions:", len(train))
    print("Test decisions:", len(test))
    print("Training games:", train["game_id"].nunique())
    print("Test games:", test["game_id"].nunique())

    assert set(train["game_id"]).isdisjoint(
        set(test["game_id"])
    )

    print("\nFitting transition model on training games...")
    transition_model = FourthDownTransitionModel(k=30)
    transition_model.fit(train)

    solver = BellmanSolver(
        transition_model,
        gamma=1.0,
    )

    print("\nSolving training states...")
    solver.solve_value_iteration(
        train,
        tolerance=1e-6,
        max_iterations=5000,
    )

    # Preserve the existing training utility estimates.
    training_values = solver.values_.copy()

    print("\nEvaluating held-out test states...")
    test_results = solver.evaluate_states(
        test,
        continuation_values=training_values,
    )

    output_path = (
        Path("results")
        / "split_robustness"
        / f"seed_{args.seed}_bellman_test_values.csv"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    test_results.to_csv(
        output_path,
        index=False,
    )

    print("\nHELD-OUT POLICY RESULTS")
    print("=" * 60)

    print("Test decisions:", len(test_results))
    print("Test games:", test_results["game_id"].nunique())

    print("\nRECOMMENDED ACTION COUNTS")
    print(
        test_results["optimal_action"].value_counts(
            dropna=False
        )
    )

    print("\nACTUAL ACTION COUNTS")
    print(
        test_results["fourth_down_action"].value_counts()
    )

    agreement = (
        test_results["optimal_action"]
        == test_results["fourth_down_action"]
    )

    print("\nPOLICY / ACTUAL ACTION AGREEMENT")
    print(f"{agreement.mean():.2%}")

    print("\nDECISION MARGIN")
    print(
        test_results["decision_margin"]
        .describe()
        .round(3)
    )

    print("\nESTIMATED Q GAP VS ACTUAL ACTION")
    print(
        test_results["estimated_q_gap_vs_actual"]
        .describe()
        .round(3)
    )

    print("\nSUPPORT DIAGNOSTICS")
    print(
        "Complete action support:",
        test_results["complete_action_support"].sum(),
    )

    print(
        "States with boundary fallback:",
        test_results["any_boundary_fallback"].sum(),
    )

    print(
        "States with unsupported successors:",
        (
            test_results[
                [
                    "unsupported_successors_go",
                    "unsupported_successors_field_goal",
                    "unsupported_successors_punt",
                ]
            ].sum(axis=1) > 0
        ).sum(),
    )

    print("\nACTUAL ACTION VS RECOMMENDATION")
    print(
        pd.crosstab(
            test_results["fourth_down_action"],
            test_results["optimal_action"],
            margins=True,
        )
    )

    print("\nSaved:", output_path)


if __name__ == "__main__":
    main()
