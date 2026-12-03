
from pathlib import Path

from src.models.transition_kernel import (
    load_data,
    make_game_split,
    FourthDownTransitionModel,
)

from src.models.bellman_solver import BellmanSolver


def main():
    print("Loading transition data...")
    df = load_data()

    train, test = make_game_split(df)

    print("Training transition model...")
    transition_model = FourthDownTransitionModel(k=30)
    transition_model.fit(train)

    print("Running backward Bellman solver...")
    solver = BellmanSolver(
        transition_model,
        gamma=1.0,
    )

    results = solver.solve(train)

    output_path = Path(
        "results/bellman_training_values.csv"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    results.to_csv(
        output_path,
        index=False,
    )

    print("\nBELLMAN SOLVER RESULTS")
    print("=" * 60)

    print("Training states:", len(results))

    print(
        "Complete action support:",
        results["complete_action_support"].sum(),
    )

    print(
        "Incomplete action support:",
        (~results["complete_action_support"]).sum(),
    )

    print("\nOPTIMAL ACTION COUNTS")
    print(
        results["optimal_action"].value_counts()
    )

    print("\nACTION VALUE SUMMARY")
    print(
        results[
            ["q_go", "q_field_goal", "q_punt", "utility"]
        ].describe().round(3)
    )

    print("\nSaved:", output_path)


if __name__ == "__main__":
    main()
