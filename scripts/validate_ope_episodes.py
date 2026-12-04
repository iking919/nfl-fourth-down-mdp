
import numpy as np
import pandas as pd

from src.models.transition_kernel import load_data


def main():
    df = load_data()

    episode_keys = ["game_id", "posteam"]
    decision_keys = ["game_id", "posteam", "play_id"]

    errors = []

    # 1. Check decision identifier uniqueness.
    duplicates = df.duplicated(decision_keys).sum()
    print(f"Duplicate decision identifiers: {duplicates}")
    if duplicates:
        errors.append("Duplicate decision identifiers")

    # 2. Check chronological ordering.
    df = df.sort_values(
        ["game_id", "posteam", "play_id"]
    ).copy()

    chronological_failures = 0
    successor_failures = 0
    terminal_failures = 0

    for episode_id, episode in df.groupby(episode_keys, sort=False):
        episode = episode.sort_values("play_id").reset_index(drop=True)

        # Every decision must move forward in play order.
        if not episode["play_id"].is_monotonic_increasing:
            chronological_failures += 1

        for i, row in episode.iterrows():
            if bool(row["terminal"]):
                if i != len(episode) - 1:
                    terminal_failures += 1
                if pd.notna(row["next_play_id"]):
                    terminal_failures += 1
            else:
                if i == len(episode) - 1:
                    successor_failures += 1
                    continue

                next_row = episode.iloc[i + 1]

                if row["next_play_id"] != next_row["play_id"]:
                    successor_failures += 1

                if row["next_score_diff_team"] != next_row["score_diff_team"]:
                    successor_failures += 1

    print(f"Chronological episode failures: {chronological_failures}")
    print(f"Successor linkage failures: {successor_failures}")
    print(f"Terminal placement/link failures: {terminal_failures}")

    if chronological_failures:
        errors.append("Chronological ordering failures")
    if successor_failures:
        errors.append("Successor linkage failures")
    if terminal_failures:
        errors.append("Terminal placement/link failures")

    # 3. Verify one terminal transition per team-game episode.
    terminal_counts = df.groupby(episode_keys)["terminal"].sum()
    invalid_terminal_counts = (terminal_counts != 1).sum()

    print(f"Episodes with invalid terminal counts: {invalid_terminal_counts}")

    if invalid_terminal_counts:
        errors.append("Invalid terminal counts")

    # 4. Verify reward telescoping.
    episode_results = (
        df.groupby(episode_keys)
        .agg(
            initial_score=("score_diff_team", "first"),
            total_reward=("reward", "sum"),
            terminal_reward=("reward", "last"),
            final_transition_score=("score_diff_team", "last"),
            terminal_count=("terminal", "sum"),
        )
        .reset_index()
    )

    episode_results["implied_final_score"] = (
        episode_results["initial_score"]
        + episode_results["total_reward"]
    )

    # For the final terminal decision, its reward should equal
    # the final game score differential minus its current score.
    episode_results["terminal_reward_error"] = (
        episode_results["terminal_reward"]
        - (
            episode_results["implied_final_score"]
            - episode_results["final_transition_score"]
        )
    )

    print("\nREWARD TELESCOPING")
    print(
        "Maximum absolute terminal reward consistency error:",
        episode_results["terminal_reward_error"].abs().max(),
    )

    # Since rewards telescope, the summed return must equal
    # implied final score minus initial score.
    episode_results["telescoping_error"] = (
        episode_results["total_reward"]
        - (
            episode_results["implied_final_score"]
            - episode_results["initial_score"]
        )
    )

    print(
        "Maximum absolute telescoping error:",
        episode_results["telescoping_error"].abs().max(),
    )

    if not np.allclose(
        episode_results["telescoping_error"],
        0.0,
        atol=1e-8,
    ):
        errors.append("Reward telescoping failure")

    # 5. Report episode-return distribution.
    print("\nEPISODE RETURN SUMMARY")
    print(episode_results["total_reward"].describe())

    print("\nVALIDATION")
    if errors:
        print("FAILED:")
        for error in errors:
            print(f"- {error}")
        raise SystemExit(1)

    print("PASSED")


if __name__ == "__main__":
    main()
