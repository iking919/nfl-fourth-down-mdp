
import numpy as np

from src.models.transition_kernel import (
    ACTIONS,
    NEXT_STATE_FEATURES,
    STATE_FEATURES,
    FourthDownTransitionModel,
    load_data,
    make_game_split,
)


SAMPLES_PER_STATE_ACTION = 10
RANDOM_SEED = 42


def main():
    print("TRANSITION SAMPLING AUDIT")
    print("=" * 70)

    df = load_data()
    train, test = make_game_split(df)

    print("Training observations:", len(train))
    print("Testing observations:", len(test))
    print("Testing games:", test["game_id"].nunique())

    print("\nFitting model...")
    model = FourthDownTransitionModel(k=30)
    model.fit(train)

    rng = np.random.default_rng(RANDOM_SEED)

    counts = {
        "terminal": 0,
        "nonterminal": 0,
    }

    unsupported = {
        action: 0 for action in ACTIONS
    }

    eligible_candidate_counts = []

    violations = {
        "invalid_probability": 0,
        "invalid_terminal_next_state": 0,
        "invalid_terminal_reward": 0,
        "missing_nonterminal_state": 0,
        "invalid_next_state": 0,
        "invalid_clock_transition": 0,
        "invalid_reward": 0,
        "invalid_quarter_transition": 0,
        "invalid_quarter_value": 0,
        "backward_quarter": 0,
        "invalid_clock_value": 0,
        "invalid_ydstogo": 0,
        "invalid_yardline": 0,
    }

    examples = []

    # Terminal rewards must come from the action-specific
    # terminal training examples.
    terminal_rewards = {
        action: train.loc[
            train["terminal"]
            & (train["fourth_down_action"] == action),
            "reward",
        ].to_numpy()
        for action in ACTIONS
    }

    total_samples = 0

    for _, row in test.iterrows():
        state = row[STATE_FEATURES].to_dict()

        is_home_team = int(
            row["posteam"] == row["home_team"]
        )

        for action in ACTIONS:
            candidates = train.loc[
                (~train["terminal"])
                & (train["fourth_down_action"] == action)
            ]

            valid_quarter = (
                candidates["next_qtr"] >= state["qtr"]
            )

            valid_clock = (
                (candidates["next_qtr"] > state["qtr"])
                | (
                    (candidates["next_qtr"] == state["qtr"])
                    & (
                        candidates["next_time"]
                        <= state["game_seconds_remaining"]
                    )
                )
            )

            eligible_count = int(
                (valid_quarter & valid_clock).sum()
            )

            if eligible_count == 0:
                unsupported[action] += 1
                continue

            eligible_candidate_counts.append(
                eligible_count
            )

            for _ in range(SAMPLES_PER_STATE_ACTION):
                result = model.sample_transition(
                    state=state,
                    action=action,
                    is_home_team=is_home_team,
                    rng=rng,
                )

                total_samples += 1

                probability = result["terminal_probability"]

                if not (
                    np.isfinite(probability)
                    and 0.0 <= probability <= 1.0
                ):
                    violations["invalid_probability"] += 1

                reward = result["reward"]

                if not np.isfinite(reward):
                    violations["invalid_reward"] += 1

                if result["terminal"]:
                    counts["terminal"] += 1

                    if result["next_state"] is not None:
                        violations[
                            "invalid_terminal_next_state"
                        ] += 1

                    valid_rewards = terminal_rewards[action]

                    if not np.any(
                        np.isclose(
                            reward,
                            valid_rewards,
                            atol=1e-10,
                        )
                    ):
                        violations[
                            "invalid_terminal_reward"
                        ] += 1

                    continue

                counts["nonterminal"] += 1

                next_state = result["next_state"]

                if next_state is None:
                    violations[
                        "missing_nonterminal_state"
                    ] += 1
                    continue

                if not all(
                    feature in next_state
                    for feature in NEXT_STATE_FEATURES
                ):
                    violations["invalid_next_state"] += 1
                    continue

                values = np.array(
                    [
                        next_state[feature]
                        for feature in NEXT_STATE_FEATURES
                    ],
                    dtype=float,
                )

                if not np.isfinite(values).all():
                    violations["invalid_next_state"] += 1
                    continue

                next_qtr = next_state["next_qtr"]
                next_time = next_state["next_time"]
                next_ydstogo = next_state["next_ydstogo"]
                next_yardline = next_state["next_yardline_100"]
                next_score = next_state["next_score_diff_team"]

                # Validate each next-state variable independently.
                if not (1 <= next_qtr <= 5):
                    violations["invalid_quarter_value"] += 1

                if next_qtr < state["qtr"]:
                    violations["backward_quarter"] += 1

                if not (0 <= next_time <= 3600):
                    violations["invalid_clock_value"] += 1

                if not (1 <= next_ydstogo <= 40):
                    violations["invalid_ydstogo"] += 1

                if not (1 <= next_yardline <= 99):
                    violations["invalid_yardline"] += 1

                invalid_state = (
                    not (1 <= next_qtr <= 5)
                    or next_qtr < state["qtr"]
                    or not (0 <= next_time <= 3600)
                    or not (1 <= next_ydstogo <= 40)
                    or not (1 <= next_yardline <= 99)
                )

                if invalid_state:
                    violations["invalid_next_state"] += 1

                # A clock increase within the same quarter is invalid.
                # A later quarter may have a reset game clock.
                invalid_clock_transition = (
                    next_qtr == state["qtr"]
                    and next_time > state["game_seconds_remaining"]
                )

                if invalid_clock_transition:
                    violations["invalid_clock_transition"] += 1

                if (
                    invalid_state or invalid_clock_transition
                ) and len(examples) < 10:
                    examples.append({
                        "action": action,
                        "current_qtr": state["qtr"],
                        "current_time": state["game_seconds_remaining"],
                        "next_qtr": next_qtr,
                        "next_time": next_time,
                        "next_ydstogo": next_ydstogo,
                        "next_yardline": next_yardline,
                    })

    print("\nSAMPLE COUNTS")
    print("=" * 70)
    print("Total samples:", total_samples)
    print("Terminal:", counts["terminal"])
    print("Nonterminal:", counts["nonterminal"])

    print("\nEMPIRICAL TRANSITION SUPPORT")
    print("=" * 70)

    total_unsupported = sum(unsupported.values())

    print(
        "Unsupported state/action combinations:",
        total_unsupported,
    )

    for action, count in unsupported.items():
        print(f"{action:15s}: {count}")

    if eligible_candidate_counts:
        support = np.array(eligible_candidate_counts)

        print(
            "Supported combinations with fewer than k candidates:",
            int((support < model.transition_kernel.k).sum()),
        )
        print("Minimum eligible candidates:", int(support.min()))
        print("Median eligible candidates:", float(np.median(support)))
        print("Maximum eligible candidates:", int(support.max()))

    print("\nVALIDATION VIOLATIONS")
    print("=" * 70)

    for name, count in violations.items():
        print(f"{name:35s}: {count}")

    total_violations = sum(violations.values())

    print("\nVIOLATION EXAMPLES")
    print("=" * 70)

    for example in examples:
        print(example)

    print("\nAUDIT RESULT")
    print("=" * 70)

    if total_violations == 0:
        print("PASS: No transition consistency violations found.")
    else:
        print(
            f"FAIL: Found {total_violations} validation violations."
        )


if __name__ == "__main__":
    main()
