
import numpy as np
import pandas as pd

from src.models.transition_kernel import (
    ACTIONS,
    STATE_FEATURES,
)

FIELD_GOAL_MAX_DISTANCE = 60.0
FIELD_GOAL_DISTANCE_OFFSET = 17.0


def is_action_feasible(state, action):
    """Return whether an action is available in the given state."""
    if action == "field_goal":
        estimated_distance = (
            float(state["yardline_100"])
            + FIELD_GOAL_DISTANCE_OFFSET
        )
        return estimated_distance <= FIELD_GOAL_MAX_DISTANCE

    return True


def elapsed_game_time(qtr, clock):
    """
    Convert game_seconds_remaining into elapsed game seconds.

    Regulation: 60-minute game.
    Overtime: 10-minute period following regulation.
    """
    if qtr <= 4:
        return 3600 - clock

    return 3600 + (600 - clock)


def state_key(game_id, play_id):
    """Create a consistent key for a fourth-down state."""
    return str(game_id), int(float(play_id))


def neighbor_weights(distances):
    """Apply inverse-distance weighting, handling exact matches."""
    distances = np.asarray(distances, dtype=float)

    exact_matches = np.isclose(
        distances,
        0.0,
        atol=1e-10,
    )

    if exact_matches.any():
        weights = exact_matches.astype(float)
    else:
        weights = 1.0 / distances

    return weights / weights.sum()


class BellmanSolver:
    def __init__(self, transition_model, gamma=1.0):
        self.transition_model = transition_model
        self.gamma = gamma

        self.values_ = None
        self.action_values_ = None
        self.results_ = None

    def _terminal_expected_reward(self, state, action):
        """
        Estimate expected reward conditional on a terminal transition.
        """
        sampler = self.transition_model.reward_sampler

        state_df = pd.DataFrame(
            [state],
            columns=STATE_FEATURES,
        )

        scaled_state = sampler.scaler.transform(state_df)

        distances, indices = sampler.models[action].kneighbors(
            scaled_state
        )

        neighbors = sampler.candidates[action].iloc[indices[0]]

        weights = neighbor_weights(distances[0])

        rewards = neighbors["reward"].to_numpy(dtype=float)

        return float(np.dot(weights, rewards))

    def _nonterminal_expected_return(
        self,
        state,
        action,
        utility_lookup,
    ):
        """
        Estimate the nonterminal expected return.

        Every sampled transition retains its original probability weight.

        If a successor exists but its utility is unavailable at the
        observed horizon boundary, its continuation utility is set to
        zero. The immediate reward is still included.

        If no temporally valid neighbors exist, return zero as a
        boundary approximation.
        """
        kernel = self.transition_model.transition_kernel

        try:
            neighbors = kernel.get_neighbors(state, action)

        except ValueError as exc:
            if "No temporally valid neighbors" not in str(exc):
                raise

            return 0.0, 0, 0, True

        distances = neighbors["distance"].to_numpy(dtype=float)
        weights = neighbor_weights(distances)

        returns = []
        unsupported_successor_count = 0

        for (_, neighbor), weight in zip(
            neighbors.iterrows(),
            weights,
        ):
            successor_key = state_key(
                neighbor["game_id"],
                neighbor["next_play_id"],
            )

            if successor_key not in utility_lookup:
                raise RuntimeError(
                    "Successor state was not processed before its "
                    f"predecessor: {successor_key}. "
                    f"Current state: {state_key_from_dict(state)}"
                )

            successor_utility = utility_lookup[successor_key]

            if not np.isfinite(successor_utility):
                successor_utility = 0.0
                unsupported_successor_count += 1

            immediate_reward = (
                float(neighbor["next_score_diff_team"])
                - float(neighbor["score_diff_team"])
            )

            expected_return = (
                immediate_reward
                + self.gamma * successor_utility
            )

            returns.append(expected_return * weight)

        return (
            float(np.sum(returns)),
            len(neighbors),
            unsupported_successor_count,
            unsupported_successor_count > 0,
        )

    def evaluate_states(self, states_to_evaluate, continuation_values):
        """
        Evaluate states using a transition model fitted on training data
        and continuation utilities from training states.

        Test rewards and observed outcomes are not used to calculate
        action values.
        """
        data = states_to_evaluate.copy().reset_index(drop=True)

        required = (
            STATE_FEATURES
            + [
                "game_id",
                "play_id",
                "posteam",
                "home_team",
                "fourth_down_action",
            ]
        )

        missing = sorted(set(required) - set(data.columns))

        if missing:
            raise ValueError(
                f"Missing required columns: {missing}"
            )

        if continuation_values is None:
            raise ValueError(
                "Training continuation utilities are required."
            )

        keys = [
            state_key(row.game_id, row.play_id)
            for row in data.itertuples()
        ]

        if len(keys) != len(set(keys)):
            raise ValueError(
                "Evaluation data contains duplicate game/play IDs."
            )

        records = []

        for row in data.itertuples(index=False):
            state = {
                feature: getattr(row, feature)
                for feature in STATE_FEATURES
            }

            is_home_team = int(
                row.posteam == row.home_team
            )

            feasible_actions = [
                action
                for action in ACTIONS
                if is_action_feasible(state, action)
            ]

            q_values = {
                action: np.nan
                for action in ACTIONS
            }

            diagnostics = {}

            for action in ACTIONS:
                if action not in feasible_actions:
                    diagnostics[action] = {
                        "p_terminal": np.nan,
                        "terminal_reward": np.nan,
                        "neighbors": 0,
                        "unsupported_successors": 0,
                        "boundary_fallback": False,
                    }
                    continue

                p_terminal = (
                    self.transition_model.predict_terminal_probability(
                        state,
                        action,
                        is_home_team,
                    )
                )

                terminal_return = (
                    self._terminal_expected_reward(
                        state,
                        action,
                    )
                )

                (
                    nonterminal_return,
                    neighbor_count,
                    unsupported_successor_count,
                    boundary_fallback,
                ) = self._nonterminal_expected_return(
                    state,
                    action,
                    continuation_values,
                )

                q_value = (
                    p_terminal * terminal_return
                    + (1.0 - p_terminal) * nonterminal_return
                )

                q_values[action] = float(q_value)

                diagnostics[action] = {
                    "p_terminal": float(p_terminal),
                    "terminal_reward": float(terminal_return),
                    "neighbors": neighbor_count,
                    "unsupported_successors": (
                        unsupported_successor_count
                    ),
                    "boundary_fallback": boundary_fallback,
                }

            supported = {
                action: value
                for action, value in q_values.items()
                if np.isfinite(value)
            }

            if supported:
                optimal_action = max(
                    supported,
                    key=supported.get,
                )

                sorted_values = sorted(
                    supported.values(),
                    reverse=True,
                )

                utility = sorted_values[0]

                decision_margin = (
                    sorted_values[0] - sorted_values[1]
                    if len(sorted_values) >= 2
                    else np.nan
                )
            else:
                optimal_action = None
                utility = np.nan
                decision_margin = np.nan

            actual_action = row.fourth_down_action

            q_actual = q_values.get(
                actual_action,
                np.nan,
            )

            q_recommended = (
                q_values.get(optimal_action, np.nan)
                if optimal_action is not None
                else np.nan
            )

            record = {
                "q_go": q_values["go"],
                "q_field_goal": q_values["field_goal"],
                "q_punt": q_values["punt"],
                "optimal_action": optimal_action,
                "utility": utility,
                "decision_margin": decision_margin,
                "q_actual_action": q_actual,
                "q_recommended_action": q_recommended,
                "estimated_q_gap_vs_actual": (
                    q_recommended - q_actual
                ),
                "feasible_action_count": len(feasible_actions),
                "supported_action_count": len(supported),
                "complete_action_support": (
                    len(supported) == len(feasible_actions)
                ),
            }

            for action in ACTIONS:
                record[f"p_terminal_{action}"] = (
                    diagnostics[action]["p_terminal"]
                )

                record[f"terminal_reward_{action}"] = (
                    diagnostics[action]["terminal_reward"]
                )

                record[f"neighbors_{action}"] = (
                    diagnostics[action]["neighbors"]
                )

                record[f"unsupported_successors_{action}"] = (
                    diagnostics[action]["unsupported_successors"]
                )

                record[f"boundary_fallback_{action}"] = (
                    diagnostics[action]["boundary_fallback"]
                )

            fallback_columns = [
                f"boundary_fallback_{action}"
                for action in ACTIONS
            ]

            record["boundary_fallback_count"] = sum(
                record[column]
                for column in fallback_columns
            )

            record["any_boundary_fallback"] = (
                record["boundary_fallback_count"] > 0
            )

            records.append(record)

        return pd.concat(
            [
                data,
                pd.DataFrame(records),
            ],
            axis=1,
        )

    def solve_value_iteration(
        self,
        training_data,
        tolerance=1e-6,
        max_iterations=5000,
    ):
        """
        Solve the estimated finite-horizon MDP using synchronous
        value iteration.
        """
        data = training_data.copy().reset_index(drop=True)

        required = (
            STATE_FEATURES
            + [
                "game_id",
                "play_id",
                "posteam",
                "home_team",
                "fourth_down_action",
            ]
        )

        missing = sorted(set(required) - set(data.columns))

        if missing:
            raise ValueError(
                f"Missing required columns: {missing}"
            )

        if tolerance <= 0:
            raise ValueError("Tolerance must be positive.")

        if max_iterations < 1:
            raise ValueError("max_iterations must be positive.")

        keys = [
            state_key(row.game_id, row.play_id)
            for row in data.itertuples()
        ]

        if len(keys) != len(set(keys)):
            raise ValueError(
                "Training data contains duplicate game/play state IDs."
            )

        # --------------------------------------------------
        # 1. Precompute feasible state-action transitions
        # --------------------------------------------------

        print("\nPrecomputing transition information...")

        transitions = {}
        feasible_actions_by_key = {}

        for row in data.itertuples(index=False):
            key = state_key(row.game_id, row.play_id)

            state = {
                feature: getattr(row, feature)
                for feature in STATE_FEATURES
            }

            is_home_team = int(
                row.posteam == row.home_team
            )

            feasible_actions = [
                action
                for action in ACTIONS
                if is_action_feasible(state, action)
            ]

            feasible_actions_by_key[key] = feasible_actions
            transitions[key] = {}

            for action in feasible_actions:
                p_terminal = (
                    self.transition_model.predict_terminal_probability(
                        state,
                        action,
                        is_home_team,
                    )
                )

                terminal_reward = (
                    self._terminal_expected_reward(
                        state,
                        action,
                    )
                )

                kernel = self.transition_model.transition_kernel

                try:
                    neighbors = kernel.get_neighbors(
                        state,
                        action,
                    )

                    weights = neighbor_weights(
                        neighbors["distance"].to_numpy()
                    )

                    nonterminal_transitions = []

                    for (_, neighbor), weight in zip(
                        neighbors.iterrows(),
                        weights,
                    ):
                        successor_key = state_key(
                            neighbor["game_id"],
                            neighbor["next_play_id"],
                        )

                        if successor_key not in set(keys):
                            raise RuntimeError(
                                "Successor state missing from "
                                f"training data: {successor_key}"
                            )

                        immediate_reward = (
                            float(neighbor["next_score_diff_team"])
                            - float(neighbor["score_diff_team"])
                        )

                        nonterminal_transitions.append(
                            (
                                float(weight),
                                successor_key,
                                immediate_reward,
                            )
                        )

                    boundary_fallback = False

                except ValueError as exc:
                    if "No temporally valid neighbors" not in str(exc):
                        raise

                    nonterminal_transitions = []
                    boundary_fallback = True

                transitions[key][action] = {
                    "p_terminal": float(p_terminal),
                    "terminal_reward": float(terminal_reward),
                    "nonterminal": nonterminal_transitions,
                    "boundary_fallback": boundary_fallback,
                }

        # --------------------------------------------------
        # 2. Initialize all state utilities to zero
        # --------------------------------------------------

        utility_lookup = {
            key: 0.0
            for key in keys
        }

        # --------------------------------------------------
        # 3. Synchronous value iteration
        # --------------------------------------------------

        print("Running value iteration...")

        converged = False
        final_delta = np.inf

        for iteration in range(1, max_iterations + 1):
            new_utilities = {}

            for key in keys:
                q_values = {}

                for action in feasible_actions_by_key[key]:
                    transition = transitions[key][action]

                    p_terminal = transition["p_terminal"]
                    terminal_return = transition["terminal_reward"]

                    nonterminal_return = 0.0

                    for (
                        weight,
                        successor_key,
                        immediate_reward,
                    ) in transition["nonterminal"]:

                        successor_utility = (
                            utility_lookup[successor_key]
                        )

                        nonterminal_return += weight * (
                            immediate_reward
                            + self.gamma * successor_utility
                        )

                    q_value = (
                        p_terminal * terminal_return
                        + (1.0 - p_terminal) * nonterminal_return
                    )

                    q_values[action] = q_value

                if not q_values:
                    raise RuntimeError(
                        f"No feasible actions for state {key}."
                    )

                new_utilities[key] = max(q_values.values())

            final_delta = max(
                abs(
                    new_utilities[key]
                    - utility_lookup[key]
                )
                for key in keys
            )

            utility_lookup = new_utilities

            if iteration == 1 or iteration % 10 == 0:
                print(
                    f"Iteration {iteration}: "
                    f"max utility change = {final_delta:.10f}"
                )

            if final_delta < tolerance:
                converged = True
                break

        if not converged:
            raise RuntimeError(
                "Value iteration did not converge within "
                f"{max_iterations} iterations. "
                f"Final change: {final_delta}"
            )

        # --------------------------------------------------
        # 4. Generate final action values and diagnostics
        # --------------------------------------------------

        results = self.evaluate_states(
            data,
            continuation_values=utility_lookup,
        )

        results["value_iteration_iterations"] = iteration
        results["value_iteration_delta"] = final_delta

        self.values_ = utility_lookup

        self.action_values_ = {
            key: {
                "go": float(row.q_go),
                "field_goal": float(row.q_field_goal),
                "punt": float(row.q_punt),
            }
            for key, row in zip(
                keys,
                results.itertuples(index=False),
            )
        }

        self.results_ = results

        print("\nVALUE ITERATION RESULTS")
        print("=" * 60)
        print("Iterations:", iteration)
        print("Converged:", converged)
        print("Final maximum utility change:", final_delta)
        print("Training states:", len(results))

        print("\nOPTIMAL ACTION COUNTS")
        print(results["optimal_action"].value_counts())

        print("\nFEASIBLE ACTION SUPPORT")
        print(results["feasible_action_count"].value_counts())

        print("\nBOUNDARY FALLBACKS")
        print(
            "States with fallback:",
            results["any_boundary_fallback"].sum(),
        )

        return results

    def solve(self, training_data):
        """
        Perform backward induction over training states.
        """
        data = training_data.copy().reset_index(drop=True)

        required = (
            STATE_FEATURES
            + [
                "game_id",
                "play_id",
                "posteam",
                "home_team",
            ]
        )

        missing = sorted(
            set(required) - set(data.columns)
        )

        if missing:
            raise ValueError(
                f"Missing required columns: {missing}"
            )

        keys = [
            state_key(row.game_id, row.play_id)
            for row in data.itertuples()
        ]

        if len(keys) != len(set(keys)):
            raise ValueError(
                "Training data contains duplicate game/play state IDs."
            )

        data["state_key"] = keys

        data["_elapsed_time"] = [
            elapsed_game_time(qtr, clock)
            for qtr, clock in zip(
                data["qtr"],
                data["game_seconds_remaining"],
            )
        ]

        ordered = data.sort_values(
            "_elapsed_time",
            ascending=False,
            kind="stable",
        )

        utility_lookup = {}
        action_value_lookup = {}
        diagnostics_lookup = {}
        feasible_actions_lookup = {}

        for row in ordered.itertuples():
            key = row.state_key

            state = {
                feature: getattr(row, feature)
                for feature in STATE_FEATURES
            }

            is_home_team = int(
                row.posteam == row.home_team
            )

            feasible_actions = [
                action
                for action in ACTIONS
                if is_action_feasible(state, action)
            ]

            feasible_actions_lookup[key] = feasible_actions

            q_values = {
                action: np.nan
                for action in ACTIONS
            }

            diagnostics = {}

            for action in ACTIONS:
                if action not in feasible_actions:
                    diagnostics[action] = {
                        "terminal_probability": np.nan,
                        "terminal_expected_reward": np.nan,
                        "nonterminal_neighbor_count": 0,
                        "unsupported_successor_count": 0,
                        "boundary_fallback": False,
                    }
                    continue

                p_terminal = (
                    self.transition_model.predict_terminal_probability(
                        state,
                        action,
                        is_home_team,
                    )
                )

                terminal_return = (
                    self._terminal_expected_reward(
                        state,
                        action,
                    )
                )

                (
                    nonterminal_return,
                    neighbor_count,
                    unsupported_successor_count,
                    boundary_fallback,
                ) = self._nonterminal_expected_return(
                    state,
                    action,
                    utility_lookup,
                )

                q_value = (
                    p_terminal * terminal_return
                    + (1.0 - p_terminal) * nonterminal_return
                )

                q_values[action] = float(q_value)

                diagnostics[action] = {
                    "terminal_probability": float(p_terminal),
                    "terminal_expected_reward": float(terminal_return),
                    "nonterminal_neighbor_count": neighbor_count,
                    "unsupported_successor_count": (
                        unsupported_successor_count
                    ),
                    "boundary_fallback": boundary_fallback,
                }

            supported = {
                action: value
                for action, value in q_values.items()
                if np.isfinite(value)
            }

            if not supported:
                raise RuntimeError(
                    f"No feasible action values for state {key}."
                )

            best_action = max(
                supported,
                key=supported.get,
            )

            utility_lookup[key] = float(supported[best_action])

            action_value_lookup[key] = q_values
            diagnostics_lookup[key] = diagnostics

        results = data.drop(
            columns=["state_key", "_elapsed_time"]
        ).copy()

        for action, suffix in [
            ("go", "go"),
            ("field_goal", "field_goal"),
            ("punt", "punt"),
        ]:
            results[f"q_{suffix}"] = [
                action_value_lookup[key][action]
                for key in keys
            ]

            results[f"p_terminal_{suffix}"] = [
                diagnostics_lookup[key][action][
                    "terminal_probability"
                ]
                for key in keys
            ]

            results[f"terminal_reward_{suffix}"] = [
                diagnostics_lookup[key][action][
                    "terminal_expected_reward"
                ]
                for key in keys
            ]

            results[f"neighbors_{suffix}"] = [
                diagnostics_lookup[key][action][
                    "nonterminal_neighbor_count"
                ]
                for key in keys
            ]

            results[f"unsupported_successors_{suffix}"] = [
                diagnostics_lookup[key][action][
                    "unsupported_successor_count"
                ]
                for key in keys
            ]

            results[f"boundary_fallback_{suffix}"] = [
                diagnostics_lookup[key][action][
                    "boundary_fallback"
                ]
                for key in keys
            ]

        results["utility"] = [
            utility_lookup[key]
            for key in keys
        ]

        def select_optimal_action(key):
            supported = {
                action: value
                for action, value in action_value_lookup[key].items()
                if np.isfinite(value)
            }

            if not supported:
                return None

            return max(
                supported,
                key=supported.get,
            )

        results["optimal_action"] = [
            select_optimal_action(key)
            for key in keys
        ]

        results["feasible_action_count"] = [
            len(feasible_actions_lookup[key])
            for key in keys
        ]

        results["supported_action_count"] = (
            results[
                ["q_go", "q_field_goal", "q_punt"]
            ].notna().sum(axis=1)
        )

        results["complete_action_support"] = (
            results["supported_action_count"]
            == results["feasible_action_count"]
        )

        fallback_columns = [
            "boundary_fallback_go",
            "boundary_fallback_field_goal",
            "boundary_fallback_punt",
        ]

        results["boundary_fallback_count"] = (
            results[fallback_columns].sum(axis=1)
        )

        results["any_boundary_fallback"] = (
            results["boundary_fallback_count"] > 0
        )

        self.values_ = utility_lookup
        self.action_values_ = action_value_lookup
        self.results_ = results

        print("\nBELLMAN SOLVER RESULTS")
        print("=" * 70)

        finite_utilities = sum(
            np.isfinite(value)
            for value in utility_lookup.values()
        )

        print("Training states:", len(results))
        print("Finite utilities:", finite_utilities)
        print(
            "Unsupported utilities:",
            len(results) - finite_utilities,
        )

        print("\nFEASIBLE ACTION SUPPORT")
        print("=" * 70)
        print(
            results["feasible_action_count"]
            .value_counts()
            .sort_index()
            .to_string()
        )

        print("\nBOUNDARY FALLBACKS")
        print("=" * 70)
        print(
            "States with at least one fallback:",
            int(results["any_boundary_fallback"].sum()),
        )

        for action, suffix in [
            ("go", "go"),
            ("field_goal", "field_goal"),
            ("punt", "punt"),
        ]:
            print(
                f"{action}:",
                int(results[f"boundary_fallback_{suffix}"].sum()),
            )

        print("\nOPTIMAL ACTION COUNTS")
        print("=" * 70)
        print(
            results["optimal_action"]
            .value_counts(dropna=False)
            .to_string()
        )

        return results


def state_key_from_dict(state):
    """Format a state dictionary for diagnostic error messages."""
    return {
        feature: state[feature]
        for feature in STATE_FEATURES
    }
