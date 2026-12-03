import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA_PATH = (
    "data/processed/fourth_down_mdp_transitions_2024.csv"
)

STATE_FEATURES = [
    "qtr",
    "game_seconds_remaining",
    "ydstogo",
    "yardline_100",
    "score_diff_team",
]

NEXT_STATE_FEATURES = [
    "next_qtr",
    "next_time",
    "next_ydstogo",
    "next_yardline_100",
    "next_score_diff_team",
]

ACTIONS = ["go", "field_goal", "punt"]

NUMERIC_FEATURES = [
    "qtr",
    "game_seconds_remaining",
    "ydstogo",
    "yardline_100",
    "score_diff_team",
    "is_home_team",
]

CATEGORICAL_FEATURES = [
    "fourth_down_action",
]

CLASSIFIER_FEATURES = (
    NUMERIC_FEATURES + CATEGORICAL_FEATURES
)


def load_data():
    df = pd.read_csv(DATA_PATH)

    required = (
        STATE_FEATURES
        + NEXT_STATE_FEATURES
        + [
            "game_id",
            "fourth_down_action",
            "terminal",
            "reward",
            "posteam",
            "home_team",
        ]
    )

    missing = sorted(set(required) - set(df.columns))

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    df["terminal"] = df["terminal"].astype(bool)

    if not set(df["fourth_down_action"].unique()).issubset(
        set(ACTIONS)
    ):
        raise ValueError("Unexpected action value found.")

    return df


def make_game_split(df, random_state=42):
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=random_state,
    )

    train_idx, test_idx = next(
        splitter.split(
            df,
            groups=df["game_id"],
        )
    )

    train = df.iloc[train_idx].copy()
    test = df.iloc[test_idx].copy()

    train_games = set(train["game_id"])
    test_games = set(test["game_id"])

    if train_games.intersection(test_games):
        raise AssertionError(
            "Game leakage detected between train and test."
        )

    return train, test

class TerminalOutcomeModel:
    def __init__(self, calibration_fraction=0.20, random_state=42):
        self.calibration_fraction = calibration_fraction
        self.random_state = random_state
        self.model = None
        self.calibrator = None

    def fit(self, training_data):
        data = training_data.copy()

        data["is_home_team"] = (
            data["posteam"] == data["home_team"]
        ).astype(int)

        splitter = GroupShuffleSplit(
            n_splits=1,
            test_size=self.calibration_fraction,
            random_state=self.random_state,
        )

        fit_idx, calibration_idx = next(
            splitter.split(
                data,
                data["terminal"].astype(int),
                groups=data["game_id"],
            )
        )

        fit_data = data.iloc[fit_idx]
        calibration_data = data.iloc[calibration_idx]

        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])

        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ])

        preprocessing = ColumnTransformer([
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            (
                "categorical",
                categorical_pipeline,
                CATEGORICAL_FEATURES,
            ),
        ])

        self.model = Pipeline([
            ("preprocessing", preprocessing),
            (
                "classifier",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    random_state=self.random_state,
                ),
            ),
        ])

        self.model.fit(
            fit_data[CLASSIFIER_FEATURES],
            fit_data["terminal"].astype(int),
        )

        calibration_scores = self.model.predict_proba(
            calibration_data[CLASSIFIER_FEATURES]
        )[:, 1]

        calibration_labels = (
            calibration_data["terminal"].astype(int).to_numpy()
        )

        # Fit a one-dimensional sigmoid calibration mapping
        # using only the separate calibration games.
        self.calibrator = LogisticRegression(
            C=1e6,
            solver="lbfgs",
            random_state=self.random_state,
        )

        self.calibrator.fit(
            calibration_scores.reshape(-1, 1),
            calibration_labels,
        )

        self.fit_games = fit_data["game_id"].nunique()
        self.calibration_games = (
            calibration_data["game_id"].nunique()
        )

        return self

    def predict_probability(self, state, action, is_home_team):
        if self.model is None or self.calibrator is None:
            raise RuntimeError("Terminal model has not been fitted.")

        row = {
            "qtr": state["qtr"],
            "game_seconds_remaining": state["game_seconds_remaining"],
            "ydstogo": state["ydstogo"],
            "yardline_100": state["yardline_100"],
            "score_diff_team": state["score_diff_team"],
            "is_home_team": is_home_team,
            "fourth_down_action": action,
        }

        X = pd.DataFrame([row])

        raw_probability = self.model.predict_proba(
            X[CLASSIFIER_FEATURES]
        )[:, 1]

        calibrated_probability = self.calibrator.predict_proba(
            raw_probability.reshape(-1, 1)
        )[:, 1][0]

        return float(np.clip(calibrated_probability, 0.0, 1.0))

class TerminalRewardSampler:
    def __init__(self, k=30):
        self.k = k
        self.scaler = StandardScaler()
        self.models = {}
        self.candidates = {}

    def fit(self, training_data):
        terminal = training_data.loc[
            training_data["terminal"]
        ].copy()

        if terminal.empty:
            raise ValueError(
                "No terminal training observations."
            )

        self.scaler.fit(terminal[STATE_FEATURES])

        for action in ACTIONS:
            candidates = terminal.loc[
                terminal["fourth_down_action"] == action
            ].copy()

            if candidates.empty:
                raise ValueError(
                    f"No terminal rewards available for {action}."
                )

            scaled_states = self.scaler.transform(
                candidates[STATE_FEATURES]
            )

            model = NearestNeighbors(
                n_neighbors=min(self.k, len(candidates)),
                metric="euclidean",
            )

            model.fit(scaled_states)

            self.models[action] = model
            self.candidates[action] = candidates.reset_index(
                drop=True
            )

        return self

    def sample_reward(self, state, action, rng=None):
        if rng is None:
            rng = np.random.default_rng()

        if action not in self.models:
            raise ValueError(
                f"Unsupported action: {action}"
            )

        state_df = pd.DataFrame(
            [state],
            columns=STATE_FEATURES,
        )

        scaled_state = self.scaler.transform(state_df)

        distances, indices = self.models[action].kneighbors(
            scaled_state
        )

        neighbors = self.candidates[action].iloc[
            indices[0]
        ]

        distances = distances[0]

        exact_matches = np.isclose(
            distances,
            0.0,
            atol=1e-10,
        )

        if exact_matches.any():
            probabilities = exact_matches.astype(float)
            probabilities /= probabilities.sum()
        else:
            weights = 1.0 / distances
            probabilities = weights / weights.sum()

        selected = rng.choice(
            len(neighbors),
            p=probabilities,
        )

        return float(neighbors.iloc[selected]["reward"])

class EmpiricalTransitionKernel:
    def __init__(self, k=30):
        self.k = k
        self.scaler = StandardScaler()
        self.models = {}
        self.candidates = {}

    def fit(self, training_data):
        nonterminal = training_data.loc[
            ~training_data["terminal"]
        ].copy()

        self.scaler.fit(
            nonterminal[STATE_FEATURES]
        )

        for action in ACTIONS:
            candidates = nonterminal.loc[
                nonterminal["fourth_down_action"] == action
            ].copy()

            if candidates.empty:
                raise ValueError(
                    f"No nonterminal training data for {action}."
                )

            scaled_states = self.scaler.transform(
                candidates[STATE_FEATURES]
            )

            n_neighbors = min(self.k, len(candidates))

            model = NearestNeighbors(
                n_neighbors=n_neighbors,
                metric="euclidean",
            )

            model.fit(scaled_states)

            self.models[action] = model
            self.candidates[action] = candidates.reset_index(
                drop=True
            )

        return self

    def get_neighbors(self, state, action):
        if action not in self.models:
            raise ValueError(
                f"Unsupported action: {action}"
            )

        state_df = pd.DataFrame(
            [state],
            columns=STATE_FEATURES,
        )

        scaled_state = self.scaler.transform(state_df)

        candidates = self.candidates[action]

        # A next state cannot occur in an earlier quarter.
        valid_quarter = (
            candidates["next_qtr"] >= state["qtr"]
        )

        # Within the same quarter, the game clock must
        # decrease or remain unchanged. Across quarters,
        # the clock may reset.
        # Within the same quarter, a nonterminal next state
        # must have strictly less time remaining. Across
        # quarters, the clock may reset.
        valid_clock = (
            (candidates["next_qtr"] > state["qtr"])
            | (
                (candidates["next_qtr"] == state["qtr"])
                & (
                    candidates["next_time"]
                    < state["game_seconds_remaining"]
                )
            )
        )

        eligible_mask = valid_quarter & valid_clock
        eligible = candidates.loc[eligible_mask]

        if eligible.empty:
            raise ValueError(
                f"No temporally valid neighbors for "
                f"action '{action}' and state {state}."
            )

        # Calculate distances only against eligible candidates.
        scaled_candidates = self.scaler.transform(
            eligible[STATE_FEATURES]
        )

        distances = np.linalg.norm(
            scaled_candidates - scaled_state,
            axis=1,
        )

        n_neighbors = min(self.k, len(eligible))

        nearest_indices = np.argpartition(
            distances,
            n_neighbors - 1,
        )[:n_neighbors]

        # Sort the selected neighbors by distance.
        nearest_indices = nearest_indices[
            np.argsort(distances[nearest_indices])
        ]

        neighbors = eligible.iloc[
            nearest_indices
        ].copy()

        neighbors["distance"] = distances[nearest_indices]

        return neighbors

    def sample_next_state(self, state, action, rng=None):
        if rng is None:
            rng = np.random.default_rng()

        neighbors = self.get_neighbors(state, action)

        distances = neighbors["distance"].to_numpy()

        exact_matches = np.isclose(
            distances,
            0.0,
            atol=1e-10,
        )

        if exact_matches.any():
            # Sample uniformly among exact historical matches.
            probabilities = exact_matches.astype(float)
            probabilities /= probabilities.sum()

        else:
            # Otherwise use inverse-distance weighting.
            weights = 1.0 / distances
            probabilities = weights / weights.sum()

        selected = rng.choice(
            len(neighbors),
            p=probabilities,
        )

        outcome = neighbors.iloc[selected]

        next_state = outcome[NEXT_STATE_FEATURES].to_dict()

        # Preserve the identity of the historical observation
        # corresponding to this sampled next state.
        next_state["next_game_id"] = outcome["game_id"]
        next_state["next_play_id"] = outcome["next_play_id"]

        return next_state

class FourthDownTransitionModel:
    def __init__(self, k=30):
        self.terminal_model = TerminalOutcomeModel()
        self.reward_sampler = TerminalRewardSampler(k=k)
        self.transition_kernel = EmpiricalTransitionKernel(k=k)

    def fit(self, training_data):
        self.terminal_model.fit(training_data)
        self.reward_sampler.fit(training_data)
        self.transition_kernel.fit(training_data)
        return self

    def predict_terminal_probability(
        self,
        state,
        action,
        is_home_team,
    ):
        return self.terminal_model.predict_probability(
            state,
            action,
            is_home_team,
        )

    def sample_transition(
        self,
        state,
        action,
        is_home_team,
        rng=None,
    ):
        if rng is None:
            rng = np.random.default_rng()

        terminal_probability = self.predict_terminal_probability(
            state,
            action,
            is_home_team,
        )

        is_terminal = (
            rng.random() < terminal_probability
        )

        if is_terminal:
            reward = self.reward_sampler.sample_reward(
                state,
                action,
                rng,
            )

            return {
                "terminal": True,
                "next_state": None,
                "reward": reward,
                "terminal_probability": terminal_probability,
            }

        next_state = self.transition_kernel.sample_next_state(
            state,
            action,
            rng,
        )

        reward = (
            next_state["next_score_diff_team"]
            - state["score_diff_team"]
        )

        return {
            "terminal": False,
            "next_state": next_state,
            "reward": float(reward),
            "terminal_probability": terminal_probability,
        }


def main():
    print("Loading transition data...")
    df = load_data()

    train, test = make_game_split(df)

    print("\nGAME-GROUPED DATA SPLIT")
    print("=" * 60)
    print("Training observations:", len(train))
    print("Testing observations:", len(test))
    print("Training games:", train["game_id"].nunique())
    print("Testing games:", test["game_id"].nunique())

    print("\nTRAINING SUPPORT")
    print("=" * 60)

    for action in ACTIONS:
        action_data = train[
            train["fourth_down_action"] == action
        ]

        terminal_count = action_data["terminal"].sum()
        nonterminal_count = (~action_data["terminal"]).sum()

        print(
            f"{action:12s} "
            f"total={len(action_data):4d} "
            f"terminal={terminal_count:4d} "
            f"nonterminal={nonterminal_count:4d}"
        )

    print("\nFITTING TRANSITION MODEL")
    print("=" * 60)

    model = FourthDownTransitionModel(k=30)
    model.fit(train)

    print("Terminal model fit games:",
          model.terminal_model.fit_games)
    print("Terminal calibration games:",
          model.terminal_model.calibration_games)
    print("Nonterminal kernel neighbors:", 
          model.transition_kernel.k)
    print("Terminal reward neighbors:",
          model.reward_sampler.k)

    # Select one held-out example from each branch.
    examples = {
        "nonterminal": test.loc[~test["terminal"]].iloc[0],
        "terminal": test.loc[test["terminal"]].iloc[0],
    }

    rng = np.random.default_rng(42)

    for label, example in examples.items():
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

        result = model.sample_transition(
            state,
            action,
            is_home_team,
            rng=rng,
        )

        print(f"\nHELD-OUT {label.upper()} EXAMPLE")
        print("=" * 60)
        print("Observed action:", action)
        print("Observed terminal status:", bool(example["terminal"]))
        print(
            "Predicted terminal probability:",
            round(probability, 4),
        )
        print("Sampled terminal status:", result["terminal"])
        print("Sampled reward:", round(result["reward"], 3))

        if result["terminal"]:
            print("Next state: terminal (no next decision)")
        else:
            print("Sampled joint next state:")
            for feature, value in result["next_state"].items():
                print(f"  {feature}: {value}")

    print("\nEND-TO-END DEMONSTRATION COMPLETE")


if __name__ == "__main__":
    main()