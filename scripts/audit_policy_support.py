import numpy as np
import pandas as pd

from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from src.models.transition_kernel import (
    ACTIONS,
    STATE_FEATURES,
    load_data,
    make_game_split,
)


BELLMAN_PATH = "results/bellman_test_values.csv"
PROPENSITY_PATH = "data/processed/action_propensity_predictions_2024.csv"
OUTPUT_DIR = "results/policy_support_audit"

KEYS = ["game_id", "posteam", "play_id"]
PROPENSITY_THRESHOLDS = [0.05, 0.10, 0.20]
GEOMETRIC_PERCENTILE = 90
K_NEIGHBORS = 30


def temporal_candidate_count(candidates, state):
    valid_quarter = candidates["next_qtr"] >= state["qtr"]

    valid_clock = (
        (candidates["next_qtr"] > state["qtr"])
        | (
            (candidates["next_qtr"] == state["qtr"])
            & (candidates["next_time"] <= state["game_seconds_remaining"])
        )
    )

    return int((valid_quarter & valid_clock).sum())


def geometric_support(train, test):
    """Reproduce the existing action-specific geometric support method."""
    train = train.loc[~train["terminal"]].copy()
    test = test.loc[~test["terminal"]].copy()

    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train[STATE_FEATURES])
    test_scaled = scaler.transform(test[STATE_FEATURES])

    candidates_by_action = {
        action: train.loc[train["fourth_down_action"] == action].copy()
        for action in ACTIONS
    }

    results = pd.DataFrame(index=test.index)

    for action in ACTIONS:
        mask = train["fourth_down_action"].to_numpy() == action
        action_states = train_scaled[mask]

        if len(action_states) < 2:
            raise ValueError(f"Insufficient training observations for {action}")

        model = NearestNeighbors(n_neighbors=1, metric="euclidean")
        model.fit(action_states)

        # Leave-one-out distances establish the training reference threshold.
        loo_distances, _ = model.kneighbors(
            action_states,
            n_neighbors=2,
        )
        # Explicit queries include each row itself at distance zero.
        # The second neighbor is therefore its nearest other observation.
        reference_distances = loo_distances[:, 1]

        threshold = np.percentile(
            reference_distances,
            GEOMETRIC_PERCENTILE,
        )

        test_distances, _ = model.kneighbors(test_scaled, n_neighbors=1)
        distances = test_distances[:, 0]

        results[f"distance_{action}"] = distances
        results[f"geometric_{action}"] = distances <= threshold
        results[f"temporal_candidates_{action}"] = [
            temporal_candidate_count(candidates_by_action[action], row)
            for _, row in test.iterrows()
        ]

        print(
            f"{action:12s} "
            f"P{GEOMETRIC_PERCENTILE} distance threshold={threshold:.4f}"
        )

    results["geometric_all_three"] = results[
        [f"geometric_{action}" for action in ACTIONS]
    ].all(axis=1)

    results["temporal_all_three"] = results[
        [f"temporal_candidates_{action}" for action in ACTIONS]
    ].ge(K_NEIGHBORS).all(axis=1)

    return results


def summarize_group(df, group_column):
    rows = []

    for group, subset in df.groupby(group_column, dropna=False):
        rows.append({
            "support_group": str(group),
            "n": len(subset),
            "share": len(subset) / len(df),
            "historical_action_agreement": (
                subset["historical_agreement"].mean()
            ),
            "mean_estimated_q_gap": (
                subset["estimated_q_gap_vs_actual"].mean()
            ),
            "median_estimated_q_gap": (
                subset["estimated_q_gap_vs_actual"].median()
            ),
            "mean_decision_margin": subset["decision_margin"].mean(),
            "recommended_go": (
                subset["optimal_action"] == "go"
            ).sum(),
            "recommended_field_goal": (
                subset["optimal_action"] == "field_goal"
            ).sum(),
            "recommended_punt": (
                subset["optimal_action"] == "punt"
            ).sum(),
        })

    return pd.DataFrame(rows)


def main():
    from pathlib import Path

    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading datasets...")
    full_data = load_data()
    train, test = make_game_split(full_data, random_state=42)

    bellman = pd.read_csv(BELLMAN_PATH)
    propensity = pd.read_csv(PROPENSITY_PATH)

    for name, frame in [
        ("Bellman", bellman),
        ("Propensity", propensity),
    ]:
        missing = set(KEYS) - set(frame.columns)
        if missing:
            raise ValueError(f"{name} data missing keys: {missing}")

        if frame.duplicated(KEYS).any():
            raise ValueError(f"{name} data has duplicate decision keys")

    # Confirm the Bellman file corresponds to the expected held-out split.
    expected_keys = set(map(tuple, test[KEYS].to_numpy()))
    bellman_keys = set(map(tuple, bellman[KEYS].to_numpy()))

    if expected_keys != bellman_keys:
        raise ValueError(
            "Bellman file does not match the seed-42 held-out split."
        )

    print("Joining held-out decisions to out-of-fold propensities...")
    audit = bellman.merge(
        propensity[KEYS + [
            "observed_action_probability",
            "prob_field_goal",
            "prob_go",
            "prob_punt",
        ]],
        on=KEYS,
        how="left",
        validate="one_to_one",
    )

    if audit["observed_action_probability"].isna().any():
        raise ValueError("Some held-out decisions lack propensity predictions")

    # Propensity of the action recommended by the Bellman policy.
    audit["recommended_action_propensity"] = [
        row[f"prob_{row['optimal_action']}"]
        for _, row in audit.iterrows()
    ]

    audit["recommended_action_geometric_p90"] = pd.Series(
    pd.NA, index=audit.index, dtype="boolean"
)
    audit["recommended_action_temporal_candidates"] = np.nan
        
    print("\nReconstructing geometric and temporal support...")
    geometric = geometric_support(train, test)

    # Map geometric results to held-out nonterminal decisions only.
    nonterminal_keys = test.loc[~test["terminal"], KEYS].copy()
    geometric = geometric.reset_index(drop=True)
    nonterminal_keys = nonterminal_keys.reset_index(drop=True)

    geometric = pd.concat([nonterminal_keys, geometric], axis=1)

    audit = audit.merge(
        geometric,
        on=KEYS,
        how="left",
        validate="one_to_one",
    )

    for index, row in audit.iterrows():
        if row["terminal"]:
            continue

        action = row["optimal_action"]
        audit.loc[index, "recommended_action_geometric_p90"] = bool(
            row[f"geometric_{action}"]
        )
        audit.loc[index, "recommended_action_temporal_candidates"] = (
            row[f"temporal_candidates_{action}"]
        )

    # Individual recommended-action support.
    for threshold in PROPENSITY_THRESHOLDS:
        audit[f"recommended_propensity_ge_{threshold:.2f}"] = (
            audit["recommended_action_propensity"] >= threshold
        )

    audit["recommended_action_support_group"] = "terminal"
    nonterminal = ~audit["terminal"]

    propensity_supported = (
        audit["recommended_action_propensity"] >= 0.05
    )
    geometric_supported = (
        audit["recommended_action_geometric_p90"] == True
    )

    audit.loc[
        nonterminal & propensity_supported & geometric_supported,
        "recommended_action_support_group",
    ] = "both"

    audit.loc[
        nonterminal & propensity_supported & ~geometric_supported,
        "recommended_action_support_group",
    ] = "propensity_only"

    audit.loc[
        nonterminal & ~propensity_supported & geometric_supported,
        "recommended_action_support_group",
    ] = "geometric_only"

    audit.loc[
        nonterminal & ~propensity_supported & ~geometric_supported,
        "recommended_action_support_group",
    ] = "neither"

    # Joint support: every action must meet both thresholds.
    audit["propensity_all_three_005"] = (
        audit[[f"prob_{action}" for action in ACTIONS]] >= 0.05
    ).all(axis=1)

    audit["joint_all_three_support"] = (
        audit["propensity_all_three_005"]
        & (audit["geometric_all_three"] == True)
    )

    audit["historical_agreement"] = (
        audit["optimal_action"] == audit["fourth_down_action"]
    )

    # Save the row-level audit.
    audit_path = output_dir / "heldout_policy_support_audit.csv"
    audit.to_csv(audit_path, index=False)

    print("\nOVERALL HELD-OUT SUPPORT")
    print("=" * 75)
    print("Held-out decisions:", len(audit))
    print("Terminal decisions:", int(audit["terminal"].sum()))
    print("Nonterminal decisions:", int((~audit["terminal"]).sum()))

    nonterminal_audit = audit.loc[~audit["terminal"]]

    print("\nRecommended-action propensity:")
    print(
        nonterminal_audit["recommended_action_propensity"]
        .describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9])
        .round(4)
        .to_string()
    )

    for threshold in PROPENSITY_THRESHOLDS:
        column = f"recommended_propensity_ge_{threshold:.2f}"
        count = int(nonterminal_audit[column].sum())
        print(
            f"Recommended action propensity >= {threshold:.2f}: "
            f"{count}/{len(nonterminal_audit)} "
            f"({count / len(nonterminal_audit):.1%})"
        )

    print("\nRecommended-action support groups:")
    print(
        nonterminal_audit["recommended_action_support_group"]
        .value_counts()
        .to_string()
    )

    print("\nAll-three-action common support:")
    print(
        "Propensity >= .05:",
        int(nonterminal_audit["propensity_all_three_005"].sum()),
        "/", len(nonterminal_audit),
    )
    print(
        "Geometric P90:",
        int(nonterminal_audit["geometric_all_three"].sum()),
        "/", len(nonterminal_audit),
    )
    print(
        "Both:",
        int(nonterminal_audit["joint_all_three_support"].sum()),
        "/", len(nonterminal_audit),
    )

    # Summaries for recommended-action support and joint all-action support.
    recommended_summary = summarize_group(
        nonterminal_audit,
        "recommended_action_support_group",
    )
    recommended_summary.to_csv(
        output_dir / "recommended_action_support_summary.csv",
        index=False,
    )

    joint_summary = summarize_group(
        nonterminal_audit,
        "joint_all_three_support",
    )
    joint_summary.to_csv(
        output_dir / "joint_common_support_summary.csv",
        index=False,
    )

    print("\nPOLICY RESULTS BY RECOMMENDED-ACTION SUPPORT")
    print("=" * 100)
    print(recommended_summary.round(4).to_string(index=False))

    print("\nPOLICY RESULTS BY JOINT ALL-ACTION SUPPORT")
    print("=" * 100)
    print(joint_summary.round(4).to_string(index=False))

    print("\nRECOMMENDED ACTION BY SUPPORT GROUP")
    print("=" * 100)
    action_table = pd.crosstab(
        nonterminal_audit["recommended_action_support_group"],
        nonterminal_audit["optimal_action"],
    )
    print(action_table.to_string())

    print("\nFILES SAVED")
    print(audit_path)
    print(output_dir / "recommended_action_support_summary.csv")
    print(output_dir / "joint_common_support_summary.csv")


if __name__ == "__main__":
    main()