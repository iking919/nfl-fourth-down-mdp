import numpy as np
import pandas as pd

from collections import defaultdict


INPUT_PATH = (
    "results/ope_stochasticity/"
    "heldout_stochastic_policy_probabilities.csv"
)

OUTPUT_DIR = "results/ope_stochasticity"

EPSILONS = [
    0.0, 0.1, 0.2, 0.3, 0.4,
    0.5, 0.6, 0.7, 0.8, 0.9,
    0.95, 1.0,
]

N_BOOTSTRAPS = 2000
BOOTSTRAP_SEED = 42

EPISODE_KEYS = ["game_id", "posteam"]


def effective_sample_size(log_weights):
    """Calculate ESS from log weights without numerical overflow."""
    log_weights = np.asarray(log_weights, dtype=float)
    finite = np.isfinite(log_weights)

    if not finite.any():
        return 0.0, 0.0

    values = log_weights[finite]
    weights = np.exp(values - values.max())
    normalized = weights / weights.sum()

    ess = 1.0 / np.square(normalized).sum()

    return float(ess), float(normalized.max())


def build_episodes(df, epsilon):
    """Build chronologically ordered team-game episodes."""
    log_column = f"log_ratio_eps_{epsilon}"

    episodes = []

    for (game_id, posteam), group in df.groupby(
        EPISODE_KEYS,
        sort=False,
    ):
        group = group.sort_values("play_id")

        rewards = group["reward"].to_numpy(dtype=float)
        log_ratios = group[log_column].to_numpy(dtype=float)

        cumulative_logs = np.cumsum(log_ratios)

        # Once a target action has zero probability, all later
        # cumulative trajectory weights remain zero.
        zero_positions = np.where(~np.isfinite(log_ratios))[0]

        if len(zero_positions):
            cumulative_logs[zero_positions[0]:] = -np.inf

        episodes.append(
            {
                "game_id": game_id,
                "posteam": posteam,
                "rewards": rewards,
                "log_weights": cumulative_logs,
            }
        )

    return episodes


def estimate_pdis(episodes):
    """
    Calculate ordinary PDIS and self-normalized PDIS.

    Ordinary PDIS:
        (1/N) * sum_i sum_t W_it * r_it

    Self-normalized PDIS:
        sum_t [sum_i W_it*r_it / sum_i W_it]
    """
    n_episodes = len(episodes)

    if n_episodes == 0:
        raise ValueError("No episodes supplied.")

    max_steps = max(len(ep["rewards"]) for ep in episodes)

    ordinary_contributions = []
    snpdis_contributions = []
    depth_rows = []

    ordinary_overflow = False
    unsupported_depths = 0

    for step in range(max_steps):
        active = [
            ep for ep in episodes
            if len(ep["rewards"]) > step
        ]

        logs = np.array(
            [ep["log_weights"][step] for ep in active],
            dtype=float,
        )

        rewards = np.array(
            [ep["rewards"][step] for ep in active],
            dtype=float,
        )

        finite = np.isfinite(logs)
        supported = int(finite.sum())

        ess, max_share = effective_sample_size(logs)

        # Ordinary PDIS contribution.
        if finite.any():
            max_log = logs[finite].max()

            if max_log > 700:
                ordinary_overflow = True
            else:
                weights = np.zeros(len(logs), dtype=float)
                weights[finite] = np.exp(logs[finite])

                ordinary_contributions.append(
                    float(np.dot(weights, rewards))
                )
        else:
            ordinary_contributions.append(0.0)

        # Self-normalized contribution.
        if finite.any():
            shifted_weights = np.exp(
                logs[finite] - logs[finite].max()
            )

            normalized_weights = (
                shifted_weights / shifted_weights.sum()
            )

            snpdis_contributions.append(
                float(
                    np.dot(
                        normalized_weights,
                        rewards[finite],
                    )
                )
            )
        else:
            unsupported_depths += 1

        depth_rows.append(
            {
                "step": step + 1,
                "active_episodes": len(active),
                "supported_episodes": supported,
                "support_rate": (
                    supported / len(active) if active else 0.0
                ),
                "ess": ess,
                "ess_fraction": (
                    ess / len(active) if active else 0.0
                ),
                "max_weight_share": max_share,
            }
        )

    if ordinary_overflow:
        ordinary_estimate = np.nan
    else:
        ordinary_estimate = (
            sum(ordinary_contributions) / n_episodes
        )

    if unsupported_depths:
        snpdis_estimate = np.nan
    else:
        snpdis_estimate = sum(snpdis_contributions)

    return {
        "ordinary_pdis": ordinary_estimate,
        "self_normalized_pdis": snpdis_estimate,
        "unsupported_depths": unsupported_depths,
        "ordinary_overflow": ordinary_overflow,
        "depths": depth_rows,
    }


def bootstrap_by_game(episodes, n_bootstraps, rng):
    """
    Resample games as clusters, retaining both team episodes
    from each sampled game.
    """
    games = sorted(
        {ep["game_id"] for ep in episodes}
    )

    episodes_by_game = defaultdict(list)

    for ep in episodes:
        episodes_by_game[ep["game_id"]].append(ep)

    results = []

    for bootstrap_id in range(n_bootstraps):
        sampled_games = rng.choice(
            games,
            size=len(games),
            replace=True,
        )

        sampled_episodes = []

        for game_id in sampled_games:
            sampled_episodes.extend(
                episodes_by_game[game_id]
            )

        estimates = estimate_pdis(sampled_episodes)

        results.append(
            {
                "bootstrap_id": bootstrap_id,
                "ordinary_pdis": estimates["ordinary_pdis"],
                "self_normalized_pdis": (
                    estimates["self_normalized_pdis"]
                ),
            }
        )

    return pd.DataFrame(results)


def percentile_interval(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        return np.nan, np.nan, 0

    lower, upper = np.percentile(values, [2.5, 97.5])

    return float(lower), float(upper), len(values)


def main():
    import os

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Loading held-out stochastic-policy evaluation...")
    df = pd.read_csv(INPUT_PATH)

    required_columns = [
        "game_id",
        "posteam",
        "play_id",
        "reward",
        "fourth_down_action",
        "terminal",
    ]

    missing = set(required_columns) - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    if df.duplicated(
        ["game_id", "posteam", "play_id"]
    ).any():
        raise ValueError("Duplicate decision identifiers.")

    df = df.sort_values(
        ["game_id", "posteam", "play_id"]
    ).copy()

    print("Held-out decisions:", len(df))
    print("Held-out games:", df["game_id"].nunique())
    print(
        "Team-game episodes:",
        df.groupby(EPISODE_KEYS).ngroups,
    )

    # Verify exactly one terminal decision per episode.
    terminal_counts = df.groupby(EPISODE_KEYS)["terminal"].sum()

    if not (terminal_counts == 1).all():
        raise ValueError(
            "Every team-game episode must have exactly one terminal row."
        )

    rng = np.random.default_rng(BOOTSTRAP_SEED)

    estimate_rows = []
    diagnostic_rows = []
    bootstrap_frames = []

    for epsilon in EPSILONS:
        print(f"\nEvaluating epsilon={epsilon:.2f}")

        episodes = build_episodes(df, epsilon)

        point = estimate_pdis(episodes)

        print(
            "Ordinary PDIS:",
            point["ordinary_pdis"],
        )
        print(
            "Self-normalized PDIS:",
            point["self_normalized_pdis"],
        )
        print(
            "Unsupported depths:",
            point["unsupported_depths"],
        )

        # Sequential ESS diagnostics.
        for row in point["depths"]:
            diagnostic_rows.append(
                {
                    "epsilon": epsilon,
                    **row,
                }
            )

        # Cluster bootstrap.
        bootstrap = bootstrap_by_game(
            episodes,
            N_BOOTSTRAPS,
            rng,
        )

        bootstrap["epsilon"] = epsilon
        bootstrap_frames.append(bootstrap)

        ordinary_low, ordinary_high, ordinary_valid = (
            percentile_interval(
                bootstrap["ordinary_pdis"]
            )
        )

        sn_low, sn_high, sn_valid = percentile_interval(
            bootstrap["self_normalized_pdis"]
        )

        estimate_rows.append(
            {
                "epsilon": epsilon,
                "games": df["game_id"].nunique(),
                "episodes": len(episodes),
                "ordinary_pdis": point["ordinary_pdis"],
                "ordinary_ci_low": ordinary_low,
                "ordinary_ci_high": ordinary_high,
                "ordinary_valid_bootstraps": ordinary_valid,
                "self_normalized_pdis": (
                    point["self_normalized_pdis"]
                ),
                "snpdis_ci_low": sn_low,
                "snpdis_ci_high": sn_high,
                "snpdis_valid_bootstraps": sn_valid,
                "unsupported_depths": (
                    point["unsupported_depths"]
                ),
                "ordinary_overflow": (
                    point["ordinary_overflow"]
                ),
            }
        )

    estimates = pd.DataFrame(estimate_rows)
    diagnostics = pd.DataFrame(diagnostic_rows)
    bootstrap_results = pd.concat(
        bootstrap_frames,
        ignore_index=True,
    )

    estimates.to_csv(
        f"{OUTPUT_DIR}/pdis_estimates.csv",
        index=False,
    )

    diagnostics.to_csv(
        f"{OUTPUT_DIR}/pdis_sequential_diagnostics.csv",
        index=False,
    )

    bootstrap_results.to_csv(
        f"{OUTPUT_DIR}/pdis_bootstrap_replicates.csv",
        index=False,
    )

    print("\nPDIS ESTIMATES")
    print("=" * 120)
    print(estimates.round(4).to_string(index=False))

    print("\nSEQUENTIAL DIAGNOSTICS")
    print("=" * 100)

    for epsilon in EPSILONS:
        subset = diagnostics[
            diagnostics["epsilon"] == epsilon
        ]

        if subset.empty:
            continue

        print(
            f"\nEpsilon {epsilon:.2f}: "
            f"minimum ESS={subset['ess'].min():.3f}, "
            f"median ESS={subset['ess'].median():.3f}, "
            f"minimum ESS fraction={subset['ess_fraction'].min():.4f}"
        )

    print("\nSAVED OUTPUTS")
    print("=" * 60)
    print(f"{OUTPUT_DIR}/pdis_estimates.csv")
    print(f"{OUTPUT_DIR}/pdis_sequential_diagnostics.csv")
    print(f"{OUTPUT_DIR}/pdis_bootstrap_replicates.csv")


if __name__ == "__main__":
    main()