# Sequential Optimization of NFL Fourth-Down Decisions Using Markov Decision Processes

## Overview

This project investigates NFL fourth-down decision-making using a finite-horizon Markov decision process (MDP).

On fourth down, an offense generally chooses among three actions:

- **Go:** Attempt to convert the fourth down.
- **Field goal:** Attempt a field goal.
- **Punt:** Give the opposing team possession.

The value of each decision depends on more than its immediate outcome. Field position, time remaining, score differential, and future opportunities all influence the consequences of an action.

This project constructs an empirical transition model from 2024 NFL play-by-play data and uses Bellman optimization to identify actions that maximize expected future score differential.

The project also investigates whether the learned policy can be evaluated reliably using held-out historical games. Particular attention is given to transition-model validation, terminal outcomes, action-selection probabilities, and the overlap between the learned policy and historical coaching decisions.

**Important scope distinction:** The implemented objective is expected score differential, not expected points or win probability. The project does not claim that the learned policy has been shown to improve actual NFL outcomes.

## Research Questions

The implemented research focuses on five questions:

1. Can historical NFL play-by-play data be organized into a sequential MDP representation of fourth-down decisions?
2. Can an action-conditioned empirical transition model predict subsequent game states and score changes on held-out games?
3. How does a Bellman-optimized policy distribute recommendations across game situations, and how sensitive are those recommendations to modeling choices?
4. How much overlap exists between the learned policy and historical coaching decisions?
5. Can off-policy evaluation estimate the performance of the learned policy from historical trajectories with adequate statistical support?

## Data

### Source

The project uses the 2024 NFL play-by-play dataset distributed through [nflverse](https://nflverse.com/).

The download script retrieves:

`data/raw/play_by_play_2024.csv`

The analysis focuses on fourth-down decisions with one of three observed action categories:

| Action | Included play types |
|---|---|
| Go | Run or pass |
| Field goal | Field-goal attempt |
| Punt | Punt |

The final decision-transition dataset contains:

- **3,997** fourth-down decisions
- **2,119** punts
- **1,063** field-goal attempts
- **815** go-for-it attempts
- **570** terminal team-game episodes

The dataset is divided by game rather than by individual decision, preventing decisions from the same game from appearing in both training and test sets.

## MDP Formulation

### State representation

The state describes the game situation from the perspective of the team making the fourth-down decision:

\[
s_t =
(q_t,\tau_t,y_t,d_t,x_t)
\]

where:

- \(q_t\): Quarter
- \(\tau_t\): Seconds remaining in the game period
- \(y_t\): Yards to the opponent's end zone (`yardline_100`)
- \(d_t\): Yards required for a first down (`ydstogo`)
- \(x_t\): Current score differential from the acting team's perspective

The score differential is positive when the acting team is leading and negative when it is trailing.

### Action space

\[
A = \{\text{go},\text{field goal},\text{punt}\}
\]

Field-goal feasibility is constrained using an estimated kick distance:

\[
\text{estimated distance}
=
\text{yardline\_100}+17
\]

The model permits field-goal actions when the estimated distance is at most 60 yards. This is a conservative modeling constraint, not a claim that longer field goals are physically impossible.

### Decision transitions

One MDP transition represents the period from one fourth-down decision by a team to that same team's next fourth-down decision, or to the end of the game.

Consequently, a transition can span multiple plays, changes of possession, and different amounts of game time.

For each decision, the next decision by the same team within the same game is identified. If no later fourth-down decision exists, the transition is terminal.

### Reward

The reward is the change in the acting team's score differential:

\[
r_t = x_{t+1}-x_t
\]

For a terminal transition, the final game score differential replaces the next decision's score differential.

This construction measures the change in the team's scoring position over the entire interval between its fourth-down decisions.

The reward construction was independently checked against the raw play-by-play final scores. All 570 terminal rewards matched the independently reconstructed final game margins, and all 3,427 nonterminal rewards matched their corresponding next-decision score changes.

### Bellman objective

The value of a policy is:

\[
U^\pi(s)=
R(s,\pi(s))+
\gamma\sum_{s'}T(s' \mid s,\pi(s))U^\pi(s')
\]

The optimal value satisfies:

\[
U^*(s)=
\max_{a\in A}
\left[
R(s,a)+
\gamma\sum_{s'}T(s' \mid s,a)U^*(s')
\right]
\]

The implementation uses:

\[
\gamma=1
\]

The game clock and finite game horizon provide the temporal structure. The objective is to maximize expected score differential, not win probability.

## Modeling Approach

### Action-conditioned transition kernel

The transition model uses historical transitions associated with the candidate action.

For a given state and action, it retrieves up to 30 nearest historical transitions using the state features. Distances are computed after standardizing the state variables.

Neighbor contributions use inverse-distance weighting:

\[
w_i =
\frac{1/d_i}{\sum_j 1/d_j}
\]

When exact state matches exist, those matches receive the weight instead.

Candidate transitions are also filtered to preserve chronological validity: a successor must occur later in the game than the query state.

### Terminal outcomes

Terminal outcomes are modeled separately using a logistic-regression classifier. The model estimates the probability that the transition is terminal, meaning the acting team has no later fourth-down decision in that game.

The classifier uses the current state, candidate action, and home/away context. Its calibration procedure uses a game-grouped training/calibration split.

A separate terminal reward sampler estimates the score-differential reward associated with terminal outcomes using action-conditioned historical examples.

### Bellman optimization

The Bellman solver evaluates feasible actions at training states using the empirical transition kernel and terminal models.

Value iteration is used to calculate state utilities. The resulting training utility estimates are then used to evaluate recommendations at held-out test states.

The held-out evaluation does not fit the transition model or utility function on test outcomes.

### Historical behavior and policy support

A separate action-propensity model estimates the probability of each historical action given the observed game state.

These estimates are used to examine:

- Whether the learned policy recommends actions in states represented by historical data
- Whether all candidate actions have meaningful historical probability
- Whether the learned policy has sufficient overlap with the historical behavior policy for off-policy evaluation

Propensity estimates describe historical action selection. They are not probabilities of successfully converting a fourth down or scoring.

## Experimental Design

### Game-level train/test splits

The primary evaluation uses an 80/20 game-level split with random seed 42.

| Partition | Decisions | Games |
|---|---:|---:|
| Training | 3,181 | 228 |
| Test | 816 | 57 |

No game appears in both partitions.

Additional policy evaluations use seeds 21, 84, and 123 to examine sensitivity to the game split.

### Validation experiments

The project includes the following validation procedures:

1. **Reward construction audit:** Independently reconstructs terminal rewards from final game scores and verifies nonterminal reward consistency.
2. **Transition validation:** Compares nearest-neighbor predictions against an action-conditioned historical-average baseline on held-out nonterminal decisions.
3. **Terminal classifier validation:** Evaluates discrimination, Brier score, log loss, and calibration on held-out games.
4. **Terminal reward validation:** Compares predicted terminal rewards with a historical action-conditioned mean baseline.
5. **Policy sensitivity:** Examines changes in recommendations under different field-goal feasibility thresholds and neighbor counts.
6. **Policy support audit:** Combines action propensities and geometric transition support to identify extrapolation risk.
7. **Off-policy evaluation investigation:** Tests trajectory importance sampling and per-decision importance sampling, including effective sample size and game-cluster bootstrap diagnostics.

## Results

### 1. Held-out Bellman policy

For the seed-42 split, the solver converged in 22 value-iteration steps.

| Metric | Result |
|---|---:|
| Held-out decisions | 816 |
| Held-out games | 57 |
| Recommended go | 511 (62.6%) |
| Recommended field goal | 193 (23.7%) |
| Recommended punt | 112 (13.7%) |
| Agreement with historical action | 36.89% |
| Mean estimated Q-value gap versus historical action | 1.266 |

The 36.89% agreement measures how often the learned recommendation matches the historical action. It is not a measure of policy accuracy or realized improvement.

The estimated Q-value gap is a model-derived quantity. It should not be interpreted as an observed or causal gain from following the recommendation.

### 2. Split robustness

Across four game-level splits, the average recommendation distribution was:

| Action | Average recommendation share |
|---|---:|
| Go | 65.6% |
| Field goal | 19.3% |
| Punt | 15.2% |

Historical-action agreement averaged approximately 36.5%.

The solver converged in 20–22 iterations across these splits, with no unsupported successor states reported in the held-out evaluations.

These splits provide a sensitivity check, not four independent experiments: the training and test sets overlap across different seeds.

### 3. Transition-model validation

On 702 held-out nonterminal decisions, the nearest-neighbor transition model was compared with a baseline that predicts the historical average successor state for the same action.

| Prediction target | KNN MAE | Historical baseline MAE |
|---|---:|---:|
| Next quarter | 0.341 | 0.733 |
| Next clock time (seconds) | 259.28 | 665.75 |
| Next yards to go | 4.649 | 4.580 |
| Next field position | 20.713 | 20.844 |
| Next score differential | 3.722 | 7.300 |
| Reward | 3.722 | 7.300 |

The transition kernel substantially improves predictions of next quarter, game clock, and score differential relative to the historical-average baseline. Its yards-to-go prediction is slightly worse, while field-position error is similar.

Reward MAE improves by approximately 49%.

This is evidence of improved prediction for observed historical actions. It does not establish the accuracy of unobserved counterfactual outcomes.

### 4. Terminal outcome model

On the 816 held-out decisions:

| Metric | Result |
|---|---:|
| ROC-AUC | 0.9591 |
| Brier score | 0.0561 |
| Log loss | 0.1842 |
| Observed terminal rate | 13.97% |
| Mean predicted terminal probability | 12.57% |

The classifier has strong discrimination, but calibration is not perfect. It modestly underpredicts the overall terminal rate, with larger calibration deviations in some probability ranges and game situations.

Overtime calibration is especially uncertain because the held-out overtime sample is very small.

### 5. Terminal reward model

On 114 held-out terminal decisions, the nearest-neighbor reward estimator was compared with an action-conditioned historical mean.

| Metric | KNN | Historical mean |
|---|---:|---:|
| Reward MAE | 3.484 | 3.669 |
| Reward RMSE | 4.959 | 5.177 |

The KNN estimator reduces MAE by approximately 5.0%.

A paired game-cluster bootstrap produced a 95% percentile interval of approximately [0.022, 0.349] for the MAE improvement.

The improvement is modest. As with the nonterminal transition model, this validates prediction on observed terminal actions rather than counterfactual reward accuracy.

### 6. Policy support

The policy-support audit combines action-selection propensities with geometric support from action-specific historical transitions.

Among the 702 held-out nonterminal decisions:

- 407 had both recommended-action propensity and geometric support.
- 169 had neither.
- 86 had propensity support but not geometric support.
- 40 had geometric support but not propensity support.

Only 54 decisions had both propensity support for all three actions and geometric support for all three actions under the selected thresholds.

This indicates that the learned policy often recommends actions in states where historical data provide limited support for comparing all available alternatives.

### 7. Off-policy evaluation

The project investigated whether importance sampling could estimate the learned policy's performance from historical game trajectories.

The deterministic Bellman policy had no complete matching trajectories among the 114 held-out team-game episodes. Consequently, ordinary full-trajectory importance sampling was not usable.

A behavior-regularized stochastic policy was also tested:

\[
\pi_\epsilon(a\mid s)
=
(1-\epsilon)\mathbf{1}[a=a^*(s)]
+
\epsilon b_F(a\mid s)
\]

where \(a^*(s)\) is the Bellman recommendation and \(b_F\) is the estimated historical behavior policy conditioned on feasible actions.

Although this provides nonzero trajectory weights for \(\epsilon>0\), effective sample size remained extremely low for every tested mixture that retained a deterministic Bellman component. Full-trajectory ESS was only approximately 1.1–3.3 out of 114 episodes for the tested values from 0.1 through 0.95.

At \(\epsilon=1\), the target policy is simply the historical behavior policy, for which the importance ratios are one. This is a useful implementation sanity check, but it does not evaluate the learned Bellman policy.

Per-decision importance sampling was also investigated. Its estimates were highly sensitive to importance weights, with effective sample size collapsing at later decision depths and wide game-cluster bootstrap intervals.

**Conclusion:** The available historical data do not support a reliable full-horizon off-policy estimate of the learned policy's value. No causal improvement estimate is reported.

## Interpretation and Limitations

The results demonstrate that an empirical, action-conditioned transition model can capture useful structure in held-out NFL fourth-down data and support a computationally tractable Bellman optimization procedure.

However, several limitations are important:

1. **Historical action selection:** Coaches do not choose actions randomly. Historical outcomes for punts, field goals, and go-for-it attempts come from different game situations.
2. **Unobserved confounding:** The available state representation does not fully capture factors such as personnel, injuries, weather, coaching tendencies, and tactical context.
3. **Counterfactual outcomes:** The observed outcome of a historical action does not reveal what would have happened under an alternative action in the same state.
4. **Limited overlap:** Some states have little historical support for one or more candidate actions.
5. **Model extrapolation:** Nearest-neighbor predictions can still be unreliable when the closest historical examples are distant or sparse.
6. **Terminal calibration:** The terminal classifier discriminates well overall but has calibration limitations, particularly in less common situations.
7. **Off-policy evaluation:** Importance-sampling diagnostics show insufficient effective sample size for a credible full-horizon policy-value estimate.
8. **Objective choice:** Maximizing expected score differential is not equivalent to maximizing win probability. A team trailing late in a game may rationally prefer a higher-variance action even if it has lower expected score differential.

The learned policy should therefore be interpreted as a model-based decision recommendation, not as a proven superior coaching strategy.

## Repository Structure

```text
nfl-fourth-down-mdp/
│
├── data/
│   ├── raw/                  # Downloaded NFL play-by-play data
│   └── processed/            # Constructed decision and transition datasets
│
├── scripts/
│   ├── evaluate_bellman_policy.py
│   ├── run_bellman_solver.py
│   ├── evaluate_policy_baselines.py
│   ├── analyze_policy_behavior.py
│   ├── analyze_terminal_probabilities.py
│   ├── audit_policy_support.py
│   ├── audit_stochastic_policy_support.py
│   ├── evaluate_pdis.py
│   ├── validate_transition_model.py
│   ├── validate_terminal_model.py
│   ├── validate_terminal_reward_sampler.py
│   └── validate_ope_episodes.py
│
├── src/
│   ├── download_data.py
│   ├── preprocess_data.py
│   ├── build_transitions.py
│   ├── build_decision_transitions.py
│   ├── analyze_decisions.py
│   ├── models/
│   │   ├── action_propensity.py
│   │   ├── bellman_solver.py
│   │   ├── transition_kernel.py
│   │   └── ...
│   └── inspection/
│       └── ...
│
├── results/                  # Generated experimental outputs
├── figures/                  # Generated figures
├── requirements.txt
└── README.md
```

Raw data, processed datasets, generated results, and figures are excluded from Git through `.gitignore`. The scripts recreate these artifacts locally.

## Reproduction

### Requirements

- Python 3
- pip
- Git

The project dependencies are listed in `requirements.txt`.

### 1. Clone the repository

```bash
git clone https://github.com/iking919/nfl-fourth-down-mdp.git
cd nfl-fourth-down-mdp
```

### 2. Create and activate a virtual environment

Windows Git Bash:

```bash
python -m venv .venv
source .venv/Scripts/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Download the 2024 play-by-play data

```bash
python -m src.download_data
```

This creates:

`data/raw/play_by_play_2024.csv`

### 4. Build the game transition dataset

```bash
python -m src.build_transitions
```

This creates:

`data/processed/game_transitions_2024.csv`

### 5. Build the fourth-down decision-transition dataset

```bash
python -m src.build_decision_transitions
```

This creates:

`data/processed/fourth_down_mdp_transitions_2024.csv`

The decision-transition builder contains validation assertions for the expected 2024 dataset size, terminal counts, reward completeness, and temporal ordering.

It also refuses to overwrite an existing output file. Move or remove the existing processed file before intentionally rebuilding it.

### 6. Run the held-out Bellman policy evaluation

```bash
python -m scripts.evaluate_bellman_policy --seed 42
```

The script trains on a game-level split, solves the training-state Bellman problem, evaluates held-out states, and saves:

`results/split_robustness/seed_42_bellman_test_values.csv`

Other split seeds can be evaluated with:

```bash
python -m scripts.evaluate_bellman_policy --seed 21
python -m scripts.evaluate_bellman_policy --seed 84
python -m scripts.evaluate_bellman_policy --seed 123
```

### 7. Run validation experiments

The following scripts reproduce the main held-out validation and diagnostic analyses:

```bash
python -m scripts.validate_transition_model
python -m scripts.validate_terminal_model
python -m scripts.validate_terminal_reward_sampler
python -m scripts.validate_ope_episodes
```

Policy and support diagnostics:

```bash
python -m scripts.evaluate_policy_baselines
python -m scripts.analyze_policy_behavior
python -m scripts.analyze_terminal_probabilities
python -m scripts.audit_policy_support
python -m scripts.audit_stochastic_policy_support
python -m scripts.evaluate_pdis
```

These analyses generate files under `results/`. They may take additional time to run because several refit models and perform bootstrap evaluations.

Run commands from the repository root so that relative data and results paths resolve correctly.

## Technology Stack

- **Python** — Primary implementation language
- **pandas** — Data preparation and analysis
- **NumPy** — Numerical computation
- **scikit-learn** — Classification, preprocessing, calibration, and nearest-neighbor models
- **SciPy** — Scientific computing
- **Matplotlib** — Visualization
- **PyArrow** — Data-format support

## Project Information

- **Course:** ECSE 6494
- **Instructor:** Professor Yel
- **Author:** Izaak King
- **Data:** 2024 NFL play-by-play data from nflverse
- **Repository:** https://github.com/iking919/nfl-fourth-down-mdp
