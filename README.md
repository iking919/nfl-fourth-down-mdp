# NFL Fourth-Down Decision-Making with Markov Decision Processes

## Overview

This project uses a Markov Decision Process (MDP) to study NFL fourth-down decisions. Given a game situation, the model evaluates three possible actions: going for it, attempting a field goal, or punting.

An action-conditioned transition model estimates future game states and rewards, while a terminal-state model estimates the probability of a game ending. These estimates are used in Bellman value iteration to calculate action values and recommend decisions.

The objective is to maximize expected cumulative score differential. The project evaluates the model's recommendations and limitations but does not establish that the learned policy outperforms actual coaching decisions.

## Dataset

The project uses 2024 NFL play-by-play data.

- **3,997** fourth-down decisions
- **285** games
- **3,427** nonterminal transitions
- **570** terminal team-game episodes

Historical fourth-down action distribution:

| Action | Decisions |
|---|---:|
| Punt | 2,119 |
| Field goal | 1,063 |
| Go for it | 815 |

## MDP Formulation

### State

Each game situation is represented by five features:

`(quarter, time remaining in the current quarter, field position, yards to go, score differential)`

These features describe the game situation from the perspective of the team making the fourth-down decision.

### Actions

The available actions are:

- `go` — attempt to convert the fourth down
- `field_goal` — attempt a field goal
- `punt` — punt the ball

Field goal attempts are considered feasible when the estimated kick distance satisfies the project's feasibility constraint.

### Transitions and Rewards

A transition connects a team's current fourth-down decision to its next fourth-down decision, or to the end of the game if no later decision occurs.

The reward is the change in the team's score differential between the current and next decision. For terminal transitions, the reward is the team's final score differential.

The discount factor is **gamma = 1**, so future rewards are not discounted.

## Modeling Approach

The project uses:

- **K-nearest neighbors (KNN):** Estimates action-conditioned nonterminal transitions using up to 30 similar historical situations, standardized state features, and inverse-distance weighting.
- **Terminal-state classifier:** Calibrated logistic regression estimates the probability that an action leads to the end of the game.
- **Terminal reward model:** KNN estimates rewards for terminal transitions.
- **Bellman value iteration:** Combines the transition and reward estimates to calculate action values and recommend decisions.
- **Behavior policy model:** Estimates historical coaching action probabilities for policy-support analysis and off-policy evaluation.

## Experimental Results

The primary experiment uses a game-level 80/20 train-test split with random seed 42:

- **Training:** 228 games and 3,181 decisions
- **Testing:** 57 games and 816 decisions

The learned policy's recommendations on the test set were:

| Recommended action | Decisions | Percentage |
|---|---:|---:|
| Go for it | 511 | 62.62% |
| Field goal | 193 | 23.65% |
| Punt | 112 | 13.73% |

The experiment was repeated with four random seeds (21, 42, 84, and 123). Going for it remained the most frequently recommended action in every split, accounting for approximately 63%–68% of recommendations.

### Model Validation

- The transition model reduced next score differential prediction MAE from 7.300 to 3.722, approximately a **49% reduction** compared with an action-conditioned historical-average baseline.
- The terminal classifier achieved a held-out ROC-AUC of **0.959**.
- The terminal reward model achieved an MAE of **3.484**, compared with **3.669** for the historical-average baseline.

These results measure predictive performance on historical data; they do not establish the accuracy of counterfactual outcomes under actions that coaches did not take.

### Policy Evaluation

Evaluating whether the learned policy would outperform historical coaching decisions proved difficult because the data is observational.

- Only **54 of 702** held-out nonterminal decisions had sufficient support for all three possible actions.
- The deterministic learned policy had no complete matching held-out trajectories.
- The best model-oriented stochastic policy evaluation had an effective sample size of approximately **3.3 out of 114** game-team episodes.

Consequently, the available data does not support a reliable claim that the learned policy improves real-world coaching decisions.

## Limitations

- Historical coaching decisions are observational, not randomized.
- Important factors such as player personnel, injuries, weather, and tactical context are not fully represented.
- Counterfactual outcomes are unavailable for actions that coaches did not select.
- Limited overlap between historical decisions and model recommendations makes off-policy evaluation unreliable.
- KNN estimates may be less reliable in situations with few similar historical examples.
- The objective maximizes expected score differential rather than directly maximizing win probability.

## Repository Structure

```text
nfl-fourth-down-mdp/
├── data/
│   ├── raw/
│   └── processed/
├── figures/
├── results/
├── scripts/
├── src/
├── README.md
└── requirements.txt
```

## Reproduction

Clone the repository:

```bash
git clone https://github.com/iking919/nfl-fourth-down-mdp.git
cd nfl-fourth-down-mdp
```

Create and activate a virtual environment (Windows Git Bash):

```bash
python -m venv .venv
source .venv/Scripts/activate
pip install -r requirements.txt
```

Run the data preparation and modeling workflow:

```bash
python -m src.download_data
python -m src.build_transitions
python -m src.build_decision_transitions
```

Evaluate the Bellman policy using the primary split:

```bash
python -m scripts.evaluate_bellman_policy --seed 42
```

Additional split evaluations use seeds 21, 84, and 123. Validation and policy-support analysis scripts are available in the `scripts/` directory.

## Technologies

- Python
- pandas and NumPy
- scikit-learn
- Matplotlib
- nflverse play-by-play data

## Project Information

Developed for ECSE 6494. The project investigates how an MDP can model fourth-down decision-making using historical NFL data, with particular attention to transition modeling, policy recommendations, and the challenges of evaluating decisions from observational data.
