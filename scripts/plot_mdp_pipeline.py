
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


OUTPUT_DIR = Path("figures")
OUTPUT_DIR.mkdir(exist_ok=True)

fig, ax = plt.subplots(figsize=(15, 7))
ax.set_xlim(0, 15)
ax.set_ylim(0, 7)
ax.axis("off")

# Each box represents a major stage of the project.
boxes = [
    (0.3, 4.5, 2.2, 1.25, "NFL play-by-play data",
     "2024 season\n49,492 plays"),
    (3.0, 4.5, 2.2, 1.25, "Decision extraction",
     "Fourth-down states\nand outcomes"),
    (5.7, 4.5, 2.2, 1.25, "MDP construction",
     "States, actions,\nrewards, transitions"),
    (8.4, 4.5, 2.2, 1.25, "Model estimation",
     "KNN transitions\nTerminal classifier"),
    (11.1, 4.5, 2.2, 1.25, "Bellman solver",
     "Value iteration\nOptimal action"),
]

for x, y, w, h, title, subtitle in boxes:
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.08",
        linewidth=1.5,
        edgecolor="black",
        facecolor="white",
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2, y + 0.82, title,
        ha="center", va="center",
        fontsize=11, fontweight="bold",
    )
    ax.text(
        x + w / 2, y + 0.35, subtitle,
        ha="center", va="center",
        fontsize=9,
    )

# Arrows between the main stages.
for i in range(len(boxes) - 1):
    x1 = boxes[i][0] + boxes[i][2]
    x2 = boxes[i + 1][0]
    y = boxes[i][1] + boxes[i][3] / 2

    ax.add_patch(
        FancyArrowPatch(
            (x1 + 0.08, y),
            (x2 - 0.08, y),
            arrowstyle="->",
            mutation_scale=15,
            linewidth=1.5,
        )
    )

# Evaluation branch.
evaluation = FancyBboxPatch(
    (8.4, 1.2), 4.9, 1.35,
    boxstyle="round,pad=0.08",
    linewidth=1.5,
    edgecolor="black",
    facecolor="white",
)
ax.add_patch(evaluation)

ax.text(
    10.85, 2.05,
    "Held-out evaluation and diagnostics",
    ha="center", va="center",
    fontsize=11, fontweight="bold",
)
ax.text(
    10.85, 1.55,
    "Policy behavior • Model validation • OPE and support",
    ha="center", va="center",
    fontsize=9,
)

# Connect the Bellman solver to evaluation.
ax.add_patch(
    FancyArrowPatch(
        (12.2, 4.4),
        (11.2, 2.65),
        arrowstyle="->",
        mutation_scale=15,
        linewidth=1.5,
        connectionstyle="arc3,rad=0.15",
    )
)

# Training/test split note.
ax.text(
    1.4, 2.0,
    "Game-level train/test split\n\n"
    "Training games: model fitting\n"
    "Held-out games: evaluation",
    ha="center", va="center",
    fontsize=10,
    bbox=dict(
        boxstyle="round,pad=0.5",
        facecolor="white",
        edgecolor="black",
    ),
)

ax.text(
    7.5, 6.5,
    "Fourth-Down Decision-Making Pipeline",
    ha="center", va="center",
    fontsize=17, fontweight="bold",
)

fig.savefig(
    OUTPUT_DIR / "mdp_pipeline.png",
    dpi=300,
    bbox_inches="tight",
)
plt.close(fig)

print("Saved figures/mdp_pipeline.png")
