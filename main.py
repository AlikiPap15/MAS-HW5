import random
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

random.seed(42)

SIZE = 9
walls = (
    {(1, col) for col in range(2, 7)}
    | {(row, 6) for row in range(2, 6)}
    | {(7, col) for col in range(1, 5)}
)
treasure = (8, 8)
snakepit = (6, 5)
actions = [(-1, 0), (0, 1), (1, 0), (0, -1)]

start_states = [
    (row, col)
    for row in range(SIZE)
    for col in range(SIZE)
    if (row, col) not in walls
    and (row, col) not in (treasure, snakepit)
]


def step(state, action):
    row, col = state
    dr, dc = action
    next_state = (row + dr, col + dc)

    if (
        not 0 <= next_state[0] < SIZE
        or not 0 <= next_state[1] < SIZE
        or next_state in walls
    ):
        next_state = state

    if next_state == treasure:
        return next_state, 50, True
    if next_state == snakepit:
        return next_state, -50, True
    return next_state, -1, False


values = np.zeros((SIZE, SIZE))
visits = np.zeros((SIZE, SIZE), dtype=int)
episodes = 20000

for _ in range(episodes):
    state = random.choice(start_states)
    episode = []
    done = False

    while not done:
        action = random.choice(actions)
        next_state, reward, done = step(state, action)
        episode.append((state, reward))
        state = next_state

    G = 0
    for state, reward in reversed(episode):
        G = reward + G
        visits[state] += 1
        values[state] += (G - values[state]) / visits[state]


heatmap = values.copy()
for state in walls | {treasure, snakepit}:
    heatmap[state] = np.nan

cmap = plt.colormaps['RdYlGn'].copy()
cmap.set_bad('white')
fig, ax = plt.subplots(figsize=(9, 8))
img = ax.imshow(heatmap, cmap=cmap)
fig.colorbar(img, ax=ax, label='State value')

for row in range(SIZE):
    for col in range(SIZE):
        state = (row, col)
        if state in walls:
            ax.add_patch(plt.Rectangle(
                (col - 0.5, row - 0.5), 1, 1, color='blue'
            ))
        elif state in (treasure, snakepit):
            color = 'lime' if state == treasure else 'red'
            label = '+50' if state == treasure else '-50'
            ax.add_patch(plt.Rectangle(
                (col - 0.5, row - 0.5), 1, 1, color=color
            ))
            ax.text(col, row, label, ha='center', va='center')
        else:
            ax.text(
                col, row, f'{values[state]:.1f}',
                ha='center', va='center', fontsize=8
            )

ax.set_xticks(range(SIZE), labels=range(1, SIZE + 1))
ax.set_yticks(range(SIZE), labels=range(1, SIZE + 1))
ax.set_xlabel('Column')
ax.set_ylabel('Row')
ax.set_title('Every-visit Monte Carlo - uniform random policy')
plt.tight_layout()
results_dir = Path(__file__).resolve().parent / 'results'
results_dir.mkdir(exist_ok=True)
fig.savefig(results_dir / 'monte_carlo_values.png', dpi=200)
plt.show()

