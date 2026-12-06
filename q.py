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

"""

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
        """

learning_rate = 0.8
discount_factor = 0.95
#exploration_prob = 0.1
exploration_min = 0.05

Q_table = np.zeros((SIZE, SIZE, len(actions)))

episode_returns = []

for episode in range(episodes):
    current_state = random.choice(start_states)
    done = False
    G = 0.0

    # Lowers possibility of exploration the further along the episodes we are
    exploration_prob = max(exploration_min, 1.0 - 0.95 * episode / episodes)

    while not done:
        if random.random() < exploration_prob:      # if statement handles random exploration
            chosen_action = random.randrange(len(actions))   
        else:
            chosen_action = int(np.argmax(Q_table[current_state])) # Choose action based on highest value.

        # Create next step
        next_state, reward, done = step(current_state, actions[chosen_action])

        G += reward

        target = reward


        if not done:
            # apply discount factor)
            target += discount_factor * np.max(Q_table[next_state])

        # Save action value for current state 
        q_index = current_state + (chosen_action,)

        # Stores assessment of action
        Q_table[q_index] += learning_rate * (target - Q_table[q_index])

        current_state = next_state

    episode_returns.append(G)

heatmap = np.max(Q_table, axis=2)
for state in walls | {treasure, snakepit}:
    heatmap[state] = np.nan

cmap = plt.colormaps['RdYlGn'].copy()
cmap.set_bad('white')
fig, ax = plt.subplots(figsize=(9, 8))
img = ax.imshow(heatmap, cmap=cmap)
fig.colorbar(img, ax=ax, label='Best Q-value')

arrows = ['↑', '→', '↓', '←']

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
            best_action = int(np.argmax(Q_table[state]))

            ax.text(
                col, row - 0.15, arrows[best_action],
                ha='center', va='center', fontsize=16
            )
            ax.text(
                col, row + 0.3, f'{heatmap[state]:.1f}',
                ha='center', va='center', fontsize=8
            )

q_learning_returns = np.array(episode_returns).copy()
results_dir = Path(__file__).resolve().parent / "results"
results_dir.mkdir(exist_ok=True)
np.save(results_dir / "q_learning_returns.npy", np.array(episode_returns))

ax.set_xticks(range(SIZE), labels=range(1, SIZE + 1))
ax.set_yticks(range(SIZE), labels=range(1, SIZE + 1))
ax.set_xlabel('Column')
ax.set_ylabel('Row')
ax.set_title('Q-learning: best learned action and Q-value')
plt.tight_layout()

results_dir = Path(__file__).resolve().parent / 'results'
results_dir.mkdir(exist_ok=True)
fig.savefig(results_dir / 'q_learning_values.png', dpi=200)
plt.show()

# Plot 2: learning curve
window = 200
smooth = np.convolve(episode_returns, np.ones(window) / window, mode='valid')
fig2, ax2 = plt.subplots(figsize=(9, 4))
ax2.plot(episode_returns, alpha=0.2, label='Return per episode')
ax2.plot(range(window - 1, episodes), smooth,
         label=f'Moving average ({window} episodes)')
ax2.set_ylim(-300, 60)
ax2.set_xlabel('Episode')
ax2.set_ylabel('Return')
ax2.set_title('Q-learning curve')
ax2.legend()
plt.tight_layout()
fig2.savefig(results_dir / 'q_learning_curve.png', dpi=200)
plt.show()