import random
from collections import deque
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

random.seed(42)
np.random.seed(42)

SIZE = 9
walls = (
    {(1, col) for col in range(2, 7)}
    | {(row, 6) for row in range(2, 6)}
    | {(7, col) for col in range(1, 5)}
)
treasure = (8, 8)
snakepit = (6, 5)
actions = [(-1, 0), (0, 1), (1, 0), (0, -1)]
arrows = ['↑', '→', '↓', '←']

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


def epsilon_greedy(Q, state, epsilon):
    if random.random() < epsilon:
        return random.randrange(len(actions))
    q = Q[state]
    best = np.flatnonzero(q == q.max())
    return int(random.choice(best))


# SARSA: on-policy TD control with epsilon-greedy greedification
episodes = 20000
alpha = 0.1
gamma = 1.0
eps_start, eps_end = 1.0, 0.01
max_steps = 1000

Q = np.zeros((SIZE, SIZE, len(actions)))
episode_returns = []
episode_lengths = []

for ep in range(episodes):
    # linear decay of epsilon -> policy becomes (almost) greedy at the end
    epsilon = max(eps_end, eps_start - (eps_start - eps_end) * ep / (0.8 * episodes))

    state = random.choice(start_states)
    action = epsilon_greedy(Q, state, epsilon)
    G = 0
    steps = 0
    done = False

    while not done and steps < max_steps:
        next_state, reward, done = step(state, actions[action])
        G += reward
        steps += 1

        if done:
            target = reward  # terminal state has value 0
        else:
            next_action = epsilon_greedy(Q, next_state, epsilon)
            target = reward + gamma * Q[next_state][next_action]

        Q[state][action] += alpha * (target - Q[state][action])

        if not done:
            state, action = next_state, next_action

    episode_returns.append(G)
    episode_lengths.append(steps)


# Greedy policy and its value
policy = np.argmax(Q, axis=2)
values = np.max(Q, axis=2)


# Reference: true optimal values from shortest path to treasure
# (used only to check the result, not by the agent)
def optimal_values():
    dist = {treasure: 0}
    queue = deque([treasure])
    while queue:
        r, c = queue.popleft()
        for dr, dc in actions:
            nb = (r + dr, c + dc)
            if (0 <= nb[0] < SIZE and 0 <= nb[1] < SIZE
                    and nb not in walls and nb != snakepit and nb not in dist):
                dist[nb] = dist[(r, c)] + 1
                queue.append(nb)
    v = np.full((SIZE, SIZE), np.nan)
    for s in start_states:
        v[s] = 51 - dist[s]  # (d - 1) steps of -1, then +50
    return v


v_star = optimal_values()


def greedy_path_length(start):
    state, steps = start, 0
    while steps < 200:
        state, _, done = step(state, actions[policy[state]])
        steps += 1
        if done:
            return state, steps
    return state, None


n_optimal = 0
for s in start_states:
    end, length = greedy_path_length(s)
    if end == treasure and 51 - length == v_star[s]:
        n_optimal += 1

errors = np.array([abs(values[s] - v_star[s]) for s in start_states])
print(f'States where greedy policy is optimal: {n_optimal}/{len(start_states)}')
print(f'Mean |max_a Q(s,a) - v*(s)|: {errors.mean():.2f}, max: {errors.max():.2f}')
print(f'Mean return of last 1000 episodes: {np.mean(episode_returns[-1000:]):.2f}')

results_dir = Path(__file__).resolve().parent / 'results'
results_dir.mkdir(exist_ok=True)
np.save(results_dir / 'sarsa_q.npy', Q)
np.save(results_dir / 'sarsa_returns.npy', np.array(episode_returns))


# Plot 1: greedy policy + max_a Q(s, a) heatmap
heatmap = values.copy()
for state in walls | {treasure, snakepit}:
    heatmap[state] = np.nan

cmap = plt.colormaps['RdYlGn'].copy()
cmap.set_bad('white')
fig, ax = plt.subplots(figsize=(9, 8))
img = ax.imshow(heatmap, cmap=cmap)
fig.colorbar(img, ax=ax, label='max_a Q(s, a)')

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
            ax.text(col, row - 0.15, arrows[policy[state]],
                    ha='center', va='center', fontsize=16)
            ax.text(col, row + 0.3, f'{values[state]:.1f}',
                    ha='center', va='center', fontsize=8)

ax.set_xticks(range(SIZE), labels=range(1, SIZE + 1))
ax.set_yticks(range(SIZE), labels=range(1, SIZE + 1))
ax.set_xlabel('Column')
ax.set_ylabel('Row')
ax.set_title('SARSA - greedy policy and max_a Q(s, a)')
plt.tight_layout()
fig.savefig(results_dir / 'sarsa_policy.png', dpi=200)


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
ax2.set_title('SARSA - learning curve')
ax2.legend()
plt.tight_layout()
fig2.savefig(results_dir / 'sarsa_learning_curve.png', dpi=200)
plt.show()