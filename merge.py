from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

results_dir = Path(__file__).resolve().parent / "results"

q_returns = np.load(results_dir / "q_learning_returns.npy")
sarsa_returns = np.load(results_dir / "sarsa_returns.npy")

window = 200

def moving_average(values, window):
    return np.convolve(values, np.ones(window) / window, mode="valid")

fig, ax = plt.subplots(figsize=(9, 4))

for returns, label in [
    (q_returns, "Q-learning"),
    (sarsa_returns, "SARSA"),
]:
    raw_line, = ax.plot(returns, alpha=0.15)
    color = raw_line.get_color()

    ax.plot(
        range(window - 1, len(returns)),
        moving_average(returns, window),
        color=color,
        label=f"{label} ({window}-episode moving average)",
    )

ax.set_ylim(-300, 60)
ax.set_xlabel("Episode")
ax.set_ylabel("Return")
ax.set_title("Q-learning vs SARSA")
ax.legend()
plt.tight_layout()
fig.savefig(results_dir / 'merger.png', dpi=200)
plt.show()