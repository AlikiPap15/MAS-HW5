## Solution point 1 

State - value function was estimated with every - visit Monte Carlo with over 20 000 episodes. Every episode starts with 
randomly selected non - terminal state. Each of the four actions was selected with probability 1/4. Discount factor was 
y = 1

![Monte Carlo state-value function](results/monte_carlo_values.png)

On the picture we can see expected return from each state. Random movement can make long episodes with cost of -1 for 
non - terminal transition so estimated values are negative. Near treasure states have usually higher values and near 
left on the top part of the grid have lower values. Results are approximated because it's made on sampled episodes. Blue
area are walls and the labels +50/-50 are rewards for reaching terminal areas. Those terminal areas have 0 value. 
## Solution point 2

Optimal policy was searched with SARSA (on - policy TD control) in `sarsa.py`. Action - value function Q(s, a) was 
initialised with zeros and updated after every step with

Q(S, A) <- Q(S, A) + alpha * [R + y * Q(S', A') - Q(S, A)]

where A' is the action that agent will really take in S' (that is why SARSA is on - policy). If S' is terminal the 
target is just R. Greedification was done with epsilon - greedy policy: with probability epsilon a random action, 
otherwise action with highest Q(s, a). Epsilon was linearly decreased from 1.0 to 0.01 during first 80% of episodes, 
so at the start the agent explores a lot and at the end the policy is almost greedy. Other settings: 20 000 episodes, 
alpha = 0.1, y = 1, every episode starts in random non - terminal state (same as in point 1).

![SARSA greedy policy](results/sarsa_policy.png)

On the picture arrows are greedy actions argmax_a Q(s, a) and numbers are max_a Q(s, a). Values are now positive, 
because the agent goes straight to the treasure: from a state at distance d the return is 50 - (d - 1) = 51 - d. 
To check the result we computed this exact optimal value with shortest path (only for checking, agent doesn't use it). 
Greedy policy reaches the treasure on a shortest path from all 66 non - terminal states and the learned values differ 
from optimal on average by 0.22 (max 0.78). Agent learned to avoid the snake pit: states next to it point away from it, 
and the whole left side goes down along column 1 and then right along row 9, because the wall in row 8 blocks the 
shorter way. From top - left corner both ways around (top and bottom) are 16 steps long, so both are optimal.

![SARSA learning curve](results/sarsa_learning_curve.png)

Learning curve shows return per episode. At start the agent moves almost randomly and returns are very low (like in 
point 1). When epsilon gets smaller returns grow and in last 1000 episodes mean return is around 40.7. Some low 
returns (-50) late in training are random exploration steps into the snake pit. Because SARSA learns the value of 
the epsilon - greedy policy it follows, during training it is a bit "careful" near the snake pit, but at the end 
epsilon is small so the learned greedy policy is the optimal one.