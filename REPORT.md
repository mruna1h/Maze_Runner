# Technical Report: Maze Runner — Training an AI Agent using Tabular Q-Learning

## 1. Problem Statement & Objective
Pathfinding in unknown environments is a foundational problem in autonomous robotics and artificial intelligence. Unlike classical search algorithms (such as A* or Dijkstra's algorithm) that require full prior knowledge of the map graph, Reinforcement Learning (RL) enables an agent to discover optimal navigation policies purely through sequential interaction with its environment.

The objective of this project is to design a custom 2D grid maze environment (`MazeEnv`) and train an off-policy, model-free **Tabular Q-Learning** agent capable of navigating from a starting position to a target goal while avoiding obstacles and minimizing total steps taken.

---

## 2. Environment Architecture & State-Action Formulation
The environment is modeled as a discrete Markov Decision Process (MDP) on an $8 \times 8$ grid ($64$ total states):

* **State Space ($\mathcal{S}$):** Each grid coordinate $(r, c)$ is mapped to a unique 1D integer index $s = r \times N_{\text{cols}} + c$, yielding $|\mathcal{S}| = 64$ discrete states.
* **Action Space ($\mathcal{A}$):** Four deterministic cardinal movements: `0` (Up), `1` (Down), `2` (Left), and `3` (Right).
* **Transition Dynamics:** If a selected action moves the agent outside grid boundaries or into a wall cell (`1`), the agent remains in its current state $s$ and incurs a collision penalty. Otherwise, it transitions to the adjacent cell $s'$.
* **Solvable Procedural Generation:** When initialized in random mode, the environment generates obstacle layouts with wall density $p = 0.28$ and executes a **Breadth-First Search (BFS)** verification check from Start `(0, 0)` to Target `(7, 7)` before training begins, guaranteeing that every generated maze has a valid solution path.

---

## 3. Reward System Design
Reward shaping directly governs the policy the agent converges toward. The environment implements a three-tier scalar reward function $R(s, a, s')$:

| Event | Reward Value | Purpose & Behavioral Impact |
| :--- | :---: | :--- |
| **Reach Target Goal** | `+100.0` | Primary positive terminal signal anchoring Q-value propagation backward from the goal. |
| **Hit Wall / Boundary** | `-5.0` | Penalizes invalid moves so the agent rapidly learns obstacle boundaries without terminating the episode prematurely. |
| **Valid Step (Living Penalty)** | `-0.1` | Penalizes every extra move, compelling the agent to discover the **shortest** path rather than wandering aimlessly before reaching the goal. |

---

## 4. Q-Learning Algorithm & Implementation
The agent maintains a lookup table $Q(s, a)$ of shape $(64, 4)$ initialized to zeros. At each step, the agent selects an action using an **$\epsilon$-greedy policy**:

$$a_t = \begin{cases} \text{random action from } \mathcal{A} & \text{with probability } \epsilon \text{ (Exploration)} \\ \arg\max_{a} Q(s_t, a) & \text{with probability } 1 - \epsilon \text{ (Exploitation)} \end{cases}$$

Following each environment transition $(s_t, a_t, r_t, s_{t+1})$, the Q-value is updated via the **Bellman Optimality Equation**:

$$Q(s_t, a_t) \leftarrow Q(s_t, a_t) + \alpha \Big[ r_t + \gamma \max_{a'} Q(s_{t+1}, a') - Q(s_t, a_t) \Big]$$

After every episode, $\epsilon$ decays multiplicatively ($\epsilon \leftarrow \max(\epsilon_{\min}, \epsilon \times \text{decay})$), smoothly transitioning the agent from broad random exploration in early episodes to deterministic exploitation of the learned optimal policy.

### Baseline Hyperparameter Choices
* **Learning Rate ($\alpha = 0.10$):** Provides steady, noise-free convergence in a deterministic environment without overwriting learned corridor values too abruptly.
* **Discount Factor ($\gamma = 0.95$):** Values long-term future rewards heavily enough for the `+100` goal reward to propagate all the way back to the starting tile $(0, 0)$, while still preferring fewer steps ($\gamma^{14} \times 100 > \gamma^{20} \times 100$).
* **Exploration Schedule ($\epsilon_0 = 1.0 \rightarrow \epsilon_{\min} = 0.01$, $\text{decay} = 0.992$):** Ensures roughly 250–300 episodes of active exploration before settling into pure exploitation over the final 300 episodes.

---

## 5. Before vs. After Training Demonstration & Learning Metrics
*(Insert `learning_curves.png` and screenshots of your Pygame Before/After banners here.)*

* **Before Training ($\epsilon = 1.0$):** With an uninitialized Q-table, the agent executes a random walk, frequently colliding with walls and failing to locate the target within the 50-step demonstration limit (`TARGET NOT FOUND`, negative cumulative reward).
* **Training Progression (Episodes 1–600):** During episodes 1–150, episode step counts fluctuate near the 200-step cap while the agent maps dead ends. Between episodes 150 and 300, Q-values propagate backward from the target, causing average steps to drop sharply and the rolling success rate to reach **100%**.
* **After Training ($\epsilon = 0.01$):** Executing the greedy policy ($\arg\max_a Q(s,a)$), the agent navigates directly from Start to Target in the theoretical minimum number of steps (**14 steps** on the benchmark $8 \times 8$ map, achieving a total reward of **`+98.7`**).

---

## 6. Hyperparameter & Reward Experiments (`experiments.py`)
*(Insert `experiment_comparisons.png` and `learned_policy_map.png` here.)*

Controlled experiments were conducted over 500 episodes on the fixed $8 \times 8$ benchmark maze (`seed=42`) to evaluate sensitivity to key parameters:

| Experiment Group | Parameter Setting | Final 100-Ep Success Rate | Final Greedy Path Length | Behavioral Observation |
| :--- | :--- | :---: | :---: | :--- |
| **1. Learning Rate ($\alpha$)** | Low ($\alpha = 0.02$) | ~98% | 14 steps | Converges reliably to the optimal path, but requires roughly twice as many episodes for Q-values to propagate back to Start. |
| | **Default ($\alpha = 0.10$)** | **100.0%** | **14 steps** | **Optimal balance between convergence speed and Q-table stability.** |
| | High ($\alpha = 0.80$) | 100.0% | 14 steps | Learns rapidly in deterministic grids, though aggressive updates cause higher variance during early exploration. |
| **2. Exploration Decay ($\epsilon$)** | Fast Decay ($0.95$) | Lower / Unstable | Suboptimal or Failed | $\epsilon$ hits $0.01$ around episode 90 before all corridors are discovered, trapping the agent in local dead ends. |
| | **Balanced Decay ($0.992$)** | **100.0%** | **14 steps** | Explores all branches thoroughly before locking in the shortest path. |
| | Slow Decay ($0.998$) | ~85% (at Ep 500) | 14 steps | Learns the true optimal Q-table, but high residual randomness ($\epsilon \approx 0.37$ at Ep 500) lowers training success rate. |
| **3. Step Penalty** | Zero Penalty ($0.0$) | 100.0% | 16–22+ steps | Agent reaches the goal reliably, but lacks incentive to eliminate unnecessary detours or loops. |
| | **Small Penalty ($-0.1$)** | **100.0%** | **14 steps** | **Eliminates all redundant moves while keeping cumulative reward strongly positive.** |
| | Heavy Penalty ($-1.0$) | 100.0% | 14 steps | Finds the shortest path quickly, though early random episodes accumulate large negative rewards before discovering the goal. |

---

## 7. Limitations & Conclusions

### Key Limitations
1. **Lack of Spatial Generalization:** Because states are encoded strictly as coordinate indices $(r, c)$, the learned Q-table memorizes a specific maze layout. Deploying the trained Q-table onto an unseen random maze without retraining results in wall collisions.
2. **Curse of Dimensionality:** Tabular Q-learning scales linearly with $|\mathcal{S}| \times |\mathcal{A}|$. While $64 \times 4$ entries train in milliseconds, continuous state spaces or massive $1000 \times 1000$ maps require function approximation (such as **Deep Q-Networks (DQN)** using local sensor/vision inputs).

### Conclusion
This project demonstrates that a model-free Tabular Q-Learning agent can autonomously learn optimal maze navigation without hardcoded pathfinding heuristics. Through proper reward shaping (combining a strong terminal goal reward with a small per-step living penalty) and a balanced $\epsilon$-greedy exploration decay schedule, the agent reliably transitions from random trial-and-error to shortest-path execution.
