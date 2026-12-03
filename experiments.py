import numpy as np
import matplotlib.pyplot as plt
from maze_env import MazeEnv
from train import QLearningAgent


def run_experiment(alpha=0.1, gamma=0.95, epsilon_decay=0.992,
                   step_penalty=-0.1, wall_penalty=-5.0, episodes=500):
    np.random.seed(42)
    env = MazeEnv(random_maze=False)
    agent = QLearningAgent(
        state_size=env.state_space_size,
        action_size=env.action_space_size,
        alpha=alpha,
        gamma=gamma,
        epsilon=1.0,
        epsilon_min=0.01,
        epsilon_decay=epsilon_decay
    )

    rewards_per_ep = []
    steps_per_ep = []
    successes = []

    for ep in range(episodes):
        state = env.reset()
        total_reward = 0.0
        reached = 0

        for step in range(1, 201):
            action = agent.choose_action(state, training=True)
            next_state, _, done = env.step(action)

            if done:
                reward = 100.0
                reached = 1
            elif next_state == state:
                reward = wall_penalty
            else:
                reward = step_penalty

            agent.learn(state, action, reward, next_state, done)
            state = next_state
            total_reward += reward

            if done:
                break

        agent.decay_epsilon()
        rewards_per_ep.append(total_reward)
        steps_per_ep.append(step)
        successes.append(reached)

    state = env.reset()
    eval_steps = 0
    for _ in range(100):
        action = agent.choose_action(state, training=False)
        state, _, done = env.step(action)
        eval_steps += 1
        if done:
            break
    else:
        eval_steps = -1

    return {
        "rewards": rewards_per_ep,
        "steps": steps_per_ep,
        "success_rate": np.mean(successes[-100:]) * 100,
        "final_eval_steps": eval_steps,
        "agent": agent,
        "env": env
    }


def moving_avg(data, w=25):
    return np.convolve(data, np.ones(w) / w, mode="valid")


def plot_policy_arrows(env, agent, filename="learned_policy_map.png"):
    arrows = {0: "↑", 1: "↓", 2: "←", 3: "→"}
    fig, ax = plt.subplots(figsize=(7, 7))

    color_grid = np.zeros((env.rows, env.cols, 3))
    for r in range(env.rows):
        for c in range(env.cols):
            val = env.grid[r, c]
            if val == 1:
                color_grid[r, c] = [0.95, 0.55, 0.66]
            elif val == 2:
                color_grid[r, c] = [0.54, 0.71, 0.98]
            elif val == 3:
                color_grid[r, c] = [0.65, 0.89, 0.63]
            else:
                color_grid[r, c] = [0.16, 0.16, 0.24]

    ax.imshow(color_grid)

    for r in range(env.rows):
        for c in range(env.cols):
            val = env.grid[r, c]
            if val == 1:
                ax.text(c, r, "WALL", ha="center", va="center", color="#181825", fontsize=9, fontweight="bold")
            elif val == 3:
                ax.text(c, r, "GOAL", ha="center", va="center", color="#181825", fontsize=10, fontweight="bold")
            else:
                state = r * env.cols + c
                best_action = int(np.argmax(agent.q_table[state]))
                max_q = np.max(agent.q_table[state])
                label = f"{arrows[best_action]}\n{max_q:.1f}"
                text_color = "#181825" if val == 2 else "#f9e2af"
                ax.text(c, r, label, ha="center", va="center", color=text_color, fontsize=10, fontweight="bold")

    ax.set_xticks(np.arange(-0.5, env.cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, env.rows, 1), minor=True)
    ax.grid(which="minor", color="#11111b", linestyle="-", linewidth=2)
    ax.tick_params(which="both", bottom=False, left=False, labelbottom=False, labelleft=False)
    ax.set_title("Learned Q-Table Policy & Max Q-Values", fontsize=13, fontweight="bold", pad=12)

    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    print(f"Saved policy arrow map to '{filename}'")
    plt.show()


def main():
    experiments = {
        "1. Learning Rate (α)": {
            "Low α = 0.02":        run_experiment(alpha=0.02),
            "Default α = 0.10":    run_experiment(alpha=0.10),
            "High α = 0.80":       run_experiment(alpha=0.80),
        },
        "2. Exploration Decay (ε)": {
            "Fast Decay (0.95)":      run_experiment(epsilon_decay=0.95),
            "Balanced Decay (0.992)": run_experiment(epsilon_decay=0.992),
            "Slow Decay (0.998)":     run_experiment(epsilon_decay=0.998),
        },
        "3. Step Penalty Structure": {
            "Zero Penalty (0.0)":     run_experiment(step_penalty=0.0),
            "Small Penalty (-0.1)":   run_experiment(step_penalty=-0.1),
            "Heavy Penalty (-1.0)":   run_experiment(step_penalty=-1.0),
        }
    }

    print("\n" + "=" * 78)
    print(f"{'Experiment Group':<26} | {'Setting':<25} | {'Success %':>9} | {'Final Steps':>11}")
    print("=" * 78)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Hyperparameter & Reward Structure Experiments (Steps per Episode)", fontsize=14, fontweight="bold")

    for idx, (group_name, runs) in enumerate(experiments.items()):
        ax = axes[idx]
        for label, res in runs.items():
            steps_eval = f"{res['final_eval_steps']} steps" if res["final_eval_steps"] != -1 else "FAILED"
            print(f"{group_name:<26} | {label:<25} | {res['success_rate']:8.1f}% | {steps_eval:>11}")

            smoothed = moving_avg(res["steps"], w=25)
            ax.plot(np.arange(25, len(res["steps"]) + 1), smoothed, linewidth=2, label=label)

        ax.set_title(group_name, fontweight="bold")
        ax.set_xlabel("Episode")
        if idx == 0:
            ax.set_ylabel("Steps Taken (25-Ep Moving Avg)")
        ax.legend(fontsize=8.5)
        ax.grid(True, linestyle="--", alpha=0.4)

    print("=" * 78 + "\n")
    plt.tight_layout()
    plt.savefig("experiment_comparisons.png", dpi=150)
    print("Saved experiment comparison plot to 'experiment_comparisons.png'")
    plt.show()

    baseline = experiments["1. Learning Rate (α)"]["Default α = 0.10"]
    plot_policy_arrows(baseline["env"], baseline["agent"])


if __name__ == "__main__":
    main()