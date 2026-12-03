import numpy as np
import matplotlib.pyplot as plt
import time
from maze_env import MazeEnv


class QLearningAgent:
    def __init__(self, state_size, action_size, alpha=0.1, gamma=0.95,
                 epsilon=1.0, epsilon_min=0.01, epsilon_decay=0.992):
        self.state_size = state_size
        self.action_size = action_size
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        self.q_table = np.zeros((state_size, action_size))

    def choose_action(self, state, training=True):
        if training and np.random.random() < self.epsilon:
            return np.random.randint(0, self.action_size)
        return int(np.argmax(self.q_table[state]))

    def learn(self, state, action, reward, next_state, done):
        current_q = self.q_table[state, action]
        max_next_q = 0.0 if done else np.max(self.q_table[next_state])
        target_q = reward + self.gamma * max_next_q
        self.q_table[state, action] += self.alpha * (target_q - current_q)

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)


def run_demo(env, agent, title, max_steps=60, fps=8, training=False, q_table=None):
    state = env.reset()
    total_reward = 0.0

    for step in range(1, max_steps + 1):
        env.render(fps=fps, episode_label=f"{title} | Step {step}", q_table=q_table)
        action = agent.choose_action(state, training=training)
        next_state, reward, done = env.step(action)
        total_reward += reward
        state = next_state

        if done:
            banner = (
                "PATH TO TARGET FOUND!",
                f"Solved in {step} steps  |  Total Reward: {total_reward:.1f}"
            )
            env.render(fps=fps, episode_label=f"{title} | Solved!", status_banner=banner, q_table=q_table)
            time.sleep(2.5)
            return step, total_reward

    fail_banner = (
        "TARGET NOT FOUND",
        f"Ran out of moves after {max_steps} steps"
    )
    env.render(fps=fps, episode_label=f"{title} | Failed", status_banner=fail_banner, q_table=q_table)
    time.sleep(2.0)
    return max_steps, total_reward


def plot_learning_metrics(rewards, steps, successes, filename="learning_curves.png"):
    episodes = np.arange(1, len(rewards) + 1)
    window = 25

    def moving_avg(data, w):
        return np.convolve(data, np.ones(w) / w, mode="valid")

    fig, axes = plt.subplots(3, 1, figsize=(10, 11), sharex=True)
    fig.suptitle("Q-Learning Maze Runner — Training Metrics", fontsize=14, fontweight="bold")

    axes[0].plot(episodes, rewards, alpha=0.3, color="#89b4fa", label="Raw Reward")
    axes[0].plot(episodes[window - 1:], moving_avg(rewards, window), color="#1e66f5", linewidth=2, label=f"{window}-Ep Moving Avg")
    axes[0].set_ylabel("Total Reward")
    axes[0].set_title("Reward per Episode")
    axes[0].legend(loc="lower right")
    axes[0].grid(True, linestyle="--", alpha=0.4)

    axes[1].plot(episodes, steps, alpha=0.3, color="#f38ba8", label="Steps Taken")
    axes[1].plot(episodes[window - 1:], moving_avg(steps, window), color="#d20f39", linewidth=2, label=f"{window}-Ep Moving Avg")
    axes[1].set_ylabel("Steps")
    axes[1].set_title("Steps Taken per Episode (Lower = More Optimal Path)")
    axes[1].legend(loc="upper right")
    axes[1].grid(True, linestyle="--", alpha=0.4)

    rolling_success = moving_avg(successes, window) * 100
    axes[2].plot(episodes[window - 1:], rolling_success, color="#40a02b", linewidth=2.5, label=f"{window}-Ep Success Rate (%)")
    axes[2].set_ylabel("Success Rate (%)")
    axes[2].set_xlabel("Episode")
    axes[2].set_ylim(-5, 105)
    axes[2].set_title("Goal Reached Success Rate (%)")
    axes[2].legend(loc="lower right")
    axes[2].grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    print(f"Saved training visualization to '{filename}'")
    plt.show()


def main():
    env = MazeEnv(random_maze=True)
    agent = QLearningAgent(
        state_size=env.state_space_size,
        action_size=env.action_space_size,
        alpha=0.1,
        gamma=0.95,
        epsilon=1.0,
        epsilon_min=0.01,
        epsilon_decay=0.992
    )

    print("Running BEFORE training demo...")
    before_steps, before_reward = run_demo(
        env, agent, title="BEFORE Training (Untrained)", max_steps=50, fps=12, training=True
    )
    env.close()
    print(f"Before Training -> Steps: {before_steps}, Total Reward: {before_reward:.2f}\n")

    num_episodes = 600
    max_steps_per_episode = 200
    render_every = 25
    train_fps = 60

    reward_history = []
    steps_history = []
    success_history = []

    print(f"Training agent for {num_episodes} episodes...")
    for ep in range(1, num_episodes + 1):
        state = env.reset()
        total_reward = 0.0
        reached_goal = 0
        show_ep = (ep == 1) or (ep % render_every == 0)

        for step in range(1, max_steps_per_episode + 1):
            if show_ep:
                env.render(
                    fps=train_fps,
                    episode_label=f"Training Ep {ep}/{num_episodes} | ε={agent.epsilon:.2f} | Step {step}",
                    q_table=agent.q_table
                )

            action = agent.choose_action(state, training=True)
            next_state, reward, done = env.step(action)
            agent.learn(state, action, reward, next_state, done)

            state = next_state
            total_reward += reward

            if done:
                reached_goal = 1
                if show_ep:
                    env.render(
                        fps=train_fps,
                        episode_label=f"Ep {ep}/{num_episodes} | Goal Reached in {step} steps!",
                        q_table=agent.q_table
                    )
                break

        agent.decay_epsilon()
        reward_history.append(total_reward)
        steps_history.append(step)
        success_history.append(reached_goal)

        if ep % 100 == 0:
            avg_r = np.mean(reward_history[-50:])
            avg_s = np.mean(steps_history[-50:])
            print(f"Episode {ep:3d}/{num_episodes} | Epsilon: {agent.epsilon:.3f} | Avg Reward: {avg_r:6.2f} | Avg Steps: {avg_s:5.1f}")

    env.close()

    plot_learning_metrics(reward_history, steps_history, success_history)

    print("\nRunning AFTER training demo...")
    after_steps, after_reward = run_demo(
        env, agent, title="AFTER Training (Learned Policy)", max_steps=60, fps=6, training=False, q_table=agent.q_table
    )
    env.close()
    print(f"After Training  -> Steps: {after_steps}, Total Reward: {after_reward:.2f}")


if __name__ == "__main__":
    main()