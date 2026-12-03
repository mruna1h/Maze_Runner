# Maze Runner — Tabular Q-Learning Reinforcement Learning Agent

An autonomous Reinforcement Learning (RL) agent built from scratch in Python using **Tabular Q-Learning** to navigate a 2D grid maze, avoid walls, and discover the shortest path to a target solely through trial-and-error interaction.

## Features
- **Custom GridWorld Environment (`maze_env.py`):** Supports both procedurally generated solvable mazes (verified via Breadth-First Search) and fixed benchmark maps.
- **Tabular Q-Learning (`train.py`):** Implements the Bellman optimality update equation with an $\epsilon$-greedy exploration strategy and exponential decay.
- **Real-Time Pygame Visualization:** Displays the agent's live trajectory trail, dynamically updating Q-table directional policy arrows (`↑ ↓ ← →`), and episode completion status banners.
- **Training Analytics & Experiments (`experiments.py`):** Generates Matplotlib learning curves (rewards, step efficiency, rolling success rate) and evaluates sensitivity to learning rate ($\alpha$), exploration decay ($\epsilon$), and reward shaping.

## Project Structure
- `maze_env.py` — 2D grid environment, BFS solvable maze generator, and Pygame visualizer.
- `train.py` — Q-Learning agent implementation, Before/After training demos, live training visualization, and Matplotlib metric plots.
- `experiments.py` — Controlled hyperparameter and reward structure experiments plus Q-value policy heatmap generation.
- `requirements.txt` — Required Python libraries.

## Installation

1. **Clone or download the repository:**
   ```bash
   cd maze-runner-qlearning
