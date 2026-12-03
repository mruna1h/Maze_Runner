import numpy as np
import pygame
import sys
from collections import deque

def generate_solvable_maze(rows=8, cols=8, wall_prob=0.28):
    while True:
        grid = (np.random.random((rows, cols)) < wall_prob).astype(int)
        grid[0, 0] = 2
        grid[rows - 1, cols - 1] = 3

        queue = deque([(0, 0)])
        visited = {(0, 0)}
        while queue:
            r, c = queue.popleft()
            if (r, c) == (rows - 1, cols - 1):
                return grid

            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols and grid[nr, nc] != 1 and (nr, nc) not in visited:
                    visited.add((nr, nc))
                    queue.append((nr, nc))


class MazeEnv:
    def __init__(self, cell_size=65, random_maze=True, rows=8, cols=8):
        if random_maze:
            self.grid = generate_solvable_maze(rows=rows, cols=cols, wall_prob=0.28)
        else:
            self.grid = np.array([
                [2, 0, 0, 1, 0, 0, 0, 0],
                [1, 1, 0, 1, 0, 1, 1, 0],
                [0, 0, 0, 0, 0, 1, 0, 0],
                [0, 1, 1, 1, 0, 1, 0, 1],
                [0, 0, 0, 1, 0, 0, 0, 0],
                [1, 1, 0, 1, 1, 1, 1, 0],
                [0, 0, 0, 0, 0, 0, 1, 0],
                [0, 1, 1, 1, 1, 0, 0, 3]
            ])

        self.rows, self.cols = self.grid.shape
        self.cell_size = cell_size
        self.width = self.cols * cell_size
        self.height = self.rows * cell_size

        self.start_pos = tuple(np.argwhere(self.grid == 2)[0])
        self.target_pos = tuple(np.argwhere(self.grid == 3)[0])
        self.agent_pos = self.start_pos
        self.path_history = [self.start_pos]

        self.action_space_size = 4
        self.state_space_size = self.rows * self.cols

        self.COLORS = {
            "bg": (24, 24, 37),
            "path": (40, 42, 62),
            "wall": (243, 139, 168),
            "start": (137, 180, 250),
            "target": (166, 227, 161),
            "agent": (249, 226, 175),
            "trail": (137, 180, 250, 90)
        }

        self.screen = None
        self.clock = None

    def _pos_to_state(self, pos):
        return pos[0] * self.cols + pos[1]

    def reset(self):
        self.agent_pos = self.start_pos
        self.path_history = [self.start_pos]
        return self._pos_to_state(self.agent_pos)

    def step(self, action):
        r, c = self.agent_pos
        moves = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1)}
        dr, dc = moves[action]
        nr, nc = r + dr, c + dc

        out_of_bounds = nr < 0 or nr >= self.rows or nc < 0 or nc >= self.cols
        hit_wall = not out_of_bounds and self.grid[nr, nc] == 1

        if out_of_bounds or hit_wall:
            reward = -5.0
            done = False
        else:
            self.agent_pos = (nr, nc)
            self.path_history.append(self.agent_pos)
            if self.agent_pos == self.target_pos:
                reward = 100.0
                done = True
            else:
                reward = -0.1
                done = False

        return self._pos_to_state(self.agent_pos), reward, done

    def render(self, fps=10, episode_label="Preview Mode", status_banner=None, q_table=None):
        if self.screen is None:
            pygame.init()
            self.screen = pygame.display.set_mode((self.width, self.height))
            self.clock = pygame.time.Clock()

        pygame.display.set_caption(f"Maze Runner RL - {episode_label}")

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.close()
                sys.exit()

        self.screen.fill(self.COLORS["bg"])
        pad = 4

        for r in range(self.rows):
            for c in range(self.cols):
                rect = pygame.Rect(
                    c * self.cell_size + pad,
                    r * self.cell_size + pad,
                    self.cell_size - 2 * pad,
                    self.cell_size - 2 * pad
                )
                cell_val = self.grid[r, c]
                color = self.COLORS["wall"] if cell_val == 1 else self.COLORS["path"]
                pygame.draw.rect(self.screen, color, rect, border_radius=10)

        if q_table is not None:
            arrow_font = pygame.font.SysFont("segoeuisymbol", 18, bold=True)
            arrows = {0: "↑", 1: "↓", 2: "←", 3: "→"}
            for r in range(self.rows):
                for c in range(self.cols):
                    if self.grid[r, c] in (0, 2):
                        state = r * self.cols + c
                        if np.any(q_table[state] != 0):
                            best_act = int(np.argmax(q_table[state]))
                            arrow_surf = arrow_font.render(arrows[best_act], True, (147, 153, 178))
                            center = (c * self.cell_size + self.cell_size // 2,
                                      r * self.cell_size + self.cell_size // 2)
                            self.screen.blit(arrow_surf, arrow_surf.get_rect(center=center))

        sr, sc = self.start_pos
        start_rect = pygame.Rect(
            sc * self.cell_size + 12,
            sr * self.cell_size + 12,
            self.cell_size - 24,
            self.cell_size - 24
        )
        pygame.draw.rect(self.screen, self.COLORS["start"], start_rect, width=3, border_radius=8)

        tr, tc = self.target_pos
        target_center = (
            tc * self.cell_size + self.cell_size // 2,
            tr * self.cell_size + self.cell_size // 2
        )
        pygame.draw.circle(self.screen, self.COLORS["target"], target_center, self.cell_size // 3)

        if len(self.path_history) > 1:
            points = [
                (c * self.cell_size + self.cell_size // 2, r * self.cell_size + self.cell_size // 2)
                for (r, c) in self.path_history
            ]
            pygame.draw.lines(self.screen, self.COLORS["start"], False, points, width=4)

        ar, ac = self.agent_pos
        agent_center = (
            ac * self.cell_size + self.cell_size // 2,
            ar * self.cell_size + self.cell_size // 2
        )
        pygame.draw.circle(self.screen, self.COLORS["agent"], agent_center, self.cell_size // 3 - 2)
        pygame.draw.circle(self.screen, self.COLORS["bg"], agent_center, 6)

        if status_banner:
            overlay = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
            overlay.fill((17, 17, 27, 165))
            self.screen.blit(overlay, (0, 0))

            box_w, box_h = int(self.width * 0.82), 110
            box_rect = pygame.Rect(
                (self.width - box_w) // 2,
                (self.height - box_h) // 2,
                box_w,
                box_h
            )

            pygame.draw.rect(self.screen, (30, 30, 46), box_rect, border_radius=14)
            pygame.draw.rect(self.screen, self.COLORS["target"], box_rect, width=3, border_radius=14)

            title_font = pygame.font.SysFont("arial", 24, bold=True)
            sub_font = pygame.font.SysFont("arial", 16)

            title_surf = title_font.render(status_banner[0], True, self.COLORS["target"])
            sub_surf = sub_font.render(status_banner[1], True, (205, 214, 244))

            self.screen.blit(title_surf, title_surf.get_rect(center=(self.width // 2, self.height // 2 - 16)))
            self.screen.blit(sub_surf, sub_surf.get_rect(center=(self.width // 2, self.height // 2 + 20)))

        pygame.display.flip()
        self.clock.tick(fps)

    def close(self):
        if self.screen is not None:
            pygame.quit()
            self.screen = None

if __name__ == "__main__":
    import time

    env = MazeEnv()
    state = env.reset()
    total_reward = 0.0
    reached = False

    for step in range(1, 201):
        env.render(fps=12, episode_label=f"Untrained Random Agent | Step {step}")
        random_action = np.random.randint(0, 4)
        next_state, reward, done = env.step(random_action)
        total_reward += reward

        if done:
            reached = True
            banner = (
                "PATH TO TARGET FOUND!",
                f"Solved in {step} steps  |  Total Reward: {total_reward:.1f}"
            )
            env.render(fps=12, episode_label="Solved!", status_banner=banner)
            time.sleep(2.5)
            break

    if not reached:
        fail_banner = (
            "TARGET NOT FOUND",
            f"Random agent ran out of moves after {step} steps"
        )
        env.render(fps=12, episode_label="Failed", status_banner=fail_banner)
        time.sleep(2.0)

    env.close()