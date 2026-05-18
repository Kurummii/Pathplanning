import heapq
import math
from .base import PathPlanner


class AStar(PathPlanner):
    """A*路径规划算法"""

    def __init__(self, env, config):
        super().__init__(env, config)
        self.resolution = 2.0
        self.heuristic_type = config.get("heuristic_type", "euclidean")
        self.allow_diagonal = config.get("allow_diagonal", True)

        self.nx = int(env.width / self.resolution) + 1
        self.ny = int(env.height / self.resolution) + 1

    def get_name(self):
        return "A* Algorithm"

    def _world_to_grid(self, x, y):
        return int(x / self.resolution), int(y / self.resolution)

    def _grid_to_world(self, x_grid, y_grid):
        return x_grid * self.resolution, y_grid * self.resolution

    def _is_collision(self, x_grid, y_grid, robot_radius):
        x_world, y_world = self._grid_to_world(x_grid, y_grid)
        return self.env.is_collision(x_world, y_world, robot_radius)

    def _heuristic(self, x1, y1, x2, y2):
        if self.heuristic_type == "manhattan":
            return abs(x1 - x2) + abs(y1 - y2)
        elif self.heuristic_type == "euclidean":
            return math.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)
        else:
            return abs(x1 - x2) + abs(y1 - y2)

    def plan(self, start, goal, robot_radius=None):
        if robot_radius is None:
            robot_radius = self.env.robot_radius

        s_x, s_y = self._world_to_grid(start[0], start[1])
        g_x, g_y = self._world_to_grid(goal[0], goal[1])

        if self.allow_diagonal:
            directions = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
            step_cost = [self.resolution] * 4 + [self.resolution * 1.414] * 4
        else:
            directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]
            step_cost = [self.resolution] * 4

        open_set = []
        heapq.heappush(open_set, (0, 0, s_x, s_y))

        came_from = {}
        g_cost = {(s_x, s_y): 0}

        while open_set:
            f, g, x, y = heapq.heappop(open_set)

            if (x, y) == (g_x, g_y):
                path = []
                cx, cy = x, y
                while (cx, cy) in came_from:
                    path.append(self._grid_to_world(cx, cy))
                    cx, cy = came_from[(cx, cy)]
                path.append(self._grid_to_world(s_x, s_y))
                path.reverse()
                return path

            for i, (dx, dy) in enumerate(directions):
                nx, ny = x + dx, y + dy
                if nx < 0 or nx >= self.nx or ny < 0 or ny >= self.ny:
                    continue
                if self._is_collision(nx, ny, robot_radius):
                    continue

                new_g = g + step_cost[i]
                if (nx, ny) not in g_cost or new_g < g_cost[(nx, ny)]:
                    g_cost[(nx, ny)] = new_g
                    h = self._heuristic(nx, ny, g_x, g_y) * self.resolution
                    f = new_g + h
                    heapq.heappush(open_set, (f, new_g, nx, ny))
                    came_from[(nx, ny)] = (x, y)

        return []