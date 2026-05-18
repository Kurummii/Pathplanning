import random
import math
from .base import PathPlanner


class RRT(PathPlanner):
    """RRT路径规划算法"""

    def __init__(self, env, config):
        super().__init__(env, config)
        self.max_iterations = config.get("max_iterations", 5000)
        self.step_size = config.get("step_size", 5.0)
        self.goal_sample_rate = config.get("goal_sample_rate", 0.1)

    def get_name(self):
        return "RRT Algorithm"

    def _distance(self, p1, p2):
        return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)

    def _steer(self, from_node, to_node, step_size):
        dist = self._distance(from_node, to_node)
        if dist < step_size:
            return to_node
        ratio = step_size / dist
        x = from_node[0] + (to_node[0] - from_node[0]) * ratio
        y = from_node[1] + (to_node[1] - from_node[1]) * ratio
        return (x, y)

    def _is_collision_free(self, p1, p2, robot_radius):
        steps = int(self._distance(p1, p2) / 1.0) + 1
        for i in range(steps + 1):
            t = i / steps
            x = p1[0] + (p2[0] - p1[0]) * t
            y = p1[1] + (p2[1] - p1[1]) * t
            if self.env.is_collision(x, y, robot_radius):
                return False
        return True

    def plan(self, start, goal, robot_radius=None):
        if robot_radius is None:
            robot_radius = self.env.robot_radius

        nodes = [start]
        parents = [-1]

        for i in range(self.max_iterations):
            # 以一定概率采样终点
            if random.random() < self.goal_sample_rate:
                rand_point = goal
            else:
                rand_point = (random.uniform(0, self.env.width),
                              random.uniform(0, self.env.height))

            # 找最近节点
            nearest_idx = min(range(len(nodes)),
                              key=lambda idx: self._distance(nodes[idx], rand_point))
            nearest = nodes[nearest_idx]

            # 向采样点扩展
            new_node = self._steer(nearest, rand_point, self.step_size)

            # 碰撞检测
            if self._is_collision_free(nearest, new_node, robot_radius):
                nodes.append(new_node)
                parents.append(nearest_idx)

                # 检查是否到达终点
                if self._distance(new_node, goal) < self.step_size:
                    # 构建路径
                    path = [goal]
                    idx = len(nodes) - 1
                    while idx >= 0:
                        path.append(nodes[idx])
                        idx = parents[idx]
                    path.reverse()
                    return path

        return []