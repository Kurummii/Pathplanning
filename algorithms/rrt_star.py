import random
import math
from .base import PathPlanner


class RRTStar(PathPlanner):
    """RRT*路径规划算法（渐进最优）"""

    def __init__(self, env, config):
        super().__init__(env, config)
        self.max_iterations = config.get("max_iterations", 3000)
        self.step_size = config.get("step_size", 5.0)
        self.goal_sample_rate = config.get("goal_sample_rate", 0.1)
        self.rewire_radius = config.get("rewire_radius", 10.0)

    def get_name(self):
        return "RRT* Algorithm"

    def _distance(self, p1, p2):
        return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)

    def _steer(self, from_node, to_node):
        dist = self._distance(from_node, to_node)
        if dist < self.step_size:
            return to_node
        ratio = self.step_size / dist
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

    def _near_nodes(self, nodes, new_node):
        """找到新节点附近的节点"""
        near = []
        for i, node in enumerate(nodes):
            if self._distance(node, new_node) < self.rewire_radius:
                near.append(i)
        return near

    def plan(self, start, goal, robot_radius=None):
        if robot_radius is None:
            robot_radius = self.env.robot_radius

        nodes = [start]
        parents = [-1]
        costs = [0.0]

        for i in range(self.max_iterations):
            # 采样
            if random.random() < self.goal_sample_rate:
                rand_point = goal
            else:
                rand_point = (random.uniform(0, self.env.width),
                              random.uniform(0, self.env.height))

            # 找最近节点
            nearest_idx = min(range(len(nodes)),
                              key=lambda idx: self._distance(nodes[idx], rand_point))
            nearest = nodes[nearest_idx]

            # 扩展新节点
            new_node = self._steer(nearest, rand_point)

            if not self._is_collision_free(nearest, new_node, robot_radius):
                continue

            # 找到新节点的最佳父节点
            min_cost = costs[nearest_idx] + self._distance(nearest, new_node)
            best_parent = nearest_idx

            near_idxs = self._near_nodes(nodes, new_node)
            for idx in near_idxs:
                if self._is_collision_free(nodes[idx], new_node, robot_radius):
                    new_cost = costs[idx] + self._distance(nodes[idx], new_node)
                    if new_cost < min_cost:
                        min_cost = new_cost
                        best_parent = idx

            nodes.append(new_node)
            parents.append(best_parent)
            costs.append(min_cost)

            # 重布线
            new_idx = len(nodes) - 1
            for idx in near_idxs:
                if idx == best_parent:
                    continue
                if self._is_collision_free(new_node, nodes[idx], robot_radius):
                    new_cost = costs[new_idx] + self._distance(new_node, nodes[idx])
                    if new_cost < costs[idx]:
                        costs[idx] = new_cost
                        parents[idx] = new_idx

            # 检查到达终点
            if self._distance(new_node, goal) < self.step_size:
                if self._is_collision_free(new_node, goal, robot_radius):
                    nodes.append(goal)
                    parents.append(new_idx)

                    # 构建路径
                    path = [goal]
                    idx = len(nodes) - 1
                    while idx >= 0:
                        path.append(nodes[idx])
                        idx = parents[idx]
                    path.reverse()
                    return path

        return []