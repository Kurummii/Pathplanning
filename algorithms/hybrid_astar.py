import heapq
import math
import numpy as np
from .base import PathPlanner


class HybridAStar(PathPlanner):
    """Hybrid A*路径规划算法（考虑运动学约束）"""

    def __init__(self, env, config):
        super().__init__(env, config)
        self.angle_bins = config.get("angle_bins", 72)  # 角度离散化数量
        self.step_size = config.get("step_size", 3.0)
        self.backward_cost = config.get("backward_cost", 2.0)  # 倒车代价

        # 运动学参数（简单车辆模型）
        self.min_turn_radius = 5.0  # 最小转弯半径
        self.wheelbase = 4.0  # 轴距

    def get_name(self):
        return "Hybrid A* Algorithm"

    def _discretize_angle(self, theta):
        """离散化角度"""
        bin_size = 2 * math.pi / self.angle_bins
        return int((theta + math.pi) / bin_size) % self.angle_bins

    def _kinematic_step(self, x, y, theta, steering, forward=True):
        """运动学步进"""
        direction = 1.0 if forward else -1.0
        delta = steering
        beta = math.atan2(self.wheelbase * math.tan(delta), self.wheelbase) if delta != 0 else 0

        x += self.step_size * direction * math.cos(theta + beta)
        y += self.step_size * direction * math.sin(theta + beta)
        theta += self.step_size * direction * math.tan(delta) / self.wheelbase

        return x, y, theta

    def _heuristic(self, x, y, goal, gx, gy):
        """欧几里得距离启发式"""
        return math.sqrt((x - gx) ** 2 + (y - gy) ** 2)

    def _is_collision(self, x, y, robot_radius):
        """碰撞检测（添加缓冲）"""
        return self.env.is_collision(x, y, robot_radius + 0.5)

    def plan(self, start, goal, robot_radius=None):
        if robot_radius is None:
            robot_radius = self.env.robot_radius

        sx, sy = start
        gx, gy = goal

        # 状态空间 (x, y, theta_discrete)
        # 使用字典存储
        came_from = {}
        g_cost = {}

        # 起始角度设为0（朝右）
        start_theta = 0
        start_theta_bin = self._discretize_angle(start_theta)

        start_state = (sx, sy, start_theta_bin)
        g_cost[start_state] = 0

        # 优先队列 (f, x, y, theta, theta_bin)
        open_set = []
        h = self._heuristic(sx, sy, goal, gx, gy)
        heapq.heappush(open_set, (h, sx, sy, start_theta, start_theta_bin))

        # 控制输入：转向角（-0.5到0.5 rad，约-30到30度）
        steering_angles = [-0.5, -0.3, -0.1, 0, 0.1, 0.3, 0.5]

        # 记录找到的路径点
        final_state = None
        iterations = 0
        max_iterations = 10000

        while open_set and iterations < max_iterations:
            iterations += 1
            f, x, y, theta, theta_bin = heapq.heappop(open_set)

            state = (x, y, theta_bin)

            # 检查到达终点
            if math.sqrt((x - gx) ** 2 + (y - gy) ** 2) < self.step_size:
                final_state = state
                break

            # 扩展前向和后向运动
            for forward in [True, False]:
                cost_mult = 1.0 if forward else self.backward_cost

                for steering in steering_angles:
                    # 运动学步进
                    nx, ny, ntheta = self._kinematic_step(x, y, theta, steering, forward)

                    # 边界检查
                    if nx < 0 or nx > self.env.width or ny < 0 or ny > self.env.height:
                        continue

                    # 碰撞检测
                    if self._is_collision(nx, ny, robot_radius):
                        continue

                    ntheta_bin = self._discretize_angle(ntheta)
                    new_state = (nx, ny, ntheta_bin)

                    # 计算代价
                    step_cost = self.step_size * cost_mult + abs(steering) * 0.1
                    new_g = g_cost[state] + step_cost

                    if new_state not in g_cost or new_g < g_cost[new_state]:
                        g_cost[new_state] = new_g
                        h = self._heuristic(nx, ny, goal, gx, gy)
                        f = new_g + h
                        heapq.heappush(open_set, (f, nx, ny, ntheta, ntheta_bin))
                        came_from[new_state] = (x, y, theta_bin, steering, forward)

        # 回溯路径
        if final_state is None:
            return []

        path = [(gx, gy)]
        state = final_state

        while state in came_from:
            x, y, theta_bin = state
            path.append((x, y))
            state = came_from[state][:3]  # 获取父状态

        path.append((sx, sy))
        path.reverse()

        # 平滑路径（简单平均滤波）
        if len(path) > 3:
            smoothed = [path[0]]
            for i in range(1, len(path) - 1):
                avg_x = (path[i - 1][0] + path[i][0] + path[i + 1][0]) / 3
                avg_y = (path[i - 1][1] + path[i][1] + path[i + 1][1]) / 3
                smoothed.append((avg_x, avg_y))
            smoothed.append(path[-1])
            return smoothed

        return path