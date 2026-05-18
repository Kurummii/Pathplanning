import numpy as np
import math


class Obstacle:
    def __init__(self, x, y, radius):
        self.x = x
        self.y = y
        self.radius = radius


class Environment:
    def __init__(self, config):
        self.width = config["width"]
        self.height = config["height"]
        self.robot_radius = config.get("robot_radius", 2.0)
        self.obstacles = []

        for obs_cfg in config.get("obstacles", []):
            self.obstacles.append(Obstacle(obs_cfg["x"], obs_cfg["y"], obs_cfg["radius"]))

    def is_collision(self, x, y, robot_radius=None):
        if robot_radius is None:
            robot_radius = self.robot_radius

        # 边界碰撞
        if x < robot_radius or x > self.width - robot_radius:
            return True
        if y < robot_radius or y > self.height - robot_radius:
            return True

        # 障碍物碰撞
        for obs in self.obstacles:
            dist = math.sqrt((x - obs.x) ** 2 + (y - obs.y) ** 2)
            if dist < robot_radius + obs.radius:
                return True
        return False

    def is_collision_segment(self, p1, p2, robot_radius=None):
        """检测线段是否碰撞"""
        if robot_radius is None:
            robot_radius = self.robot_radius

        steps = int(math.dist(p1, p2) / 1.0) + 1
        for i in range(steps + 1):
            t = i / steps
            x = p1[0] + (p2[0] - p1[0]) * t
            y = p1[1] + (p2[1] - p1[1]) * t
            if self.is_collision(x, y, robot_radius):
                return True
        return False