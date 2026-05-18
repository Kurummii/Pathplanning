from abc import ABC, abstractmethod


class PathPlanner(ABC):

    def __init__(self, env, config):
        self.env = env
        self.config = config

    @abstractmethod
    def plan(self, start, goal, robot_radius=None):
        """规划路径，返回路径点列表 [(x1,y1), (x2,y2), ...]"""
        pass

    @abstractmethod
    def get_name(self):
        """返回算法名称"""
        pass