"""imposter 核心 API（初始未实现，仅标准库）。"""


class Imposter:
    def __init__(self, angles, dist):
        """构造"""
        raise NotImplementedError

    def use_imposter(self, dist, angle):
        """是否用"""
        raise NotImplementedError

    def cell(self, angle):
        """视角格"""
        raise NotImplementedError
