"""audiobass 核心 API（初始未实现，仅标准库）。"""


class BassBoost:
    def __init__(self, rate, gain_db, cutoff):
        """构造"""
        raise NotImplementedError

    def process(self, samples):
        """处理"""
        raise NotImplementedError

    def response(self, f):
        """幅频响应"""
        raise NotImplementedError
