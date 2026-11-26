"""lodfade 核心 API（初始未实现，仅标准库）。"""


class LodFade:
    def __init__(self, fade_start, fade_end):
        """构造"""
        raise NotImplementedError

    def weights(self, err):
        """两级权重"""
        raise NotImplementedError

    def blend(self, a, b, err):
        """混合"""
        raise NotImplementedError
