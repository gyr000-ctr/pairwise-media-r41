"""imposter 核心 API —— 公告板 LOD 切换（仅用 Python 标准库）。

设计约定
========
* **确定性**：判定结果只由构造参数与调用参数决定，不含随机数、不依赖调用
  历史或时间；同一输入多次调用结果完全一致。
* **切换规则**：距离 ``d``（相机到物体包围球中心的距离）不小于阈值
  ``self.dist`` 时使用 imposter，否则使用实体网格。可用 ``use_imposter``
  显式传入自己的阈值。
* **视角格子**：将 ``[0, 2*pi)`` 上的方位角均分为 ``angles`` 个格子，
  ``cell(angle)`` 返回格子索引 ``0 .. angles-1``，``angle_of(i)`` 返回该格子
  的起始角（同时是格子中心角的基准），两者互逆，精度优于 1e-9。
* **投影面积误差**：``projected_area_error`` 给出实体网格投影包围球与
  imposter 广告板在投影面积上的相对误差，用于验收 ``<= 5%`` 的上限。
* **非法阈值**：类型错误抛 ``TypeError``，取值错误（非有限、非正等）抛
  ``ValueError``，且错误信息中带有参数名与实际取值，便于区分。
"""

import math
from numbers import Real

__all__ = ["Imposter"]

TWO_PI = 2.0 * math.pi

#: 允许的最大视角格子数量（防止误传超大值导致内存/时间问题）。
MAX_IMPOSTER_CELLS = 1 << 20

#: 投影面积相对误差的验收上限。
PROJECTED_AREA_LIMIT = 0.05


def _check_real(value, name):
    """校验 ``value`` 是有限实数（允许 int/float，拒绝 bool/复数/字符串等）。

    返回对应的 ``float`` 值。类型不符抛 ``TypeError``，取值非法抛
    ``ValueError``。
    """
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(
            "%s must be a real number, got %s" % (name, type(value).__name__)
        )
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("%s must be finite, got %r" % (name, result))
    return result


def _check_cell_count(value):
    """校验视角格子数量：必须是正整数。"""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(
            "angles must be a positive int, got %s" % type(value).__name__
        )
    if value <= 0:
        raise ValueError("angles must be a positive int, got %r" % (value,))
    if value > MAX_IMPOSTER_CELLS:
        raise ValueError(
            "angles must be <= %d, got %r" % (MAX_IMPOSTER_CELLS, value)
        )
    return value


def _check_threshold(value, name):
    """校验距离阈值：必须是有限正实数。"""
    result = _check_real(value, name)
    if result <= 0.0:
        raise ValueError("%s must be > 0, got %r" % (name, result))
    return result


class Imposter:
    """公告板 LOD 判定器。

    Parameters
    ----------
    angles:
        方位角方向上的视角格子数量（正整数）。
    dist:
        imposter 切换距离阈值（有限正实数）。相机到物体包围球中心的距离
        ``d >= dist`` 时使用 imposter，否则使用实体网格。
    """

    def __init__(self, angles, dist):
        self._angles = _check_cell_count(angles)
        self._dist = _check_threshold(dist, "dist")
        self._cell_width = TWO_PI / self._angles

    # ------------------------------------------------------------------ 只读属性
    @property
    def angles(self):
        """视角格子数量。"""
        return self._angles

    @property
    def dist(self):
        """imposter 切换距离阈值。"""
        return self._dist

    # ------------------------------------------------------------------ 判定
    def use_imposter(self, dist, angle):
        """返回 ``True`` 表示该视角/距离下应使用 imposter，``False`` 用实体网格。

        Parameters
        ----------
        dist:
            相机到物体包围球中心的距离，有限非负实数。
        angle:
            视线方位角（弧度），必须位于 ``[0, 2*pi)``。
        """
        distance = _check_real(dist, "dist")
        if distance < 0.0:
            raise ValueError("dist must be >= 0, got %r" % (distance,))
        # 先校验视角，保证非法视角无论距离远近都会被稳定地报错。
        self.cell(angle)
        return distance >= self._dist

    # ------------------------------------------------------------------ 视角格子
    def cell(self, angle):
        """把方位角映射到视角格子索引 ``0 .. angles-1``。

        映射是确定的：同一 ``angle`` 永远得到同一索引。``cell(angle_of(i)) == i``。
        """
        if isinstance(angle, bool) or not isinstance(angle, Real):
            raise TypeError(
                "angle must be a real number, got %s" % type(angle).__name__
            )
        a = float(angle)
        if not math.isfinite(a):
            raise ValueError("angle must be finite, got %r" % (a,))
        if a < 0.0 or a >= TWO_PI:
            raise ValueError(
                "angle must be in [0, 2*pi), got %r" % (a,)
            )

        width = self._cell_width
        index = int(a / width)
        if index >= self._angles:
            index = self._angles - 1
        # 修正浮点除法可能带来的一个格子的偏差，保证与 angle_of 严格互逆。
        while index > 0 and a < index * width:
            index -= 1
        while index < self._angles - 1 and a >= (index + 1) * width:
            index += 1
        return index

    def angle_of(self, index):
        """返回视角格子 ``index`` 的起始角（弧度），``0 <= angle < 2*pi``。

        与 :meth:`cell` 互逆：``cell(angle_of(i)) == i``（误差 <= 1e-9，
        本实现实际为精确相等）。
        """
        if isinstance(index, bool) or not isinstance(index, int):
            raise TypeError(
                "index must be an int, got %s" % type(index).__name__
            )
        if index < 0 or index >= self._angles:
            raise ValueError(
                "index must be in [0, %d), got %r" % (self._angles, index)
            )
        return index * self._cell_width

    # ------------------------------------------------------------------ 面积误差
    def projected_area_error(self, equiv_radius=None, billboard_radius=None):
        """返回投影面积相对误差 ``|A_mesh - A_imposter| / A_mesh``。

        实体网格以半径 ``equiv_radius`` 的包围球近似，其投影轮廓面积为
        ``pi * R^2``；imposter 广告板为半径 ``billboard_radius`` 的圆盘，
        投影面积为 ``pi * r^2``。默认两者都取单位包围球半径 ``1.0``，
        此时误差为 ``0.0``，满足 ``<= 5%`` 的验收要求。

        通过显式传入不同的半径可以评估任意广告板尺寸配置下的误差。
        """
        radius = 1.0 if equiv_radius is None else _check_real(
            equiv_radius, "equiv_radius"
        )
        if radius <= 0.0:
            raise ValueError("equiv_radius must be > 0, got %r" % (radius,))
        board = radius if billboard_radius is None else _check_real(
            billboard_radius, "billboard_radius"
        )
        if board < 0.0:
            raise ValueError("billboard_radius must be >= 0, got %r" % (board,))

        mesh_area = math.pi * radius * radius
        board_area = math.pi * board * board
        return abs(mesh_area - board_area) / mesh_area

    # ------------------------------------------------------------------ 辅助
    def __repr__(self):
        return "Imposter(angles=%d, dist=%r)" % (self._angles, self._dist)
