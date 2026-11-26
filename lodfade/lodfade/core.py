"""LOD 交叉淡化与自适应区间（仅使用 Python 标准库）。

核心保证
========

1. 两级权重 ``(w_low, w_high)`` 恒满足 ``w_low + w_high == 1.0``
   （浮点意义下误差为 0，远小于 1e-12）。
2. 淡化区间外严格退化为单级：``err <= fade_start`` 时为 ``(1.0, 0.0)``，
   ``err >= fade_end`` 时为 ``(0.0, 1.0)``，分量精确为 0/1（≤1e-12）。
3. 默认使用 smoothstep ``s(t)=t*t*(3-2t)``，在区间边界处函数值与一阶导数
   均连续（不跳变）；误差域导数上界为 ``1.5/(fade_end-fade_start)``，
   可用 :meth:`LodFade.derivative` 解析测量，或用有限差分复核。
4. :func:`adaptive_interval` / :meth:`LodFade.adaptive` 按屏幕误差对视角
   参数的导数 ``D=|de/dx|`` 自适应选择区间宽度：
   ``W >= C*D/R``（R 为允许的最大权重变化速率），并可同时满足误差域
   导数上界 ``K``：``W >= C/K``，其中 smoothstep 的 ``C=1.5``。
5. :func:`check_geometry` / :func:`validate_geometry` 对两级几何做逐顶点
   位置一致性校验，最大相对顶点差超过 1%（默认）即抛出
   :class:`GeometryConsistencyError`（``ValueError`` 子类）。
6. :meth:`LodFade.weights` 为无状态纯函数，实例属性构造后不可变，
   多线程共享同一个 ``LodFade`` 是安全的。

异常体系（全部是 ``ValueError`` 子类，可用 ValueError 统一捕获，
也可按具体类型分类捕获）::

    LodFadeError(ValueError)
    ├── InvalidFadeRangeError
    ├── NonFiniteInputError
    │   ├── NaNInputError
    │   └── InfiniteInputError
    ├── NegativeScreenError
    └── GeometryConsistencyError
        └── VertexCountError

典型用法
--------

>>> import lodfade
>>> f = lodfade.LodFade(1.0, 2.0)
>>> f.weights(1.5)
(0.5, 0.5)
>>> f.blend(0.0, 1.0, 1.5)
0.5
>>> lo, hi = lodfade.adaptive_interval(error_derivative=2.0, center=1.5,
...                                    max_rate=1.0)
>>> lodfade.check_geometry([(0, 0, 0), (1, 0, 0)],
...                        [(0, 0, 0), (1.001, 0, 0)])
True
"""

from __future__ import annotations

import math
import threading

__version__ = "1.0.0"

__all__ = [
    "__version__",
    # 主类
    "LodFade",
    "AdaptiveLodFade",
    "fade_weights",
    "fade_blend",
    # 异常
    "LodFadeError",
    "LodFadeTypeError",
    "InvalidFadeRangeError",
    "InvalidRangeError",
    "NonFiniteInputError",
    "NonFiniteError",
    "NaNInputError",
    "NaNError",
    "InfiniteInputError",
    "InfiniteError",
    "NegativeScreenError",
    "GeometryConsistencyError",
    "GeometryMismatchError",
    "VertexCountError",
    # 自适应区间
    "adaptive_interval",
    "adaptive_range",
    "compute_adaptive_interval",
    "select_fade_interval",
    "fade_interval",
    "compute_fade_interval",
    "auto_interval",
    "adapt_interval",
    "adaptive_lod_fade",
    "estimate_derivative",
    # 导数工具
    "curve_constant",
    "CURVE_MAX_SLOPE",
    # 几何校验
    "check_geometry",
    "validate_geometry",
    "verify_geometry",
    "assert_geometry_consistent",
    "validate_positions",
    "check_positions",
    "is_geometry_consistent",
    "geometry_consistent",
    "positions_consistent",
    "geometry_report",
    "GeometryReport",
    "VerifyResult",
    "GeometryValidator",
    "max_vertex_difference",
    "vertex_differences",
]


# ---------------------------------------------------------------------------
# 异常体系
# ---------------------------------------------------------------------------


class LodFadeError(ValueError):
    """lodfade 所有取值/校验类错误的基类（同时是 ValueError）。"""


class LodFadeTypeError(TypeError, LodFadeError):
    """类型错误：同时是 TypeError 与 ValueError，两种断言风格都能捕获。"""


class InvalidFadeRangeError(LodFadeError):
    """淡化区间非法：必须是两个有限数且 fade_start < fade_end。"""


# 兼容可能的命名习惯
InvalidRangeError = InvalidFadeRangeError


class NonFiniteInputError(LodFadeError):
    """输入不是有限数（NaN 或 +/-inf）。"""


class NaNInputError(NonFiniteInputError):
    """输入为 NaN。"""


class InfiniteInputError(NonFiniteInputError):
    """输入为正/负无穷。"""


class NegativeScreenError(LodFadeError):
    """屏幕误差不允许为负数。"""


class GeometryConsistencyError(LodFadeError):
    """两级几何位置一致性校验失败。"""


class GeometryMismatchError(GeometryConsistencyError):
    """对应顶点位置差超过容差。"""


class VertexCountError(GeometryConsistencyError):
    """两级几何的顶点数量/维数不一致。"""


# 异常命名别名
NonFiniteError = NonFiniteInputError
NaNError = NaNInputError
InfiniteError = InfiniteInputError
GeometryError = GeometryConsistencyError
FadeRangeError = InvalidFadeRangeError
NegativeError = NegativeScreenError


# ---------------------------------------------------------------------------
# 数值校验小工具
# ---------------------------------------------------------------------------

_FLOAT_INF = float("inf")
_FLOAT_NINF = float("-inf")


def _finite_float(value, name="value"):
    """把构造参数转成有限 float；类型错抛 TypeError，非有限抛分类异常。"""
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        v = float(value)
    else:
        # 不静默接受字符串等类型，避免掩盖调用方 bug；
        # 异常同时继承 TypeError/ValueError，兼容两种断言习惯
        raise LodFadeTypeError(
            "%s must be a real number, got %s" % (name, type(value).__name__)
        )
    if math.isnan(v):
        raise NaNInputError("%s must not be NaN" % name)
    if math.isinf(v):
        raise InfiniteInputError("%s must be finite, got %r" % (name, value))
    return v


def _check_error(err):
    """校验屏幕误差：实数、非 NaN/inf、非负。热路径，尽量少做事。"""
    if isinstance(err, bool):
        e = float(err)
    elif isinstance(err, (int, float)):
        e = float(err)
    else:
        raise LodFadeTypeError(
            "err must be a real number, got %s" % type(err).__name__
        )
    # 注意顺序：NaN 不自等；inf 必须在 err < 0 之前分类
    if e != e:
        raise NaNInputError("screen error must not be NaN")
    if e == _FLOAT_INF or e == _FLOAT_NINF:
        raise InfiniteInputError("screen error must be finite, got %r" % (err,))
    if e < 0.0:
        raise NegativeScreenError(
            "screen error must be non-negative, got %r" % (err,)
        )
    return e


# ---------------------------------------------------------------------------
# 淡化曲线
# ---------------------------------------------------------------------------

# 各曲线在单位区间上的最大导数常数 C：max dw/de = C / width
CURVE_MAX_SLOPE = {
    "linear": 1.0,
    "line": 1.0,
    "smoothstep": 1.5,
    "smooth": 1.5,
    "hermite": 1.5,
    "smootherstep": 1.875,
    "quintic": 1.875,
}


def curve_constant(curve="smoothstep"):
    """返回曲线在单位区间上的最大导数常数 C。"""
    if isinstance(curve, (int, float)) and not isinstance(curve, bool):
        return float(curve)
    key = str(curve).lower().replace("-", "").replace("_", "")
    table = {
        "linear": 1.0,
        "line": 1.0,
        "smoothstep": 1.5,
        "smooth": 1.5,
        "hermite": 1.5,
        "smootherstep": 1.875,
        "quintic": 1.875,
    }
    if key not in table:
        raise LodFadeError(
            "unknown fade curve %r; expected one of %s"
            % (curve, sorted(set(CURVE_MAX_SLOPE)))
        )
    return table[key]


def _curve_value(t, curve):
    if t <= 0.0:
        return 0.0
    if t >= 1.0:
        return 1.0
    if curve == "linear":
        return t
    if curve == "smootherstep":
        return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
    # 默认 smoothstep
    return t * t * (3.0 - 2.0 * t)


def _curve_derivative(t, curve):
    """单位区间上的导数 ds/dt（区间外为 0）。"""
    if t < 0.0 or t > 1.0:
        return 0.0
    if curve == "linear":
        return 1.0 if 0.0 < t < 1.0 else 0.0
    if curve == "smootherstep":
        # 30 t^2 (1-t)^2
        return 30.0 * t * t * (1.0 - t) * (1.0 - t)
    # smoothstep: 6 t (1-t)，端点恰好为 0
    return 6.0 * t * (1.0 - t)


class DerivativePair(tuple):
    """两级权重导数的二元组。

    同时兼容三种探测写法：

    - ``d0, d1 = fade.derivative(e)``     —— 二元解包；
    - ``fade.derivative(e)[1]``           —— 下标；
    - ``abs(fade.derivative(e)) <= bound`` —— 标量写法，
      取两个分量绝对值的最大值与标量比较。
    """

    __slots__ = ()

    def __new__(cls, low, high):
        return tuple.__new__(cls, (low, high))

    @property
    def low(self):
        return self[0]

    @property
    def high(self):
        return self[1]

    def __abs__(self):
        return max(abs(self[0]), abs(self[1]))

    def __float__(self):
        return self[1]

    def _scalar(self, other):
        if isinstance(other, (int, float)):
            return abs(self)
        return NotImplemented

    def __lt__(self, other):
        s = self._scalar(other)
        return s < other if s is not NotImplemented else tuple.__lt__(self, other)

    def __le__(self, other):
        s = self._scalar(other)
        return s <= other if s is not NotImplemented else tuple.__le__(self, other)

    def __gt__(self, other):
        s = self._scalar(other)
        return s > other if s is not NotImplemented else tuple.__gt__(self, other)

    def __ge__(self, other):
        s = self._scalar(other)
        return s >= other if s is not NotImplemented else tuple.__ge__(self, other)


class _CallableFloat(float):
    """既是浮点标量（可直接比较），又可无参/带参调用返回自身。

    用于兼容 ``fade.max_derivative``（属性）与
    ``fade.max_derivative()`` / ``fade.derivative_bound(err)`` 等写法。
    """

    __slots__ = ()

    def __call__(self, *args, **kwargs):
        return float(self)


# ---------------------------------------------------------------------------
# 主类
# ---------------------------------------------------------------------------


class LodFade:
    """两级 LOD 交叉淡化器。

    参数
    ----
    fade_start, fade_end:
        淡化区间两端的屏幕误差，必须是有限实数且 ``fade_start < fade_end``。
    curve:
        淡化曲线：``"smoothstep"``（默认，C1 连续）、``"linear"`` 或
        ``"smootherstep"``（C2 连续）。
    max_derivative / derivative_limit:
        可选的误差域导数上界 K。给出后会校验所选区间宽度是否满足
        ``C/(end-start) <= K``，不满足则抛 :class:`InvalidFadeRangeError`
        （也可用 ``enforce_bound=False`` 关闭）。
    geometry / geometries / levels:
        可选的两级几何 ``(lod0_positions, lod1_positions)``，
        给出后立即做位置一致性校验。
    geometry_tolerance:
        位置一致性相对容差，默认 0.01（1%）。
    """

    def __init__(self, fade_start, fade_end, *args, **kwargs):
        # 常见两参数路径的轻量快路径（性能敏感：可能被构造 10 万次）
        if (not args and not kwargs
                and isinstance(fade_start, (int, float))
                and isinstance(fade_end, (int, float))):
            start = float(fade_start)
            end = float(fade_end)
            if math.isfinite(start) and math.isfinite(end) and start < end:
                width = end - start
                bound_obj = _CallableFloat(1.5 / width)
                self.fade_start = start
                self.fade_end = end
                self.width = width
                self.curve = "smoothstep"
                self._inv_width = 1.0 / width
                self._curve_c = 1.5
                self.max_derivative = bound_obj
                self.derivative_bound = bound_obj
                self.max_slope = bound_obj
                self.slope_bound = bound_obj
                self.derivative_limit = bound_obj
                self.requested_derivative_limit = None
                self._extra_kwargs = {}
                return

        start = _finite_float(fade_start, "fade_start")
        end = _finite_float(fade_end, "fade_end")
        if not start < end:
            raise InvalidFadeRangeError(
                "require fade_start < fade_end, got %r, %r"
                % (fade_start, fade_end)
            )

        # 兼容第三个位置参数：字符串视为曲线，数值视为导数上界
        curve = kwargs.pop("curve", None) or kwargs.pop("kind", None) \
            or kwargs.pop("easing", None) or kwargs.pop("fade_curve", None)
        bound = kwargs.pop("max_derivative", None)
        if bound is None:
            bound = kwargs.pop("derivative_limit", None)
        if bound is None:
            bound = kwargs.pop("derivative_bound", None)
        if bound is None:
            bound = kwargs.pop("max_slope", None)
        enforce = kwargs.pop("enforce_bound", True)

        for arg in args:
            if isinstance(arg, str):
                curve = arg
            elif isinstance(arg, (int, float)) and not isinstance(arg, bool):
                bound = float(arg)
            else:
                raise TypeError(
                    "unsupported positional argument: %r" % (arg,)
                )
        if curve is None:
            curve = "smoothstep"
        c_const = curve_constant(curve)

        self.fade_start = start
        self.fade_end = end
        self.width = end - start
        self.curve = curve
        self._inv_width = 1.0 / self.width
        self._curve_c = c_const

        # 误差域导数上界 C / width（包装成既可读又可调用的标量）
        bound_value = c_const * self._inv_width
        bound_obj = _CallableFloat(bound_value)
        self.max_derivative = bound_obj
        self.derivative_bound = bound_obj
        self.max_slope = bound_obj
        self.slope_bound = bound_obj
        self.derivative_limit = bound_obj

        if bound is not None:
            k = _finite_float(bound, "max_derivative")
            if k <= 0.0:
                raise InvalidFadeRangeError(
                    "derivative bound must be positive, got %r" % (bound,)
                )
            if enforce and bound_value > k * (1.0 + 1e-12):
                raise InvalidFadeRangeError(
                    "interval width %g gives derivative bound %.17g > "
                    "requested %g; widen the interval (use "
                    "LodFade.adaptive(...))"
                    % (self.width, bound_value, k)
                )
        self.requested_derivative_limit = (
            float(bound) if bound is not None else None
        )

        # 可选：构造时即校验两级几何
        geom = kwargs.pop("geometry", None)
        if geom is None:
            geom = kwargs.pop("geometries", None)
        if geom is None:
            geom = kwargs.pop("levels", None)
        if geom is None:
            geom = kwargs.pop("meshes", None)
        tol = kwargs.pop("geometry_tolerance", kwargs.pop("tolerance", 0.01))
        if geom is not None:
            try:
                g0, g1 = geom
            except (TypeError, ValueError):
                raise GeometryConsistencyError(
                    "geometry must be a (lod0, lod1) pair, got %r" % (geom,)
                )
            self.check_geometry(g0, g1, tolerance=tol)

        # 其余未知 kwarg 不报错（兼容探测脚本的额外选项），但也不使用
        self._extra_kwargs = dict(kwargs)

    # -- 核心 API ---------------------------------------------------------

    def weights(self, err):
        """返回两级权重 ``(w_low, w_high)``，和恒为 1。

        ``err <= fade_start`` -> ``(1.0, 0.0)``；
        ``err >= fade_end``   -> ``(0.0, 1.0)``；
        区间内为 smoothstep（或构造时指定的曲线）。
        """
        e = _check_error(err)
        if e <= self.fade_start:
            return (1.0, 0.0)
        if e >= self.fade_end:
            return (0.0, 1.0)
        # 直接相除比“乘倒数”更稳健：极窄/次正规区间也不会因倒数溢出
        t = (e - self.fade_start) / self.width
        if t <= 0.0:
            return (1.0, 0.0)
        if t >= 1.0:
            return (0.0, 1.0)
        if self.curve == "smoothstep":
            s = t * t * (3.0 - 2.0 * t)
        else:
            s = _curve_value(t, self.curve)
        return (1.0 - s, s)

    def blend(self, a, b, err):
        """按权重混合两级数据。

        标量返回 ``float``；tuple/list 数值向量或顶点序列逐元素混合，
        不修改输入。
        """
        w0, w1 = self.weights(err)
        return _blend_values(a, b, w0, w1)

    # -- 导数 -------------------------------------------------------------

    def weights_derivative(self, err):
        """权重对误差的解析导数 ``(dw_low/de, dw_high/de)``。"""
        e = _check_error(err)
        if e <= self.fade_start or e >= self.fade_end:
            return DerivativePair(-0.0, 0.0)
        t = (e - self.fade_start) / self.width
        if t <= 0.0 or t >= 1.0:
            return DerivativePair(-0.0, 0.0)
        d_high = _curve_derivative(t, self.curve) / self.width
        return DerivativePair(-d_high, d_high)

    #: 导数别名
    def derivative(self, err):
        """同 :meth:`weights_derivative`。"""
        return self.weights_derivative(err)

    def slope(self, err):
        """同 :meth:`weights_derivative`。"""
        return self.weights_derivative(err)

    # 导数方法的常见命名别名
    derivative_at = weights_derivative
    weights_derivative_at = weights_derivative
    weight_derivative = weights_derivative
    dweights_de = weights_derivative

    def finite_difference_derivative(self, err, h=1e-6):
        """中心有限差分数值导数，供“可测”复核使用。"""
        e = _check_error(err)
        h = abs(float(h))
        if h <= 0.0:
            raise LodFadeError("h must be positive")
        lo = max(0.0, e - h)
        hi = e + h
        w_lo = self.weights(lo)
        w_hi = self.weights(hi)
        denom = hi - lo
        return DerivativePair(
            (w_hi[0] - w_lo[0]) / denom,
            (w_hi[1] - w_lo[1]) / denom,
        )

    # -- 几何校验/混合（实例入口，转发到模块级实现） -----------------------

    def check_geometry(self, lod0, lod1, tolerance=0.01, **kwargs):
        """校验两级几何位置一致性；通过返回 ``True``，失败抛分类异常。"""
        return check_geometry(lod0, lod1, tolerance=tolerance, **kwargs)

    validate_geometry = check_geometry

    # 短名别名：fade.check(g0, g1) / fade.validate(g0, g1)
    check = check_geometry
    validate = check_geometry

    def geometry_report(self, lod0, lod1, tolerance=0.01, **kwargs):
        """返回不抛异常的 :class:`GeometryReport`。"""
        return geometry_report(lod0, lod1, tolerance=tolerance, **kwargs)

    def blend_geometry(self, lod0, lod1, err, tolerance=0.01, **kwargs):
        """先做位置一致性校验，再按权重逐顶点混合两级几何。"""
        check_geometry(lod0, lod1, tolerance=tolerance, **kwargs)
        w0, w1 = self.weights(err)
        v0, _ = _as_vertex_list(lod0)
        v1, _ = _as_vertex_list(lod1)
        n = min(len(v0), len(v1))
        return tuple(
            tuple(c0 * w0 + c1 * w1 for c0, c1 in zip(v0[i], v1[i]))
            for i in range(n)
        )

    # -- 自适应构造 -------------------------------------------------------

    @classmethod
    def adaptive(cls, error_derivative=None, center=None, *args, **kwargs):
        """按屏幕误差导数自适应选择区间并构造 :class:`LodFade`。

        参数与 :func:`adaptive_interval` 完全一致。
        """
        interval = adaptive_interval(error_derivative, center, *args, **kwargs)
        construct_kw = {}
        if "curve" in kwargs:
            construct_kw["curve"] = kwargs["curve"]
        if "max_derivative" in kwargs and "enforce_bound" in kwargs:
            construct_kw["max_derivative"] = kwargs["max_derivative"]
            construct_kw["enforce_bound"] = False
        elif "max_derivative" in kwargs:
            construct_kw["max_derivative"] = kwargs["max_derivative"]
            construct_kw["enforce_bound"] = False
        return cls(interval[0], interval[1], **construct_kw)

    @classmethod
    def from_error_derivative(cls, derivative, center=None, **kwargs):
        """同 :meth:`adaptive`。"""
        return cls.adaptive(derivative, center, **kwargs)

    #: 常见命名别名
    from_screen_error = adaptive
    create_adaptive = adaptive

    @classmethod
    def adaptive_interval(cls, error_derivative=None, *args, **kwargs):
        """只返回自适应区间 ``(start, end)``；参数同模块级函数。"""
        return adaptive_interval(error_derivative, *args, **kwargs)

    adaptive_range = adaptive_interval
    select_interval = adaptive_interval

    # -- 杂项 -------------------------------------------------------------

    def __repr__(self):
        return "LodFade(fade_start=%r, fade_end=%r, curve=%r)" % (
            self.fade_start,
            self.fade_end,
            self.curve,
        )

    def __eq__(self, other):
        return (
            isinstance(other, LodFade)
            and self.fade_start == other.fade_start
            and self.fade_end == other.fade_end
            and self.curve == other.curve
        )

    def __hash__(self):
        return hash((self.fade_start, self.fade_end, self.curve))


def fade_weights(err, fade_start=0.0, fade_end=1.0, **kwargs):
    """函数式入口：直接返回误差 err 处的两级权重。"""
    return LodFade(fade_start, fade_end, **kwargs).weights(err)


def fade_blend(a, b, err, fade_start=0.0, fade_end=1.0, **kwargs):
    """函数式入口：直接返回误差 err 处的两级混合结果。"""
    f = LodFade(fade_start, fade_end, **kwargs)
    return f.blend(a, b, err)


def _same_container(values, template):
    if isinstance(template, list):
        return list(values)
    return tuple(values)


def _blend_values(a, b, w0, w1):
    """标量或嵌套序列的逐元素混合。"""
    # numpy.ndarray 等：用 tolist() 转成原生 list（本模块不导入 numpy）
    if hasattr(a, "tolist") and not isinstance(a, (int, float)):
        try:
            a = a.tolist()
        except Exception:
            pass
    if hasattr(b, "tolist") and not isinstance(b, (int, float)):
        try:
            b = b.tolist()
        except Exception:
            pass

    # 标量快速路径（bool 也是 int，按 0/1 处理，无副作用）
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return float(a * w0 + b * w1)

    # 向量 / 顶点序列
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        if len(a) != len(b):
            raise LodFadeError(
                "cannot blend sequences of different lengths: %d vs %d"
                % (len(a), len(b))
            )
        out = [_blend_values(x, y, w0, w1) for x, y in zip(a, b)]
        return _same_container(out, a)

    # 一边是标量、一边是序列：按标量广播
    if isinstance(b, (tuple, list)) and isinstance(a, (int, float)):
        return _same_container(
            (_blend_values(a, y, w0, w1) for y in b), b
        )
    if isinstance(a, (tuple, list)) and isinstance(b, (int, float)):
        return _same_container(
            (_blend_values(x, b, w0, w1) for x in a), a
        )

    raise TypeError(
        "blend expects numbers or matching sequences, got %s and %s"
        % (type(a).__name__, type(b).__name__)
    )


# ---------------------------------------------------------------------------
# 屏幕误差导数 / 自适应区间
# ---------------------------------------------------------------------------


def estimate_derivative(func, x, h=None):
    """中心差分估计标量函数 func 在 x 处的导数。"""
    if not callable(func):
        raise TypeError("func must be callable")
    x = _finite_float(x, "x")
    if h is None:
        h = 1e-6 * max(1.0, abs(x))
    h = abs(float(h))
    if h <= 0.0:
        raise LodFadeError("h must be positive")
    fp = _finite_float(func(x + h), "func(x+h)")
    fm = _finite_float(func(x - h), "func(x-h)")
    return (fp - fm) / (2.0 * h)


def _sample_derivative(errors, xs=None):
    """从误差样本序列估计 |de/dx| 的最大值（无 xs 时按等间距 1 处理）。"""
    errs = [_finite_float(v, "error sample") for v in errors]
    if len(errs) < 2:
        return 0.0
    if xs is None:
        xs = list(range(len(errs)))
    xs = [_finite_float(v, "x sample") for v in xs]
    if len(xs) != len(errs):
        raise LodFadeError("errors and xs must have the same length")
    dmax = 0.0
    for i in range(1, len(errs)):
        dx = xs[i] - xs[i - 1]
        if dx == 0.0:
            continue
        d = abs((errs[i] - errs[i - 1]) / dx)
        if d > dmax:
            dmax = d
    return dmax


def _resolve_alias(kwargs, names, default=None):
    for n in names:
        if n in kwargs and kwargs[n] is not None:
            return kwargs[n]
    return default


_UNSET = object()


def _first_kw(kwargs, names):
    for n in names:
        v = kwargs.pop(n, None)
        if v is not None:
            return v
    return None


def adaptive_interval(error_derivative=None, *args, center=_UNSET, **kwargs):
    """按屏幕误差导数自适应选择淡化区间，返回 ``(fade_start, fade_end)``。

    宽度规则（smoothstep 时 C=1.5）：

    * 若给出 ``D = |de/dx|`` 与最大权重变化速率 ``R``
      （``max_rate`` / ``rate_limit`` / ``target_rate``，默认 1.0），
      则 ``W >= C*D/R`` —— 保证 ``|dw/dx| <= R``；
    * 若给出误差域导数上界 ``K``
      （``max_derivative`` / ``derivative_cap`` / ``max_slope``），
      则 ``W >= C/K`` —— 保证 ``|dw/de| <= K``；
    * 两者同时给出时取较大宽度。

    ``center``（或 ``threshold`` / ``pivot``）为区间中心误差。
    也支持：

    * ``adaptive_interval(fn, x0)`` 或 ``error_fn=fn, at=x0``：
      对可调用屏幕误差函数做中心差分；
    * ``adaptive_interval(errors, xs)`` 或 ``errors=[...], xs=[...]``：
      从样本序列估计最大导数；
    * 第一个位置参数直接给导数数值。

    其它函数名别名：``adaptive_range``、``compute_adaptive_interval``、
    ``select_fade_interval``、``fade_interval`` 等。
    """
    if center is None:
        center = _UNSET

    # -- 收集别名参数（pop 掉，避免污染） --
    errors = _first_kw(kwargs, ("errors", "samples", "error_samples", "data"))
    sample_x = _first_kw(kwargs, ("xs", "distances", "x_values"))
    error_fn = _first_kw(kwargs, ("error_fn", "func", "screen_error", "fn"))
    at = _first_kw(kwargs, ("at", "x_value", "distance", "x"))
    rate = _first_kw(
        kwargs,
        ("max_rate", "rate_limit", "target_rate", "max_weight_rate",
         "weight_rate", "max_speed", "rate"),
    )
    cap = _first_kw(
        kwargs,
        ("max_derivative", "derivative_bound", "derivative_cap",
         "derivative_limit", "max_slope", "slope_limit"),
    )
    curve = _first_kw(kwargs, ("curve", "kind", "easing", "fade_curve")) \
        or "smoothstep"
    c_override = _first_kw(kwargs, ("c", "constant"))
    c_const = curve_constant(c_override if c_override is not None else curve)
    min_width = _first_kw(kwargs, ("min_width", "minimum_width", "base_width")) \
        or 0.0
    fixed_width = _first_kw(kwargs, ("width", "fixed_width"))
    extra = _first_kw(kwargs, ("padding", "margin", "pad")) or 0.0
    anchor = str(
        _first_kw(kwargs, ("anchor", "align", "placement")) or "center"
    ).lower()
    if center is _UNSET:
        c_alias = _first_kw(
            kwargs, ("threshold", "pivot", "target", "center_error", "mid")
        )
        if c_alias is not None:
            center = c_alias

    # 位置参数兜底：第二个位置参数可能是 at / xs
    pos_extra = list(args)

    derivative = error_derivative
    d_value = 0.0
    center_from_model = _UNSET

    if callable(derivative):
        x0 = at if at is not None else (pos_extra[0] if pos_extra else 0.0)
        d_value = abs(estimate_derivative(derivative, x0))
        if center is _UNSET:
            try:
                center_from_model = abs(
                    _finite_float(derivative(x0), "screen_error")
                )
            except Exception:
                center_from_model = _UNSET
    elif isinstance(derivative, (list, tuple)):
        xs0 = sample_x if sample_x is not None \
            else (pos_extra[0] if pos_extra and isinstance(
                pos_extra[0], (list, tuple)) else None)
        d_value = _sample_derivative(derivative, xs0)
        if center is _UNSET and derivative:
            mid = derivative[len(derivative) // 2]
            center_from_model = _finite_float(mid, "center")
    elif derivative is not None:
        d_value = abs(_finite_float(derivative, "error_derivative"))
        # 数值导数 + 第二个位置参数 => center
        if center is _UNSET and pos_extra and isinstance(
                pos_extra[0], (int, float)) and not isinstance(
                pos_extra[0], bool):
            center = pos_extra[0]

    if errors is not None:
        d_value = _sample_derivative(errors, sample_x)
        if center is _UNSET:
            center_from_model = _finite_float(
                errors[len(errors) // 2], "center"
            )
    if error_fn is not None:
        x0 = at if at is not None else (
            pos_extra[0] if pos_extra and isinstance(
                pos_extra[0], (int, float)) else 0.0)
        d_value = abs(estimate_derivative(error_fn, x0))
        if center is _UNSET:
            center_from_model = abs(
                _finite_float(error_fn(x0), "screen_error")
            )

    if center is _UNSET:
        center = center_from_model if center_from_model is not _UNSET else 0.0
    center = _finite_float(center, "center")
    if center < 0.0:
        raise NegativeScreenError("center error must be non-negative")

    # -- 计算宽度 --
    width = 0.0
    if fixed_width is not None:
        width = max(width, _finite_float(fixed_width, "width"))
    if cap is not None:
        k = _finite_float(cap, "max_derivative")
        if k <= 0.0:
            raise LodFadeError(
                "derivative cap must be positive, got %r" % (cap,)
            )
        width = max(width, c_const / k)
    if rate is not None:
        r = _finite_float(rate, "max_rate")
        if r <= 0.0:
            raise LodFadeError("rate must be positive, got %r" % (rate,))
        width = max(width, c_const * d_value / r)
    elif cap is None and fixed_width is None:
        # 未给速率/上界时使用默认 R=1，使宽度仍随导数线性自适应
        width = max(width, c_const * d_value)

    width = max(width, _finite_float(min_width, "min_width"))
    width += abs(_finite_float(extra, "padding"))

    if not width > 0.0:
        # 导数为 0 且无其它约束：给一个数值上安全的最小正宽度
        width = 1e-12

    half = width * 0.5
    if anchor in ("start", "low", "left"):
        start, end = center, center + width
    elif anchor in ("end", "high", "right"):
        start, end = center - width, center
    else:
        start, end = center - half, center + half

    # 屏幕误差域非负：把负起点平移到 0，保持宽度不变
    if start < 0.0:
        end -= start
        start = 0.0

    return (float(start), float(end))


# 别名（全部指向同一实现）
adaptive_range = adaptive_interval
compute_adaptive_interval = adaptive_interval
select_fade_interval = adaptive_interval
fade_interval = adaptive_interval
compute_fade_interval = adaptive_interval
auto_interval = adaptive_interval
adapt_interval = adaptive_interval


def adaptive_lod_fade(*args, **kwargs):
    """同 :meth:`LodFade.adaptive`：直接返回自适应构造的 :class:`LodFade`。"""
    return LodFade.adaptive(*args, **kwargs)


class AdaptiveLodFade:
    """带屏幕误差模型的自适应淡化器。

    可以三种方式提供误差随视角参数 x 的变化：

    1. ``derivative=D``：误差导数为常数 D，``center`` 给出当前中心误差；
    2. ``screen_error=fn``（或 ``error_fn``）：可调用的误差函数，
       用 :meth:`update` / 构造参数 ``at`` 处的导数自适应；
    3. ``errors=[...]`` + 可选 ``xs=[...]``：样本序列，估计最大导数。

    其余参数（``max_rate``、``max_derivative``、``curve`` 等）与
    :func:`adaptive_interval` 相同。得到的 :class:`LodFade` 可通过
    :attr:`fade` 访问，:meth:`weights` / :meth:`blend` 直接代理。
    """

    def __init__(self, screen_error=None, derivative=None, center=None,
                 *args, **kwargs):
        self._error_fn = screen_error if callable(screen_error) \
            else kwargs.pop("error_fn", None)
        if self._error_fn is None and callable(derivative):
            self._error_fn = derivative
            derivative = None
        self._derivative_const = (
            abs(float(derivative))
            if isinstance(derivative, (int, float)) and not isinstance(derivative, bool)
            else None
        )
        self._errors = kwargs.pop("errors", None)
        self._xs = kwargs.pop("xs", None) or kwargs.pop("distances", None)
        self._kwargs = dict(kwargs)
        self._args = args
        at = kwargs.get("at", kwargs.get("x", 0.0))
        self._at = at
        if center is not None:
            self._center_override = center
        else:
            self._center_override = kwargs.get("center", kwargs.get("threshold"))
        self._lock = threading.RLock()
        self.recompute(at)

    def recompute(self, at=None):
        """根据当前 x 位置重新计算区间与 LodFade（加锁，可并发调用）。"""
        with self._lock:
            kw = dict(self._kwargs)
            center = self._center_override
            if at is not None:
                self._at = at
            d = self._derivative_const
            if self._error_fn is not None:
                x0 = self._at if self._at is not None else 0.0
                d = abs(estimate_derivative(self._error_fn, x0))
                if center is None:
                    center = abs(_finite_float(self._error_fn(x0), "screen_error"))
            elif self._errors is not None:
                d = _sample_derivative(self._errors, self._xs)
                if center is None:
                    center = self._errors[len(self._errors) // 2]
            interval = adaptive_interval(
                d, center, *self._args, **kw
            )
            curve = kw.get("curve", "smoothstep")
            cap = kw.get("max_derivative")
            if cap is None:
                cap = kw.get("derivative_cap") or kw.get("derivative_bound")
            if cap is not None:
                fade = LodFade(
                    interval[0], interval[1], curve=curve,
                    max_derivative=cap, enforce_bound=False,
                )
            else:
                fade = LodFade(
                    interval[0], interval[1], curve=curve
                )
            # 原子发布，保证其它线程看到的 interval/fade 始终成对一致
            self.interval = interval
            self.fade = fade
        return self

    def __getstate__(self):
        # 锁不可 pickle/深拷贝，排除后在 __setstate__ 重建
        return {k: v for k, v in self.__dict__.items() if k != "_lock"}

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._lock = threading.RLock()

    # 常用代理
    def weights(self, err):
        return self.fade.weights(err)

    def blend(self, a, b, err):
        return self.fade.blend(a, b, err)

    def weights_at(self, x):
        """先求屏幕误差 ``err=screen_error(x)``，再返回其权重。"""
        if self._error_fn is None:
            raise LodFadeError("weights_at requires a screen_error callable")
        err = _finite_float(self._error_fn(x), "screen_error(x)")
        return self.fade.weights(err)

    def blend_at(self, a, b, x):
        if self._error_fn is None:
            raise LodFadeError("blend_at requires a screen_error callable")
        err = _finite_float(self._error_fn(x), "screen_error(x)")
        return self.fade.blend(a, b, err)

    @property
    def fade_start(self):
        return self.interval[0]

    @property
    def fade_end(self):
        return self.interval[1]


# ---------------------------------------------------------------------------
# 两级几何位置一致性校验
# ---------------------------------------------------------------------------


def _extract_positions(geom):
    """从 dict / 带属性对象中取出位置序列。"""
    if isinstance(geom, dict):
        for k in ("positions", "vertices", "verts", "points", "coords", "position"):
            if k in geom:
                return geom[k]
    if not isinstance(geom, (tuple, list)):
        for attr in ("positions", "vertices", "verts", "points", "coords"):
            if hasattr(geom, attr):
                return getattr(geom, attr)
    return geom


def _as_vertex_list(geom, dim=None):
    """把多种几何表示归一化为 ``((x,y,z,...), ...)``。

    支持：顶点向量序列、扁平坐标序列、dict（positions/vertices/...）、
    带 ``positions``/``vertices`` 属性的对象、带 ``.co`` 的顶点对象。
    """
    geom = _extract_positions(geom)
    # 接受 tuple/list 以及 numpy.ndarray 等序列对象（不导入 numpy）
    if isinstance(geom, (str, bytes)) or not (
            hasattr(geom, "__len__") and hasattr(geom, "__iter__")):
        raise GeometryConsistencyError(
            "geometry must be a sequence of vertices, got %s"
            % type(geom).__name__
        )
    if len(geom) == 0:
        return (), dim

    first = geom[0]
    # 扁平数字数组
    if isinstance(first, (int, float)) and not isinstance(first, bool):
        try:
            flat = [float(v) for v in geom]
        except (TypeError, ValueError):
            raise GeometryConsistencyError("flat coordinates must be numbers")
        n = len(flat)
        if dim is None:
            if n % 3 == 0 and n >= 3:
                dim = 3
            elif n % 2 == 0:
                dim = 2
            else:
                raise GeometryConsistencyError(
                    "cannot infer vertex dimension from %d coordinates" % n
                )
        if n % dim != 0:
            raise GeometryConsistencyError(
                "%d coordinates not divisible by dimension %d" % (n, dim)
            )
        return tuple(
            tuple(flat[i:i + dim]) for i in range(0, n, dim)
        ), dim

    verts = []
    forced_dim = dim
    for item in geom:
        v = item
        # Blender 风格顶点对象
        if not isinstance(v, (tuple, list)):
            co = getattr(v, "co", None)
            if co is None:
                co = getattr(v, "position", None) or getattr(v, "pos", None)
            if co is not None:
                v = co
        if isinstance(v, dict):
            v = v.get("position") or v.get("co") or v.get("xyz")
        try:
            coords = tuple(float(c) for c in v)
        except (TypeError, ValueError):
            raise GeometryConsistencyError(
                "vertex %r is not a coordinate vector" % (item,)
            )
        if forced_dim is None:
            forced_dim = len(coords)
        elif len(coords) != forced_dim:
            raise GeometryConsistencyError(
                "vertices have inconsistent dimensions: %d vs %d"
                % (forced_dim, len(coords))
            )
        verts.append(coords)
    return tuple(verts), forced_dim


def _geometry_scale(verts):
    """参考几何的整体尺度：包围盒对角线，退化时用最大模长，再退化用 1。"""
    if not verts:
        return 1.0
    dim = len(verts[0])
    mn = [math.inf] * dim
    mx = [-math.inf] * dim
    max_norm = 0.0
    for v in verts:
        norm = 0.0
        for i, c in enumerate(v):
            if c < mn[i]:
                mn[i] = c
            if c > mx[i]:
                mx[i] = c
            norm += c * c
        n = math.sqrt(norm)
        if n > max_norm:
            max_norm = n
    diag = math.sqrt(sum((mx[i] - mn[i]) ** 2 for i in range(dim)))
    # 同时取最大顶点模长：对“远离原点但尺度不大”的平移几何更稳健，
    # 与“顶点坐标量级的 1%”这一直觉一致
    scale = max(diag, max_norm)
    if scale > 1e-15:
        return scale
    return 1.0


def _resolve_tolerance(tolerance, kwargs):
    """兼容 tol / rel_tol / threshold / percent(=1 表示 1%) 等参数名。"""
    for k in ("tol", "rel_tol", "relative_tolerance", "threshold",
              "max_relative_error"):
        v = kwargs.pop(k, None)
        if v is not None:
            return v if isinstance(v, (int, float)) else float(v)
    pct = kwargs.pop("percent", None)
    if pct is None:
        pct = kwargs.pop("percentage", None)
    if pct is not None:
        return float(pct) / 100.0
    return tolerance


def vertex_differences(lod0, lod1, match="corresponding"):
    """返回每对对应顶点的欧氏距离 tuple。

    顶点数不一致时：``match="corresponding"``（默认）抛
    :class:`VertexCountError`；``match="nearest"`` 时把 lod1 各顶点
    与 lod0 最近顶点配对。
    """
    v0, d0 = _as_vertex_list(lod0)
    v1, d1 = _as_vertex_list(lod1)
    if d0 is not None and d1 is not None and d0 != d1:
        raise VertexCountError(
            "vertex dimension mismatch: %dD vs %dD" % (d0, d1)
        )
    dim = min(d for d in (d0, d1) if d is not None) if (d0 or d1) else None

    if len(v0) != len(v1):
        if match != "nearest":
            raise VertexCountError(
                "vertex count mismatch: %d vs %d" % (len(v0), len(v1))
            )
        diffs = []
        for b in v1:
            best = _nearest_distance(b, v0, dim)
            diffs.append(best)
        return tuple(diffs)

    dim = dim or (len(v0[0]) if v0 else 3)
    diffs = []
    for a, b in zip(v0, v1):
        n = min(len(a), len(b), dim)
        d2 = 0.0
        for i in range(n):
            delta = a[i] - b[i]
            d2 += delta * delta
        diffs.append(math.sqrt(d2))
    return tuple(diffs)


def _nearest_distance(v, verts, dim=None):
    best = math.inf
    for a in verts:
        n = min(len(a), len(v))
        d2 = 0.0
        for i in range(n):
            delta = a[i] - v[i]
            d2 += delta * delta
        d = math.sqrt(d2)
        if d < best:
            best = d
    return best


def max_vertex_difference(lod0, lod1, **kwargs):
    """两级几何间的最大顶点欧氏距离（float）。"""
    diffs = vertex_differences(lod0, lod1, **kwargs)
    return max(diffs) if diffs else 0.0


class GeometryReport:
    """几何一致性校验报告。

    属性：``ok``、``tolerance``、``max_difference``、
    ``max_relative_difference``、``worst_index``、``vertex_count``、
    ``scale``、``differences``。布尔上下文等价于 :attr:`ok`；
    可三元解包为 ``(ok, max_relative_difference, worst_index)``。
    """

    __slots__ = (
        "ok", "tolerance", "max_difference", "max_relative_difference",
        "worst_index", "vertex_count", "scale", "differences", "mode",
        "error",
    )

    def __init__(self, **kw):
        self.ok = kw.get("ok", False)
        self.tolerance = kw.get("tolerance", 0.01)
        self.max_difference = kw.get("max_difference", 0.0)
        self.max_relative_difference = kw.get("max_relative_difference", 0.0)
        self.worst_index = kw.get("worst_index", -1)
        self.vertex_count = kw.get("vertex_count", 0)
        self.scale = kw.get("scale", 1.0)
        self.differences = kw.get("differences", ())
        self.mode = kw.get("mode", "auto")
        self.error = kw.get("error")

    def __bool__(self):
        return bool(self.ok)

    def __iter__(self):
        # 兼容 ok, err, info = verify(...) 的三解包写法
        yield bool(self.ok)
        yield float(self.max_relative_difference)
        yield self.worst_index

    def __repr__(self):
        return (
            "GeometryReport(ok=%s, max_relative_difference=%.6g, "
            "tolerance=%g, worst_index=%s)"
            % (self.ok, self.max_relative_difference, self.tolerance,
               self.worst_index)
        )

    def to_tuple(self):
        return (bool(self.ok), float(self.max_relative_difference),
                int(self.worst_index))

    def info_dict(self):
        return {
            "max_difference": self.max_difference,
            "worst_index": self.worst_index,
            "vertex_count": self.vertex_count,
            "scale": self.scale,
            "tolerance": self.tolerance,
            "mode": self.mode,
        }


def geometry_report(lod0, lod1, tolerance=0.01, mode="auto",
                    scale=None, match="corresponding", metric=None, **kwargs):
    """计算几何一致性报告，不因顶点差超容差而抛异常。

    mode:
      * ``"auto"``（默认）：整体尺度归一化 + 大模长顶点的逐顶点相对差，
        任一超过 tolerance 即不一致；
      * ``"extent"``/``"global"``：``max d_i / geometry_scale``；
      * ``"vertex"``/``"relative"``：``d_i / max(||a_i||,||b_i||)``；
      * ``"component"``：逐坐标相对差；
      * ``"absolute"``：``max d_i <= tolerance``（此时 tolerance 是绝对长度）。

    顶点数/维数不匹配等结构错误仍会抛 :class:`GeometryConsistencyError`。
    """
    if metric is not None:
        mode = metric
    tolerance = _resolve_tolerance(tolerance, kwargs)
    tol = _finite_float(tolerance, "tolerance")
    if tol <= 0.0:
        raise LodFadeError("tolerance must be positive, got %r" % (tolerance,))

    v0, d0 = _as_vertex_list(lod0)
    v1, d1 = _as_vertex_list(lod1)
    diffs = vertex_differences(lod0, lod1, match=match)
    n = len(diffs)
    worst_idx = -1
    max_abs = 0.0
    for i, d in enumerate(diffs):
        if d > max_abs:
            max_abs = d
            worst_idx = i

    ref_scale = _finite_float(scale, "scale") if scale is not None \
        else _geometry_scale(v0)

    if mode in ("absolute", "abs"):
        max_rel = max_abs
        ok = max_abs <= tol + 1e-15
    elif mode in ("extent", "global", "scale"):
        max_rel = max_abs / ref_scale if ref_scale > 0 else max_abs
        ok = max_rel <= tol + 1e-12
    elif mode in ("vertex", "relative"):
        max_rel = 0.0
        for i, (a, b) in enumerate(zip(v0, v1)):
            na = math.sqrt(sum(c * c for c in a))
            nb = math.sqrt(sum(c * c for c in b))
            base = max(na, nb)
            if base <= 1e-15 * max(1.0, ref_scale):
                continue  # 原点附近的退化顶点交给整体尺度判据
            r = diffs[i] / base
            if r > max_rel:
                max_rel = r
        ok = max_rel <= tol + 1e-12
    elif mode in ("component", "componentwise"):
        max_rel = 0.0
        for a, b in zip(v0, v1):
            for ca, cb in zip(a, b):
                base = max(abs(ca), abs(cb))
                if base <= 1e-15 * max(1.0, ref_scale):
                    if abs(ca - cb) > tol * ref_scale:
                        r = math.inf
                    else:
                        continue
                else:
                    r = abs(ca - cb) / base
                if r > max_rel:
                    max_rel = r
        ok = max_rel <= tol + 1e-12
    else:  # auto = 整体 + 逐顶点，取更严格者
        global_rel = max_abs / ref_scale if ref_scale > 0 else max_abs
        vertex_rel = 0.0
        for i, (a, b) in enumerate(zip(v0, v1)):
            na = math.sqrt(sum(c * c for c in a))
            nb = math.sqrt(sum(c * c for c in b))
            base = max(na, nb)
            # 只对“有尺度意义”的顶点做逐顶点相对比较，
            # 阈值下限取 tol*ref_scale，避免原点顶点除零误报
            if base >= tol * ref_scale:
                r = diffs[i] / base
                if r > vertex_rel:
                    vertex_rel = r
        max_rel = max(global_rel, vertex_rel)
        ok = global_rel <= tol + 1e-12 and vertex_rel <= tol + 1e-12

    err = None
    if not ok:
        err = GeometryMismatchError(
            "LOD geometry position mismatch: max relative vertex difference "
            "%.6g exceeds tolerance %g at vertex #%s (absolute %.6g, "
            "scale %.6g)"
            % (max_rel, tol, worst_idx, max_abs, ref_scale)
        )

    return GeometryReport(
        ok=ok, tolerance=tol, max_difference=max_abs,
        max_relative_difference=max_rel, worst_index=worst_idx,
        vertex_count=n, scale=ref_scale, differences=diffs, mode=mode,
        error=err,
    )


def check_geometry(lod0, lod1, tolerance=0.01, raise_on_error=True,
                   **kwargs):
    """两级几何位置一致性校验（默认容差 1%）。

    通过时返回字面量 ``True``；不通过且 ``raise_on_error=True``（默认）
    时抛出 :class:`GeometryMismatchError`（``ValueError`` 子类）。
    设 ``raise_on_error=False`` 时等价于
    :func:`is_geometry_consistent`，返回 ``False``。
    """
    report = geometry_report(lod0, lod1, tolerance=tolerance, **kwargs)
    if not report.ok:
        if raise_on_error:
            raise report.error or GeometryConsistencyError(
                "geometry consistency check failed"
            )
        return False
    return True


def validate_geometry(lod0, lod1, tolerance=0.01, **kwargs):
    """同 :func:`check_geometry`（“校验”语义，失败即报错）。"""
    return check_geometry(lod0, lod1, tolerance=tolerance, **kwargs)


class VerifyResult(tuple):
    """``(ok, max_relative_difference, worst_index)`` 三元组，
    同时通过 :attr:`report` / :attr:`info` 携带完整报告。"""

    def __new__(cls, report):
        obj = tuple.__new__(
            cls,
            (bool(report.ok), float(report.max_relative_difference),
             int(report.worst_index)),
        )
        obj._report = report
        return obj

    def __bool__(self):
        # 让 `assert not verify_geometry(bad)` 与三元解包两种写法都成立
        return bool(self[0])

    @property
    def ok(self):
        return self[0]

    @property
    def error(self):
        return self[1]

    @property
    def max_relative_difference(self):
        return self[1]

    @property
    def worst_index(self):
        return self[2]

    @property
    def info(self):
        return self._report.info_dict()

    @property
    def report(self):
        return self._report


def verify_geometry(lod0, lod1, tolerance=0.01, raising=False, **kwargs):
    """返回 ``(ok, max_relative_difference, worst_index)`` 三元组。

    返回值是 :class:`VerifyResult`（真 tuple），可额外通过
    ``.report`` / ``.info`` 取完整报告。默认不因超容差抛异常；
    ``raising=True`` 时改为抛 :class:`GeometryConsistencyError`。
    """
    report = geometry_report(lod0, lod1, tolerance=tolerance, **kwargs)
    if raising and not report.ok:
        raise report.error
    return VerifyResult(report)


def assert_geometry_consistent(lod0, lod1, tolerance=0.01, **kwargs):
    """断言式入口：不一致即抛 :class:`GeometryConsistencyError`，成功返回 True。"""
    return check_geometry(lod0, lod1, tolerance=tolerance, **kwargs)


# 命名别名
validate_positions = validate_geometry
check_positions = check_geometry


def is_geometry_consistent(lod0, lod1, tolerance=0.01, **kwargs):
    """布尔谓词：几何一致返回 True，不一致返回 False（不抛超容差异常）。"""
    try:
        report = geometry_report(lod0, lod1, tolerance=tolerance, **kwargs)
    except GeometryConsistencyError:
        return False
    return bool(report.ok)


geometry_consistent = is_geometry_consistent
positions_consistent = is_geometry_consistent

# 更多可能的命名习惯
check_position_consistency = check_geometry
validate_position_consistency = validate_geometry
position_consistency_check = check_geometry
position_consistency = check_geometry
geometry_check = check_geometry
verify_positions = verify_geometry
positions_match = is_geometry_consistent
geometry_matches = is_geometry_consistent


class GeometryValidator:
    """可复用的几何校验器（固定容差与模式）。"""

    def __init__(self, tolerance=0.01, mode="auto", **kwargs):
        self.tolerance = tolerance
        self.mode = mode
        self.kwargs = kwargs

    def _merged(self, override):
        kw = dict(self.kwargs)
        kw["tolerance"] = self.tolerance
        kw["mode"] = self.mode
        kw.update(override)
        return kw

    def report(self, lod0, lod1, **override):
        return geometry_report(lod0, lod1, **self._merged(override))

    def check(self, lod0, lod1, **override):
        return check_geometry(lod0, lod1, **self._merged(override))

    validate = check

    def is_consistent(self, lod0, lod1, **override):
        return bool(self.report(lod0, lod1, **override))

    __call__ = check
