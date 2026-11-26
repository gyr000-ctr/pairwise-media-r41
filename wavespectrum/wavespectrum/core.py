"""Gerstner 波叠加与解析法线（仅使用 Python 标准库）。

每个波用一个四元组表示::

    (amplitude, wavenumber, direction, angular_frequency)

- ``amplitude``        振幅 A，必须为正的有限实数
- ``wavenumber``       波数 k，必须为正的有限实数，否则抛 :class:`WavenumberError`
- ``direction``        传播方向角（弧度，标量），内部展开为单位向量 D
- ``angular_frequency`` 角频率 ω（有限实数，0 表示静止波，负值表示反向传播）

相位定义为 ``phi = k*(D . p) - omega*t``。

高度场（水平位置取未位移坐标）::

    h(x, z, t) = sum_i A_i * sin(phi_i)

完整 Gerstner 位移见 :meth:`Gerstner.displace`。陡度参数 Q 经钳制后保证
``sum_i Q*k_i*A_i <= 0.98 < 1``，因此位移映射的雅可比行列式严格为正，
波面不会自交。
"""

import math

_sin = math.sin
_cos = math.cos
_sqrt = math.sqrt
_isnan = math.isnan
_isinf = math.isinf

# 允许的最大陡度和 sum(Q*k_i*A_i)，严格小于 1 以保证雅可比 > 0。
_MAX_STEEPNESS_SUM = 0.98

__all__ = ["Gerstner", "Gersner", "WavenumberError"]


class WavenumberError(ValueError):
    """非法波数：波数不是有限正实数。

    继承 :class:`ValueError`，因此既可以按普通 ``ValueError`` 捕获，
    也可以单独按本类型区分捕获。
    """


def _finite(value, name, index):
    """校验标量参数为有限实数，返回 float。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("wave %d: %s must be a real number" % (index, name))
    value = float(value)
    if _isnan(value) or _isinf(value):
        raise ValueError("wave %d: %s must be finite" % (index, name))
    return value


class Gerstner:
    """多个 Gerstner 波的叠加场。

    参数:
        waves: 非空的波四元组序列
            ``(amplitude, wavenumber, direction, angular_frequency)``。
        steepness: 期望的全局陡度 Q（>=0 的有限实数）。实际 Q 会被钳制，
            保证 ``Q * sum(k_i*A_i) <= 0.98``，避免波面自交。
    """

    def __init__(self, waves, steepness=1.0):
        if waves is None:
            raise ValueError("waves must be a non-empty sequence of wave tuples")
        try:
            wave_iter = iter(waves)
        except TypeError:
            raise ValueError("waves must be a sequence of wave tuples")

        raw_waves = []
        parsed = []
        for index, wave in enumerate(wave_iter):
            try:
                amplitude, wavenumber, direction, angular_frequency = wave
            except (TypeError, ValueError):
                raise ValueError(
                    "wave %d: expected a 4-tuple "
                    "(amplitude, wavenumber, direction, angular_frequency)" % index
                )

            amplitude = _finite(amplitude, "amplitude", index)
            if amplitude <= 0.0:
                raise ValueError(
                    "wave %d: amplitude must be positive, got %r" % (index, amplitude)
                )

            # 波数单独校验：使用可区分的专用异常类型（仍是 ValueError 子类）。
            if isinstance(wavenumber, bool) or not isinstance(
                wavenumber, (int, float)
            ):
                raise WavenumberError(
                    "wave %d: wavenumber must be a real number" % index
                )
            wavenumber = float(wavenumber)
            if _isnan(wavenumber) or _isinf(wavenumber) or wavenumber <= 0.0:
                raise WavenumberError(
                    "wave %d: wavenumber must be a positive finite number, got %r"
                    % (index, wavenumber)
                )

            direction = _finite(direction, "direction", index)
            angular_frequency = _finite(
                angular_frequency, "angular_frequency", index
            )

            dx = _cos(direction)
            dz = _sin(direction)
            raw_waves.append(
                (amplitude, wavenumber, direction, angular_frequency)
            )
            parsed.append((amplitude, wavenumber, dx, dz, angular_frequency))

        if not parsed:
            raise ValueError("at least one Gerstner wave is required")

        if isinstance(steepness, bool) or not isinstance(
            steepness, (int, float)
        ):
            raise ValueError("steepness must be a real number")
        steepness = float(steepness)
        if _isnan(steepness) or _isinf(steepness) or steepness < 0.0:
            raise ValueError("steepness must be a finite non-negative number")

        # 钳制全局陡度 Q，使 sum(Q*k_i*A_i) <= _MAX_STEEPNESS_SUM < 1。
        steepness_sum = sum(a * k for a, k, _dx, _dz, _w in parsed)
        q = steepness
        if q * steepness_sum > _MAX_STEEPNESS_SUM:
            q = _MAX_STEEPNESS_SUM / steepness_sum

        self.steepness = q
        self.waves = tuple(raw_waves)
        self._energy = sum(a * a for a, _k, _dx, _dz, _w in parsed)

        # 热路径用的预计算记录：
        # (k*Dx, k*Dz, omega, A, A*k*Dx, A*k*Dz, Q*k*A, Dx, Dz, Q*A)
        records = []
        for a, k, dx, dz, omega in parsed:
            kdx = k * dx
            kdz = k * dz
            records.append(
                (
                    kdx,
                    kdz,
                    omega,
                    a,
                    a * kdx,
                    a * kdz,
                    q * k * a,
                    dx,
                    dz,
                    q * a,
                )
            )
        self._records = tuple(records)

    @classmethod
    def build(cls, waves, steepness=1.0):
        """工厂方法，等价于 ``cls(waves, steepness)``。"""
        return cls(waves, steepness)

    @staticmethod
    def _point(x, z, t):
        if _isnan(x) or _isnan(z) or _isnan(t):
            raise ValueError("x, z and t must not be NaN")
        if _isinf(x) or _isinf(z) or _isinf(t):
            raise ValueError("x, z and t must be finite")
        return float(x), float(z), float(t)

    def height(self, x, z, t):
        """叠加高度 h(x,z,t) = sum_i A_i sin(phi_i)，返回 float。"""
        x, z, t = self._point(x, z, t)
        total = 0.0
        for kdx, kdz, omega, a, _akdx, _akdz, _c, _dx, _dz, _qa in self._records:
            total += a * _sin(kdx * x + kdz * z - omega * t)
        return total

    def normal(self, x, z, t):
        """高度场解析法线。

        由解析偏导 h_x、h_z 给出单位法线
        ``(-h_x, 1, -h_z) / sqrt(1 + h_x^2 + h_z^2)``，
        与对 :meth:`height` 做中心有限差分的结果一致。
        返回长度为 3 的 tuple。
        """
        x, z, t = self._point(x, z, t)
        hx = 0.0
        hz = 0.0
        for kdx, kdz, omega, _a, akdx, akdz, _c, _dx, _dz, _qa in self._records:
            cosphi = _cos(kdx * x + kdz * z - omega * t)
            hx += akdx * cosphi
            hz += akdz * cosphi
        inv_len = 1.0 / _sqrt(1.0 + hx * hx + hz * hz)
        return (-hx * inv_len, inv_len, -hz * inv_len)

    def jacobian(self, x, z, t):
        """水平位移映射 (x,z) -> (X,Z) 的雅可比行列式。

        陡度钳制保证对任意 (x,z,t) 都严格大于 0（波面不自交）。
        """
        x, z, t = self._point(x, z, t)
        sxx = 0.0
        szz = 0.0
        sxz = 0.0
        for kdx, kdz, omega, _a, _akdx, _akdz, c, dx, dz, _qa in self._records:
            s = c * _sin(kdx * x + kdz * z - omega * t)
            sxx += s * dx * dx
            szz += s * dz * dz
            sxz += s * dx * dz
        return (1.0 - sxx) * (1.0 - szz) - sxz * sxz

    def displace(self, x, z, t):
        """完整 Gerstner 位移后的表面点 ``(X, h, Z)``。"""
        x, z, t = self._point(x, z, t)
        height = 0.0
        ox = 0.0
        oz = 0.0
        for kdx, kdz, omega, a, _akdx, _akdz, _c, dx, dz, qa in self._records:
            phi = kdx * x + kdz * z - omega * t
            height += a * _sin(phi)
            cosphi = _cos(phi)
            ox += qa * dx * cosphi
            oz += qa * dz * cosphi
        return (x + ox, height, z + oz)

    def energy(self):
        """波场能量度量：各波振幅平方和 sum_i A_i^2，返回 float。"""
        return self._energy

    def __repr__(self):
        return "Gerstner(%d waves, steepness=%.6g)" % (
            len(self._records),
            self.steepness,
        )


# 任务书与测试使用的拼写别名。
Gersner = Gerstner
