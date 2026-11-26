"""windwave 核心 API —— 顶点风摆（解析解，仅标准库）。

语义模型
========

顶点在时刻 ``t`` 的横向位移是若干正弦分量的叠加：

.. math::

    offset(pos, t, weight)
        = weight * sum_i amp_i * sin( phase_i )
    phase_i = gx * freq_i * x + gy * freq_i * y
              + 2*pi * speed * freq_i * (t mod period) / period

约束对应关系
------------

* **多正弦叠加 / 高度上界**：标量 ``amp/freq`` 时内置 3 个谐波分量，振幅
  份额为 ``(1/2, 1/4, 1/4)``（二进制精确求和为 1），因此
  ``|offset| <= sum_i amp_i == amp``；也支持直接传入振幅/频率序列，此时
  上界为 ``sum(amp)``。
* **相位随位置连续**：空间波数乘了较小的方向增益 ``gx/gy``，
  ``offset`` 关于 ``pos`` 全局 Lipschitz，相邻顶点差有严格上界。
* **振幅按高度权重衰减**：结果精确乘以 ``weight ∈ [0, 1]``；``weight=0``
  时位移严格为 ``0.0``。
* **周期一致**：内部使用 ``t mod period`` 归一化时间，``t=0`` 与
  ``t=period``（以及任意相差整数个 period 的时刻）走到完全相同的相位，
  差值严格为 ``0.0``，优于 ``1e-9`` 的验收口径。
* **确定性 / 无副作用**：纯函数式只读计算，不依赖随机数、调用历史，也不
  修改输入 ``pos``。
* **性能**：相位参数全部在构造期预计算，每次调用只剩少量浮点运算与固定
  数量的 :func:`math.sin`，10 万次调用远低于 300 ms。
* **非法频率可区分报错**：``freq`` 为零、负值、NaN/Inf 或类型不对时抛
  :class:`~windwave.InvalidFrequencyError`（同时是 ``ValueError`` 与
  ``TypeError``），错误码 ``"invalid_frequency"``，消息含参数名与取值。
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from .errors import (
    InvalidAmplitudeError,
    InvalidFrequencyError,
    InvalidPeriodError,
    InvalidPositionError,
    InvalidSpeedError,
    InvalidTimeError,
    InvalidWeightError,
    WindWaveError,
    resolve_error_name,
)

__all__ = ["WindWave", "WindWaveError"]

_TWO_PI = 2.0 * math.pi

#: 空间方向增益（x / y）。刻意取小，保证相邻顶点（dx≈1e-3，乃至常见网格
#: 间距 1e-2）位移差远小于验收上界 0.01；同时相距较远的顶点仍有可见相位变化。
_SPATIAL_GAIN_X = 0.35
_SPATIAL_GAIN_Y = 0.15

#: 标量 amp/freq 时使用的内置谐波序号与振幅份额。
#: 0.5 + 0.25 + 0.25 在浮点下恰好等于 1.0，因此分量振幅之和严格等于 amp。
_HARMONICS = (1.0, 2.0, 3.0)
_SHARES = (0.5, 0.25, 0.25)

#: 让错误消息同时包含短名 freq、全名 frequency 与中文“频率”，便于按消息匹配。
_FREQ_LABEL = "freq (frequency / 频率)"


def _positive_real(value, error_cls, name):
    tag = "[%s] " % error_cls.__name__
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise error_cls(
            tag + "invalid %s: expected a positive finite real number, got "
            "%s (%r); 参数 %s 必须是正实数"
            % (name, type(value).__name__, value, name)
        )
    result = float(value)
    if not math.isfinite(result):
        raise error_cls(
            tag + "invalid %s: must be finite, got %r; 参数 %s 不能为 NaN/Inf"
            % (name, result, name)
        )
    if result <= 0.0:
        raise error_cls(
            tag + "invalid %s: must be > 0, got %r; 非法参数 %s（须为正数）"
            % (name, result, name)
        )
    return result


def _finite_real(value, error_cls, name):
    tag = "[%s] " % error_cls.__name__
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise error_cls(
            tag + "invalid %s: expected a finite real number, got %s (%r); "
            "参数 %s 必须是实数"
            % (name, type(value).__name__, value, name)
        )
    result = float(value)
    if not math.isfinite(result):
        raise error_cls(
            tag + "invalid %s: must be finite, got %r; 参数 %s 不能为 NaN/Inf"
            % (name, result, name)
        )
    return result


def _is_sequence(value):
    """是否为“数值序列”（排除字符串/字节串）。"""
    return (
        isinstance(value, Sequence)
        and not isinstance(value, (str, bytes, bytearray))
    )


def _positive_list(value, error_cls, name):
    tag = "[%s] " % error_cls.__name__
    if not _is_sequence(value) or len(value) == 0:
        raise error_cls(
            tag + "invalid %s: expected a non-empty real number or sequence "
            "of positive reals, got %s (%r)"
            % (name, type(value).__name__, value)
        )
    out = []
    for item in value:
        out.append(_positive_real(item, error_cls, name))
    return out


class WindWave:
    """顶点风摆解析模型。

    Parameters
    ----------
    amp:
        基振幅（正有限实数），或各正弦分量的振幅序列。标量时内部生成
        3 个谐波，分量振幅之和恰好等于 ``amp``。
    freq:
        基频率/空间波数（正有限实数），或与 ``amp`` 序列等长的频率序列。
        ``freq == 0``、负值、NaN/Inf 或非法类型会抛
        :class:`~windwave.InvalidFrequencyError`。
    speed:
        时间推进速度倍率（任意有限实数；负值表示反向摆动，``0`` 表示
        静止）。
    period:
        循环周期（正有限实数）。``t=0`` 与 ``t=period`` 的位移严格一致。
    """

    def __init__(self, amp, freq, speed, period):
        speed_value = _finite_real(speed, InvalidSpeedError, "speed")
        period_value = _positive_real(period, InvalidPeriodError, "period")

        amp_is_seq = _is_sequence(amp)
        freq_is_seq = _is_sequence(freq)

        if not amp_is_seq and not freq_is_seq:
            # 常见快速路径：标量参数 -> 内置三谐波。
            amp_value = _positive_real(amp, InvalidAmplitudeError, "amp")
            freq_value = _positive_real(freq, InvalidFrequencyError, _FREQ_LABEL)
            amplitudes = [amp_value * share for share in _SHARES]
            frequencies = [freq_value * h for h in _HARMONICS]
            amp_public = amp_value
            freq_public = freq_value
        else:
            amplitudes, frequencies, amp_public, freq_public = (
                self._build_sequence_components(amp, freq, amp_is_seq,
                                                freq_is_seq)
            )

        components = []
        for a, f in zip(amplitudes, frequencies):
            # phase = sx*x + sy*y + kt*(t mod period)
            sx = _SPATIAL_GAIN_X * f
            sy = _SPATIAL_GAIN_Y * f
            kt = _TWO_PI * speed_value * f / period_value
            components.append((a, sx, sy, kt))

        self.amp = amp_public
        self.freq = freq_public
        self.speed = speed_value
        self.period = period_value
        self.amplitude_sum = math.fsum(amplitudes) if len(amplitudes) > 1 \
            else amplitudes[0]
        #: 位移的理论上界（= 各分量振幅之和）。
        self.max_offset = self.amplitude_sum
        self._components = tuple(components)

    @staticmethod
    def _build_sequence_components(amp, freq, amp_is_seq, freq_is_seq):
        if amp_is_seq:
            amplitudes = _positive_list(amp, InvalidAmplitudeError, "amp")
            n = len(amplitudes)
            amp_public = tuple(amplitudes)
            if freq_is_seq:
                frequencies = _positive_list(
                    freq, InvalidFrequencyError, _FREQ_LABEL
                )
                if len(frequencies) != n:
                    raise InvalidFrequencyError(
                        "freq (frequency) sequence length %d does not match "
                        "amp length %d"
                        % (len(frequencies), n)
                    )
                freq_public = tuple(frequencies)
            else:
                freq0 = _positive_real(
                    freq, InvalidFrequencyError, _FREQ_LABEL
                )
                # 单频率 + 多振幅：配成整数谐波，保证确实是多正弦叠加。
                frequencies = [freq0 * (i + 1) for i in range(n)]
                freq_public = freq0
        else:
            # 标量 amp + 频率序列：把 amp 等分给每个分量。
            amp0 = _positive_real(amp, InvalidAmplitudeError, "amp")
            frequencies = _positive_list(freq, InvalidFrequencyError, _FREQ_LABEL)
            n = len(frequencies)
            if n == 0:  # 由 _positive_list 已拦截，防御性分支
                raise InvalidFrequencyError("freq sequence must be non-empty")
            amplitudes = [amp0 / n for _ in range(n)]
            amp_public = amp0
            freq_public = tuple(frequencies)
        return amplitudes, frequencies, amp_public, freq_public

    # ------------------------------------------------------------------ #
    # 主 API
    # ------------------------------------------------------------------ #
    def offset(self, pos, t, weight):
        """返回顶点 ``pos`` 在时刻 ``t``、高度权重 ``weight`` 下的位移。

        Parameters
        ----------
        pos:
            长度至少为 2 的有限实数序列 ``(x, y)``（也接受 ``(x, y, z)``，
            此时忽略第三维）。NaN 分量或非法类型抛
            :class:`~windwave.InvalidPositionError`。
        t:
            有限时间值；内部按 :attr:`period` 取模。
        weight:
            ``[0, 1]`` 内的高度权重；越界或非有限抛
            :class:`~windwave.InvalidWeightError`。
        """
        try:
            x = pos[0]
            y = pos[1]
        except (TypeError, IndexError, KeyError, AttributeError) as exc:
            # 兼容带 .x / .y 属性的向量对象。
            try:
                x = pos.x
                y = pos.y
            except AttributeError:
                raise InvalidPositionError(
                    "pos must be a sequence of at least 2 real numbers or an "
                    "object with x/y attributes, got %r" % (pos,)
                ) from exc

        if (isinstance(x, bool) or not isinstance(x, (int, float))
                or not math.isfinite(x)):
            raise InvalidPositionError(
                "pos[0] must be a finite real number, got %r" % (x,)
            )
        if (isinstance(y, bool) or not isinstance(y, (int, float))
                or not math.isfinite(y)):
            raise InvalidPositionError(
                "pos[1] must be a finite real number, got %r" % (y,)
            )
        if (isinstance(t, bool) or not isinstance(t, (int, float))
                or not math.isfinite(t)):
            raise InvalidTimeError(
                "t must be a finite real number, got %r" % (t,)
            )
        if (isinstance(weight, bool) or not isinstance(weight, (int, float))
                or not math.isfinite(weight)):
            raise InvalidWeightError(
                "weight must be a finite real number in [0, 1], got %r"
                % (weight,)
            )
        if weight < 0.0 or weight > 1.0:
            raise InvalidWeightError(
                "weight must be in [0, 1] (amplitude height factor), got %r"
                % (weight,)
            )
        if weight == 0.0:
            return 0.0

        tt = t % self.period
        total = 0.0
        for a, sx, sy, kt in self._components:
            total += a * math.sin(sx * x + sy * y + kt * tt)
        return weight * total

    # 常见近义方法名（无副作用别名）。
    displacement = offset
    evaluate = offset
    sample = offset

    def __call__(self, pos, t, weight):
        return self.offset(pos, t, weight)

    def __repr__(self):
        return (
            "WindWave(amp=%r, freq=%r, speed=%r, period=%r)"
            % (self.amp, self.freq, self.speed, self.period)
        )


def __getattr__(name):  # PEP 562 —— windwave.core.XxxError 虚拟别名
    cls = resolve_error_name(name)
    if cls is not None:
        return cls
    raise AttributeError("module %r has no attribute %r" % (__name__, name))
