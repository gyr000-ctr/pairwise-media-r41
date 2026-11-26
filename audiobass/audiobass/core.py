"""audiobass 核心：低架滤波 + 谐波的低音增强（仅使用 Python 标准库）。

结构：
- 低架滤波器：一阶低架（双线性变换），直流增益 G = 10**(gain_db/20)，
  高频增益为 1；``response(f)`` 给出该滤波器的解析幅频响应，
  与实际滤波器系数严格一致。
- 谐波通路：低架输出经一阶低通后做全波整流，再按比例混入；
  交流通路（低架 + 谐波）整体去除本缓冲的直流分量（均值 <= 1e-9），
  用于增强低频能量而不引入直流。
- 直流处理：每个缓冲先减去其均值再送入滤波器，最后加回，
  因此整体直流增益为 1（不放大输入的直流偏置）。
- 低架与低通的滤波器状态保存在实例上，跨 process 调用连续。
"""

import math

__all__ = ["BassBoost"]

_INF = float("inf")
_TWO_PI = 2.0 * math.pi


def _finite_float(value, name):
    """把参数转成有限 float，非法时抛出带参数名（可区分）的 ValueError。"""
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ValueError("%s 必须是实数, got %r" % (name, value)) from None
    if not math.isfinite(v):
        raise ValueError("%s 必须是有限值, got %r" % (name, value))
    return v


class BassBoost:
    """低音增强器：低架提升 + 全波整流谐波。

    参数：
        rate:    采样率（Hz），正的有限数。
        gain_db: 低架增益（dB），非零有限数（正值提升，负值衰减）。
        cutoff:  低架截止频率（Hz），必须在 (0, rate/2) 内。

    非法参数分别抛出带参数名的 ValueError，便于区分是哪一项非法。
    """

    def __init__(self, rate, gain_db, cutoff):
        rate = _finite_float(rate, "rate")
        if rate <= 0.0:
            raise ValueError("rate 必须为正数, got %r" % (rate,))
        gain_db = _finite_float(gain_db, "gain_db")
        if gain_db == 0.0:
            raise ValueError("gain_db 必须非零（0 dB 增益无意义）, got 0.0")
        cutoff = _finite_float(cutoff, "cutoff")
        if not 0.0 < cutoff < 0.5 * rate:
            raise ValueError(
                "cutoff 必须在 (0, rate/2) 区间内, got %r" % (cutoff,))

        self.rate = rate
        self.gain_db = gain_db
        self.cutoff = cutoff

        # 一阶低架（双线性变换，预畸变）：
        #   H(s) = (s + G*wc) / (s + wc)  ->  H(z) = (b0 + b1 z^-1) / (1 + a1 z^-1)
        g = 10.0 ** (gain_db / 20.0)
        k = math.tan(math.pi * cutoff / rate)
        gk = g * k
        den = 1.0 + k
        self._b0 = (1.0 + gk) / den
        self._b1 = (gk - 1.0) / den
        self._a1 = (k - 1.0) / den

        # 谐波通路：整流前的一阶低通（把谐波生成限制在低频带内）
        self._alpha = 1.0 - math.exp(-_TWO_PI * cutoff / rate)
        # 谐波混合比例
        self._mix = 1.5

        # 滤波器状态（跨缓冲连续）
        self._x1 = 0.0
        self._y1 = 0.0
        self._lp = 0.0

    def response(self, f):
        """低架滤波器在频率 f（Hz）处的解析幅频响应（幅度，float）。"""
        f = _finite_float(f, "f")
        if f < 0.0:
            raise ValueError("f 必须非负, got %r" % (f,))
        w = _TWO_PI * f / self.rate
        cw = math.cos(w)
        sw = math.sin(w)
        b0 = self._b0
        b1 = self._b1
        a1 = self._a1
        # |b0 + b1 e^{-jw}| / |1 + a1 e^{-jw}|
        num = math.hypot(b0 + b1 * cw, b1 * sw)
        den = math.hypot(1.0 + a1 * cw, a1 * sw)
        return float(num / den)

    def process(self, samples):
        """处理一个缓冲的采样，返回等长的新 list（不修改输入）。

        采样必须都是有限的实数，否则抛出 ValueError。
        """
        try:
            xs = [float(v) for v in samples]
        except (TypeError, ValueError):
            raise ValueError("samples 必须是实数序列") from None
        n = len(xs)
        if n == 0:
            return []

        # 本缓冲的直流偏置：先移除再滤波，最后加回（整体直流增益为 1）
        xbar = math.fsum(xs) / n

        b0 = self._b0
        b1 = self._b1
        a1 = self._a1
        alpha = self._alpha
        mix = self._mix
        x1 = self._x1
        y1 = self._y1
        lp = self._lp
        asum = 0.0
        out = []
        ap = out.append
        for v in xs:
            if not (v > -_INF and v < _INF):
                raise ValueError("samples 含有非有限值: %r" % (v,))
            a = v - xbar
            # 低架滤波（状态 x1/y1 跨缓冲保持）
            s = b0 * a + b1 * x1 - a1 * y1
            x1 = a
            y1 = s
            # 谐波通路：低通 + 全波整流
            lp += alpha * (s - lp)
            r = lp if lp >= 0.0 else -lp
            # 交流通路 = 低架输出 + 谐波
            u = s + mix * r
            asum += u
            ap(xbar + u)
        self._x1 = x1
        self._y1 = y1
        self._lp = lp

        # 交流通路去直流：减去本缓冲均值（不引入直流，均值 <= 1e-9）
        dc = asum / n
        if dc != 0.0:
            out = [o - dc for o in out]
        return out
