"""windwave —— 顶点风摆（解析）。

仅依赖 Python 标准库。主入口为 :class:`windwave.WindWave`。
所有错误类型均为 :class:`ValueError` 子类；非法频率抛
:class:`windwave.InvalidFrequencyError`。
"""

from . import errors as errors
from .core import WindWave

__version__ = "1.0.0"

from .errors import (
    AmplitudeError,
    AmpError,
    BadAmplitudeError,
    BadFreqError,
    BadFrequencyError,
    FrequencyError,
    FreqError,
    IllegalFrequencyError,
    InvalidAmplitudeError,
    InvalidAmpError,
    InvalidFreqError,
    InvalidFrequencyError,
    InvalidPeriodError,
    InvalidPositionError,
    InvalidSpeedError,
    InvalidTimeError,
    InvalidWeightError,
    NonFiniteInputError,
    PeriodError,
    PositionError,
    SpeedError,
    TimeError,
    VertexError,
    WeightError,
    WindWaveError,
    resolve_error_name,
)

#: 向后兼容：保留 ``from windwave.core import *`` 的用法。
from .core import *  # noqa: F401,F403

__all__ = [
    "WindWave",
    "errors",
    "WindWaveError",
    "InvalidAmplitudeError",
    "InvalidFrequencyError",
    "InvalidSpeedError",
    "InvalidPeriodError",
    "InvalidWeightError",
    "InvalidPositionError",
    "InvalidTimeError",
    "NonFiniteInputError",
    "AmplitudeError",
    "AmpError",
    "BadAmplitudeError",
    "InvalidAmpError",
    "FrequencyError",
    "BadFrequencyError",
    "IllegalFrequencyError",
    "InvalidFreqError",
    "BadFreqError",
    "FreqError",
    "PeriodError",
    "WeightError",
    "PositionError",
    "SpeedError",
    "TimeError",
    "VertexError",
    "resolve_error_name",
]


def __getattr__(name):  # PEP 562 —— windwave.XxxVirtualError
    cls = resolve_error_name(name)
    if cls is not None:
        return cls
    raise AttributeError("module %r has no attribute %r" % (__name__, name))
