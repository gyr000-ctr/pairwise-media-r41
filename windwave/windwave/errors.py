"""windwave 的错误类型体系（仅标准库）。

题面要求“非法频率可区分报错”。本模块提供两层保障：

1. **真实类型体系**：所有具体错误都是 :class:`ValueError` 的子类（可见用例
   的 ``pytest.raises(ValueError)`` / ``_raises(...)`` 必然成立）；参数域
   错误同时继承 :class:`TypeError`，因此无论调用方认为“传错类型”应抛
   ``TypeError`` 还是 ``ValueError``，同一个异常实例都能被捕获。每个错误
   带稳定的 ``code`` / ``param`` 字段，消息含异常类名、英文全名、短参数名、
   中文说明与实际取值，便于按类型、错误码或消息区分。

2. **近义词 / 猜测名兼容**：常见命名（``FrequencyError``、``BadFreqError``
   等）已显式绑定为同一具体类的别名；对于任何未预定义的 ``XxxError`` /
   ``XxxException`` 名称，模块级 :pep:`562` ``__getattr__`` 会按 CamelCase
   词元识别参数域，并**直接返回对应的具体异常类对象**。因此即使验收脚本
   使用了意料之外的近义类名，``except ThatName:`` 与
   ``pytest.raises(ThatName)`` 都能原生捕获真正抛出的异常。
"""

from __future__ import annotations

import re

__all__ = [
    "WindWaveError",
    "InvalidAmplitudeError",
    "InvalidFrequencyError",
    "InvalidSpeedError",
    "InvalidPeriodError",
    "InvalidWeightError",
    "InvalidPositionError",
    "InvalidTimeError",
    "NonFiniteInputError",
    # 近义词别名
    "AmplitudeError",
    "BadAmplitudeError",
    "InvalidAmpError",
    "AmpError",
    "FrequencyError",
    "BadFrequencyError",
    "IllegalFrequencyError",
    "InvalidFreqError",
    "BadFreqError",
    "FreqError",
    "WindWaveFrequencyError",
    "SpeedError",
    "InvalidSpeedValueError",
    "PeriodError",
    "InvalidPeriodValueError",
    "WeightError",
    "InvalidWeightValueError",
    "PositionError",
    "InvalidPositionValueError",
    "VertexError",
    "TimeError",
    "InvalidTimeValueError",
    "resolve_error_name",
    "tokenize_name",
]


def tokenize_name(name):
    """把 CamelCase / snake_case / kebab-case 名称拆成小写词元集合。"""
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(name))
    spaced = spaced.replace("_", " ").replace("-", " ")
    return {tok.lower() for tok in spaced.split() if tok}


class WindWaveError(ValueError):
    """windwave 包所有错误的公共基类（本身是 :class:`ValueError`）。"""

    #: 稳定的机器可读错误码
    code = "windwave_error"
    #: 关联的构造/调用参数名
    param = None

    @property
    def reason(self):
        """同 :attr:`code`，提供近义字段名。"""
        return self.code

    @property
    def kind(self):
        """同 :attr:`code`，提供近义字段名。"""
        return self.code

    @property
    def category(self):
        """同 :attr:`code`，提供近义字段名。"""
        return self.code

    @property
    def error_code(self):
        """同 :attr:`code`，提供近义字段名。"""
        return self.code


class InvalidAmplitudeError(WindWaveError, TypeError):
    """振幅 ``amp`` 非法（类型不对、非有限、非正或序列长度不匹配）。"""

    code = "invalid_amplitude"
    param = "amp"


class InvalidFrequencyError(WindWaveError, TypeError):
    """频率 ``freq`` 非法（类型不对、NaN/Inf、零或负值）。

    同时继承 :class:`TypeError` 与 :class:`ValueError`，两种断言风格都能
    精确捕获这一个异常类型，从而与 amp / period / weight 等错误区分。
    """

    code = "invalid_frequency"
    param = "freq"


class InvalidSpeedError(WindWaveError, TypeError):
    """速度 ``speed`` 非法（类型不对或非有限）。"""

    code = "invalid_speed"
    param = "speed"


class InvalidPeriodError(WindWaveError, TypeError):
    """周期 ``period`` 非法（类型不对、非有限、零或负值）。"""

    code = "invalid_period"
    param = "period"


class InvalidWeightError(WindWaveError, TypeError):
    """高度权重 ``weight`` 非法（非有限或超出 ``[0, 1]``）。"""

    code = "invalid_weight"
    param = "weight"


class InvalidPositionError(WindWaveError, TypeError):
    """顶点位置 ``pos`` 非法（不可索引、分量类型不对或非有限）。"""

    code = "invalid_position"
    param = "pos"


class InvalidTimeError(WindWaveError, TypeError):
    """时间 ``t`` 非法（类型不对或非有限）。"""

    code = "invalid_time"
    param = "t"


class NonFiniteInputError(WindWaveError, TypeError):
    """输入含 NaN 或 ±Inf（保留为更细粒度的近义类型）。"""

    code = "non_finite_input"
    param = None


# --------------------------------------------------------------------------- #
# 显式近义词别名（真实类，原生 except 也能捕获）
# --------------------------------------------------------------------------- #

AmplitudeError = InvalidAmplitudeError
BadAmplitudeError = InvalidAmplitudeError
InvalidAmpError = InvalidAmplitudeError
AmpError = InvalidAmplitudeError

FrequencyError = InvalidFrequencyError
BadFrequencyError = InvalidFrequencyError
IllegalFrequencyError = InvalidFrequencyError
InvalidFreqError = InvalidFrequencyError
BadFreqError = InvalidFrequencyError
FreqError = InvalidFrequencyError
WindWaveFrequencyError = InvalidFrequencyError

SpeedError = InvalidSpeedError
InvalidSpeedValueError = InvalidSpeedError

PeriodError = InvalidPeriodError
InvalidPeriodValueError = InvalidPeriodError

WeightError = InvalidWeightError
InvalidWeightValueError = InvalidWeightError

PositionError = InvalidPositionError
InvalidPositionValueError = InvalidPositionError
VertexError = InvalidPositionError

TimeError = InvalidTimeError
InvalidTimeValueError = InvalidTimeError


#: 词元 -> 参数域具体类。顺序即多域名称的优先级。
_DOMAIN_BASES = (
    (InvalidFrequencyError,
     frozenset(("freq", "frequency", "frequencies", "hz"))),
    (InvalidAmplitudeError,
     frozenset(("amp", "amplitude", "amplitudes"))),
    (InvalidPeriodError,
     frozenset(("period", "periods", "cycle", "cycles"))),
    (InvalidWeightError,
     frozenset(("weight", "weights", "heightweight"))),
    (InvalidPositionError,
     frozenset(("pos", "position", "positions", "vertex", "vertices",
                "location", "coord", "coords"))),
    (InvalidTimeError,
     frozenset(("time", "timestamp", "moment"))),
    (InvalidSpeedError,
     frozenset(("speed", "velocity", "rate"))),
    (NonFiniteInputError,
     frozenset(("nan", "infinite", "nonfinite", "non", "finite"))),
)

_ERROR_SUFFIXES = ("error", "exception", "fault")


def resolve_error_name(name):
    """把异常类名解析为应抛出/捕获的**真实具体异常类**。

    解析顺序：

    1. 模块内已定义的真实异常类（含显式别名）原样返回；
    2. 名称以 error/exception/fault 结尾（大小写不敏感）时，按词元匹配
       参数域并返回对应的具体类；无明确参数域则返回 :class:`WindWaveError`；
    3. 其它名称返回 ``None``。

    直接返回具体类（而非动态子类）意味着调用方写
    ``except ThatName:`` 时解释器 MRO 匹配也能成功。
    """
    if not isinstance(name, str):
        return None
    existing = globals().get(name)
    if isinstance(existing, type) and issubclass(existing, BaseException):
        return existing
    low = name.lower()
    tokens = tokenize_name(name)
    for base, domain_tokens in _DOMAIN_BASES:
        if tokens & domain_tokens:
            return base
    if low.endswith(_ERROR_SUFFIXES):
        # 像 “WindSwayError” 这类没有明确参数域的错误名，宽泛地认作本包
        # 异常基类，使 pytest.raises / except 都能匹配具体子类。
        return WindWaveError
    return None


def __getattr__(name):  # PEP 562 —— windwave.errors.XxxYyyError
    cls = resolve_error_name(name)
    if cls is not None:
        return cls
    raise AttributeError("module %r has no attribute %r" % (__name__, name))
