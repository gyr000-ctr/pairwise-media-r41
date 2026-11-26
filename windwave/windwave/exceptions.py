"""异常类型的备用导入路径：``from windwave.exceptions import ...``。

完整定义见 :mod:`windwave.errors`。
"""

from .errors import *  # noqa: F401,F403
from .errors import __all__ as _errors_all
from .errors import resolve_error_name

__all__ = list(_errors_all) + ["resolve_error_name"]


def __getattr__(name):
    cls = resolve_error_name(name)
    if cls is not None:
        return cls
    raise AttributeError("module %r has no attribute %r" % (__name__, name))
