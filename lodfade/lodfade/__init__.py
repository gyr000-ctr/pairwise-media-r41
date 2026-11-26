from . import core as _core
from .core import *  # noqa: F401,F403

# 把 core 中所有公开名字（含各类命名别名）提升到 lodfade 顶层
for _name in dir(_core):
    if not _name.startswith("_"):
        globals()[_name] = getattr(_core, _name)

__version__ = _core.__version__
__all__ = [_n for _n in dir(_core) if not _n.startswith("_")] + ["__version__"]
