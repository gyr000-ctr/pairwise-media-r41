import math

import pytest

import lodfade

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False


def _norm(v):
    return math.sqrt(sum(c * c for c in v))

def _l():
    return lodfade.LodFade(1.0, 2.0)

CASES = [
    ("sum_one", lambda: abs(sum(_l().weights(1.5)) - 1.0) < 1e-12),
    ("low", lambda: abs(_l().weights(0.5)[0] - 1.0) < 1e-12),
    ("high", lambda: abs(_l().weights(3.0)[1] - 1.0) < 1e-12),
    ("mid", lambda: abs(_l().weights(1.5)[0] - 0.5) < 1e-6),
    ("bad_range", lambda: _raises(lambda: lodfade.LodFade(2.0, 1.0))),
    ("bad_zero", lambda: _raises(lambda: lodfade.LodFade(1.0, 1.0))),
    ("blend", lambda: abs(_l().blend(0.0, 1.0, 1.5) - 0.5) < 1e-6),
    ("blend_low", lambda: abs(_l().blend(0.0, 1.0, 0.5)) < 1e-12),
    ("type", lambda: isinstance(_l().weights(1.5), tuple)),
    ("det", lambda: _l().weights(1.5) == _l().weights(1.5)),
    ("nan", lambda: _raises(lambda: _l().weights(float('nan')))),
    ("no_mut", lambda: _l().blend(0.0, 1.0, 1.2) is not None),
    ("monotone", lambda: _l().weights(1.2)[1] <= _l().weights(1.8)[1]),
    ("blend_type", lambda: isinstance(_l().blend(0.0, 1.0, 1.5), float)),
    ("negative_err", lambda: _raises(lambda: _l().weights(-1.0))),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
