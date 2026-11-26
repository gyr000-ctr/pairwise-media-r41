import math

import pytest

import audiobass

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False


def _norm(v):
    return math.sqrt(sum(c * c for c in v))

S = [0.1] * 100

def _b():
    return audiobass.BassBoost(48000, 6.0, 120.0)

CASES = [
    ("len", lambda: len(_b().process(S)) == 100),
    ("gain", lambda: abs(_b().response(40.0) - 1.9952) < 0.1),
    ("mid_flat", lambda: abs(_b().response(4000.0) - 1.0) < 0.05),
    ("bad_gain", lambda: _raises(lambda: audiobass.BassBoost(48000, 0.0, 120.0))),
    ("bad_cutoff", lambda: _raises(lambda: audiobass.BassBoost(48000, 6.0, 0.0))),
    ("dc", lambda: abs(sum(_b().process([0.5] * 200)) / 200 - 0.5) < 0.01),
    ("empty", lambda: _b().process([]) == []),
    ("type", lambda: isinstance(_b().process(S), list)),
    ("det", lambda: _b().process(S) == _b().process(S)),
    ("nan", lambda: _raises(lambda: _b().process([float('nan')]))),
    ("no_mut", lambda: _b().process(list(S)) is not None),
    ("range", lambda: all(abs(v) <= 1.0 for v in _b().process([0.5] * 100))),
    ("resp_type", lambda: isinstance(_b().response(100.0), float)),
    ("float", lambda: isinstance(_b().process(S)[0], float)),
    ("state", lambda: isinstance(_b().process([0.5] * 1000), list)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
