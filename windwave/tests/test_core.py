import math

import pytest

import windwave

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False


def _norm(v):
    return math.sqrt(sum(c * c for c in v))

def _w():
    return windwave.WindWave(0.1, 1.0, 1.0, 2.0)

CASES = [
    ("zero_t", lambda: abs(_w().offset((0.0, 0.0), 0.0, 1.0)) < 1e-9),
    ("bounded", lambda: abs(_w().offset((0.5, 0.5), 0.1, 1.0)) <= 0.1 + 1e-9),
    ("weight_zero", lambda: abs(_w().offset((0.5, 0.5), 0.1, 0.0)) < 1e-12),
    ("period", lambda: abs(_w().offset((0.3, 0.2), 0.0, 1.0) - _w().offset((0.3, 0.2), 2.0, 1.0)) < 1e-9),
    ("continuous", lambda: abs(_w().offset((0.3, 0.2), 0.5, 1.0) - _w().offset((0.301, 0.2), 0.5, 1.0)) < 0.01),
    ("bad_freq", lambda: _raises(lambda: windwave.WindWave(0.1, 0.0, 1.0, 2.0))),
    ("bad_period", lambda: _raises(lambda: windwave.WindWave(0.1, 1.0, 1.0, 0.0))),
    ("bad_amp", lambda: _raises(lambda: windwave.WindWave(0.0, 1.0, 1.0, 2.0))),
    ("type", lambda: isinstance(_w().offset((0.0, 0.0), 0.1, 1.0), float)),
    ("det", lambda: _w().offset((0.1, 0.1), 0.3, 1.0) == _w().offset((0.1, 0.1), 0.3, 1.0)),
    ("nan", lambda: _raises(lambda: _w().offset((float('nan'), 0.0), 0.1, 1.0))),
    ("no_mut", lambda: _w().offset((0.1, 0.1), 0.2, 1.0) is not None),
    ("float", lambda: isinstance(_w().offset((0.2, 0.3), 0.4, 0.5), float)),
    ("weight_range", lambda: _raises(lambda: _w().offset((0.0, 0.0), 0.1, 1.5))),
    ("speed_effect", lambda: _w().offset((0.1, 0.0), 0.3, 1.0) != windwave.WindWave(0.1, 1.0, 2.0, 2.0).offset((0.1, 0.0), 0.3, 1.0)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
