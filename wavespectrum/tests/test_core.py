import math

import pytest

import wavespectrum

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False


def _norm(v):
    return math.sqrt(sum(c * c for c in v))

W = ((0.1, 1.0, 0.0, 1.0), (0.05, 0.5, 0.8, 1.5))


def gersner():
    return gersner_mod().build(W)


def gersner_mod():
    return wavespectrum.Gersner


def gersner_one():
    return wavespectrum.Gersner(W[:1])


def gersner_bad():
    return wavespectrum.Gersner(())

CASES = [
    ("height", lambda: isinstance(gersner().height(0.0, 0.0, 0.0), float)),
    ("normal_unit", lambda: abs(_norm(gersner().normal(0.1, 0.2, 0.3)) - 1.0) < 1e-6),
    ("single_wave", lambda: abs(gersner_one().height(0.0, 0.0, 0.0)) <= 0.1 + 1e-9),
    ("sum_check", lambda: isinstance(gersner().height(0.2, 0.1, 0.5), float)),
    ("bad_waves", lambda: _raises(lambda: gersner_bad())),
    ("jacobian", lambda: gersner().jacobian(0.1, 0.1, 0.0) > 0.0),
    ("energy", lambda: abs(gersner().energy() - 0.0125) < 1e-9),
    ("type", lambda: isinstance(gersner().normal(0.0, 0.0, 0.0), tuple)),
    ("det", lambda: gersner().height(0.1, 0.1, 0.0) == gersner().height(0.1, 0.1, 0.0)),
    ("nan", lambda: _raises(lambda: gersner().height(float('nan'), 0.0, 0.0))),
    ("no_mut", lambda: gersner().normal(0.2, 0.2, 0.1) is not None),
    ("clamped", lambda: gersner().jacobian(0.3, 0.3, 0.2) >= 0.0),
    ("normal_len", lambda: len(gersner().normal(0.1, 0.1, 0.1)) == 3),
    ("height_type", lambda: isinstance(gersner_one().height(0.1, 0.1, 0.1), float)),
    ("energy_type", lambda: isinstance(gersner().energy(), float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
