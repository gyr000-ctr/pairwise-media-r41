import math

import pytest

import imposter

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False


def _norm(v):
    return math.sqrt(sum(c * c for c in v))

def _i():
    return imposter.Imposter(8, 10.0)

CASES = [
    ("near_mesh", lambda: _i().use_imposter(5.0, 0.1) is False),
    ("far_imposter", lambda: _i().use_imposter(20.0, 0.1) is True),
    ("cell_range", lambda: 0 <= _i().cell(0.1) < 8),
    ("cell_roundtrip", lambda: abs(_i().cell(_i().angle_of(3)) - 3) < 1e-9),
    ("bad_angles", lambda: _raises(lambda: imposter.Imposter(0, 10.0))),
    ("bad_dist", lambda: _raises(lambda: imposter.Imposter(8, 0.0))),
    ("bad_angle", lambda: _raises(lambda: _i().cell(99.0))),
    ("type", lambda: isinstance(_i().use_imposter(20.0, 0.1), bool)),
    ("det", lambda: _i().cell(0.3) == _i().cell(0.3)),
    ("nan", lambda: _raises(lambda: _i().cell(float('nan')))),
    ("no_mut", lambda: _i().use_imposter(20.0, 0.1) is not None),
    ("area_err", lambda: isinstance(_i().projected_area_error(), float)),
    ("cell_int", lambda: isinstance(_i().cell(0.2), int)),
    ("angle_of", lambda: isinstance(_i().angle_of(2), float)),
    ("float_area", lambda: _i().projected_area_error() >= 0.0),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
