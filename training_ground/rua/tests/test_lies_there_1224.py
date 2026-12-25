"""HOST2_LIES_THERE: the middle and the highest point of a thing that lies or slants at its place."""
import inspect
import math

import numpy as np
import pytest

from rua.skills import _facts as F
from rua.skills import _lies_there as LT

REST = [0.451, 0.143, 1.310]


def test_a_syringe_along_its_port(monkeypatch):
    monkeypatch.setenv(LT.ENV, "1")
    mid, high, round_ = LT.of([-1.0, 0.0, 0.0], REST, 0.102, 0.005)
    assert np.allclose(mid, [0.400, 0.143, 1.310]) and high == pytest.approx(0.005) and not round_


def test_the_top_end_down_and_a_slight_slant(monkeypatch):
    monkeypatch.setenv(LT.ENV, "1")
    a = math.radians(105.0)
    mid, high, round_ = LT.of([-math.sin(a), 0.0, math.cos(a)], REST, 0.1, 0.005)              # its top end hangs lower than its base: the base is the highest
    assert mid[2] < REST[2] and high == pytest.approx(0.005 * math.sin(a)) and not round_
    a = math.radians(20.0)
    mid, high, round_ = LT.of([math.sin(a), 0.0, math.cos(a)], REST, 0.1, 0.01)
    assert round_ and high == pytest.approx(0.1 * math.cos(a) + 0.01 * math.sin(a))


def test_off_or_no_axis_is_as_before(monkeypatch):
    monkeypatch.delenv(LT.ENV, raising=False)
    assert LT.of([-1.0, 0.0, 0.0], REST, 0.1, 0.005) is None
    monkeypatch.setenv(LT.ENV, "1")
    assert LT.of(None, REST, 0.1, 0.005) is None


def test_the_place_asks_it():
    s = inspect.getsource(F.place)
    assert "_LT.of(rest_axis(t), rest, d[\"h\"], r) if lies else None" in s and "    if round_:\n        safe(L, space, sess, f\"{cid} standing there\"" in s
