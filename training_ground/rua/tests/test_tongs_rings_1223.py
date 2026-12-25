"""rua/host2/tongs_rings.py: a loop box as four bars along its outline."""
import importlib

import pytest

TR = importlib.import_module("rua.host2.tongs_rings")


def test_the_outline_stays_and_the_hole_is_free():
    b = TR.bars((0.42105, -0.0175, 0.0), (0.0579, 0.035, 0.0065))
    assert len(b) == 4
    lo = [min(c[i] - s[i] / 2 for _n, c, s in b) for i in range(3)]
    hi = [max(c[i] + s[i] / 2 for _n, c, s in b) for i in range(3)]
    assert lo == pytest.approx([0.3921, -0.035, -0.00325]) and hi == pytest.approx([0.45, 0.0, 0.00325])
    for _n, c, s in b:                                    # no bar reaches into the hole 44.9 x 22 mm round the loop's middle
        assert abs(c[0] - 0.42105) + 1e-9 >= 0.0449 / 2 + s[0] / 2 or abs(c[1] + 0.0175) + 1e-9 >= 0.022 / 2 + s[1] / 2


def test_the_bars_have_the_box_volume_less_the_hole():
    size = (0.0579, 0.035, 0.0065)
    v = sum(s[0] * s[1] * s[2] for _n, _c, s in TR.bars((0, 0, 0), size))
    assert v == pytest.approx((size[0] * size[1] - 0.0449 * 0.022) * size[2])


def test_a_box_too_small_for_a_hole_stays():
    assert TR.bars((0, 0, 0), (0.012, 0.035, 0.0065)) == []


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("HOST2_TONGS_RINGS", raising=False)
    assert not TR.on()
