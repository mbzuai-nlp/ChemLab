"""HOST2_SEAT_HEIGHTS: a recap's heights for the cap on the mouth (rua/skills/_seat_levels.py)."""
import types

import pytest

from rua.bodies.unitree_g1d_dex3 import closing as C
from rua.skills import _levels as LV
from rua.skills import _seat_levels as SV


def _scene(z, on, level):
    """copper's cap (46 mm across, 17 tall) with its foot at z"""
    return dict(lo=z, hi=z + 0.017, wide=0.046, rim=None, on=on, level=level)


def test_off_it_says_nothing(monkeypatch):
    monkeypatch.delenv("HOST2_SEAT_HEIGHTS", raising=False)
    assert SV.line(types.SimpleNamespace(), {"cap": {"on": False}}) is None


def test_so_much_of_the_side_lies_between_the_ends():
    row = lambda t, f: {"thumb": (t, -1.0), "index": (f, 0.0), "middle": (f, 1.0)}          # noqa: E731
    assert SV.between_mm(row(-9.0, -7.8), 17.0) == 16                                          # the higher of the two ends counts
    assert SV.between_mm(row(-6.5, -3.0), 17.0) == 12
    assert SV.between_mm(row(-20.0, -18.0), 17.0) == 17                                        # never more than the cap is tall
    assert SV.between_mm(row(9.0, 9.0), 17.0) == 0
    assert SV.between_mm({"thumb": None, "index": (0.0, 0.0)}, 17.0) is None
    assert SV.between_mm({}, 17.0) is None


def test_on_the_mouth_lower_than_on_the_bench():
    mouth, bench = _scene(1.0187, True, lambda d: None), _scene(0.900, False, lambda d: 0.900)
    (rows, none), (lies, _n) = LV.ways(C, mouth), LV.ways(C, bench)
    s = SV.text(C, mouth, rows, none, (bench, lies))
    low = {(w, k): a - 0.5 * (q["lo"] + q["hi"]) for q, r in ((mouth, rows), (bench, lies)) for w, got in r for k, a, _b in got if q is mouth}
    here = {(w, k): a - 0.5 * (bench["lo"] + bench["hi"]) for w, got in lies for k, a, _b in got}
    both = [q for q in low if q in here]
    assert both and all(low[q] <= here[q] + 1e-9 for q in both) and any(low[q] < here[q] - 0.002 for q in both)
    assert "once it is on the mouth" in s and "z 1.027" in s and "of its 17 mm between them; where it lies now not under " in s
    assert "better" not in s and "should" not in s                                             # facts, no advice


def test_with_the_cap_in_a_hand_nothing_of_where_it_lies():
    mouth = _scene(1.0187, True, lambda d: None)
    rows, none = LV.ways(C, mouth)
    assert "where it lies now" not in SV.text(C, mouth, rows, none, None)


@pytest.mark.parametrize("on,axis", [(True, (0.0, 0.0, 1.0)), (False, (1.0, 0.0, 0.0))])
def test_no_line_for_a_cap_that_is_on_or_a_bottle_that_lies(on, axis):
    inner = types.SimpleNamespace(P=lambda n: types.SimpleNamespace(cfg=types.SimpleNamespace(seat_pos=(0.0, 0.0, 0.1))))
    d = {"n": "x", "cap": {"on": on, "h": 0.017, "r": 0.023}, "axis": axis, "r": 0.03, "p": (0.0, 0.0, 0.9)}
    assert SV.scene(types.SimpleNamespace(inner=inner), d) is None


def test_only_for_flat_caps_and_with_the_caps_own_thread_start():
    """27 mm tall: the height made no difference; how much higher the cap stands at its thread start is the lab's number for this cap"""
    inner = types.SimpleNamespace(P=lambda n: types.SimpleNamespace(cfg=types.SimpleNamespace(seat_pos=(0.0, 0.0, 0.1))))
    d = {"n": "x", "cap": {"on": False, "h": 0.027, "r": 0.023}, "axis": (0.0, 0.0, 1.0), "r": 0.03, "p": (0.0, 0.0, 0.9)}
    assert SV.scene(types.SimpleNamespace(inner=inner), d) is None
    mouth = _scene(1.0187, True, lambda d: None)
    rows, none = LV.ways(C, mouth)
    assert "up to 5 mm higher" in SV.text(C, mouth, rows, none, None)
    assert "up to 7 mm higher" in SV.text(C, dict(mouth, start=0.007), rows, none, None)
