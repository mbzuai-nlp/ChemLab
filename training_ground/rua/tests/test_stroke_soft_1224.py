"""HOST2_STROKE_SOFT: the thumb's stroke of actuate a third as deep on the G1-D: the tool has no plunger that gives way, the push went across its body and turned it in the pinch."""
import numpy as np
import pytest

from rua.bodies.unitree_g1d_dex3 import manual as MA, session as SM, spec as S

ORDER = ("thumb_0", "thumb_1", "thumb_2", "middle_0", "middle_1", "index_0", "index_1")


def _stroke(side):
    s = object.__new__(SM.Session)
    s.J = {f"{side}_hand_{j}_joint": i for i, j in enumerate(ORDER)}
    s.tgt = np.array([S.shape_joint_q(side, "power", 0.4)[n] for n in s.J])
    s.lo, s.hi, t0, seen = np.full(7, -3.0), np.full(7, 3.0), s.tgt.copy(), []
    s._step = lambda n=1: seen.append(s.tgt.copy())
    s.finger_force = lambda sd: {"thumb": 1.0, "index": 0.5, "middle": 0.5}
    s.gripped = lambda sd: "pipette"
    r = s.thumb_stroke(side, 60)
    return r, np.abs(np.array(seen) - t0).max(0), np.allclose(s.tgt, t0)


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("v,deep", [("0", 0.125), ("1", 0.042)])
def test_depth_of_the_stroke(monkeypatch, side, v, deep):
    monkeypatch.setenv("HOST2_STROKE_SOFT", v)
    r, D, back = _stroke(side)
    assert back and r["steps"] == 60 and r["thumb_peak_n"] == 1.0
    assert np.allclose(D[1:3], deep, atol=0.002) and np.allclose(np.delete(D, [1, 2]), 0.0)


def test_off_is_the_default(monkeypatch):
    monkeypatch.delenv("HOST2_STROKE_SOFT", raising=False)
    assert S.thumb_press_rad() == S.THUMB_PRESS_RAD == 0.125


@pytest.mark.parametrize("v,word", [("0", "0.125 rad"), ("1", "0.042 rad")])
def test_the_manual_names_the_depth_that_runs(monkeypatch, v, word):
    monkeypatch.setenv("HOST2_STROKE_SOFT", v)
    assert f"{MA.numbers()['th_rad']:.3f} rad" == word


def test_the_manual_says_what_the_press_in_force_does(monkeypatch):
    for v, w, no in (("0", "the tip is 1 to 4 mm from where it stood with the hand on the handle, 3 to 6 mm with the hand on the shaft", "0 to 2 mm"),
                     ("1", "the tip is 0 to 2 mm from where it stood with the hand on the handle, 2 to 3 mm with the hand on the shaft", "1 to 4 mm")):
        monkeypatch.setenv("HOST2_STROKE_SOFT", v)
        t = MA.short("pipette")["robot"]
        assert w in t and no + " from where it stood" not in t
