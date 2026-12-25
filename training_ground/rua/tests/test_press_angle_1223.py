"""HOST2_PRESS_ANGLE=1: the closing's reply says how far thumb and fingers press from straight against each other; a number, no advice.  Off: nothing changes."""
import math

import numpy as np
import pytest

from rua.bodies._twohand import press as P
from rua.host2 import step_session as SS


def _v(deg, n=2.0):
    return [n * math.cos(math.radians(deg)), 0.0, n * math.sin(math.radians(deg))]


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setenv("HOST2_PRESS_ANGLE", "1")


@pytest.mark.parametrize("deg", [0, 7, 34, 90, 180])
def test_the_angle_is_the_angle(deg):
    assert P.off_deg([-1.7, 0, 0], [_v(deg)]) == pytest.approx(deg, abs=1e-4)


def test_two_fingers_count_as_their_sum():
    assert P.off_deg([-2, 0, 0], [_v(20), _v(-20)]) == pytest.approx(0, abs=1e-4)
    assert P.off_deg([-2, 0, 0], [_v(20, 3.0), _v(-20, 1.0)]) > 5


def test_a_side_that_does_not_press_gives_no_number():
    assert P.off_deg([0, 0, 0], [_v(0)]) is None and P.off_deg([-1, 0, 0], []) is None


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("HOST2_PRESS_ANGLE", raising=False)
    assert P.outcome("tip", {"thumb": [-1, 0, 0], "index": _v(10)}, 0.3) == {}


def test_only_fingertip_shapes_and_fingers_that_press(on):
    F = {"thumb": [-2, 0, 0], "index": _v(24), "middle": [0.05, 0, 0]}
    assert P.outcome("tip", F, 0.3) == {"press_off_deg": 24, "press_by": ["index"]}
    assert P.outcome("power", F, 0.3) == {} and P.outcome("open", F, 0.3) == {}


def _g1(shape="tip", grip="vial"):
    from rua.bodies.unitree_g1d_dex3.session import Session
    s = object.__new__(Session)
    s.obj_names, s.shape = ["vial", "vial_cap", "rack"], {"left": shape, "right": "open"}
    s.finger_links = {"left": {"thumb": ["t2", "t1"], "index": ["i1"], "middle": ["m1"]}}
    s.si = {n: i for i, n in enumerate(("t2", "t1", "i1", "m1"))}
    s.f_mat = np.zeros((4, 3, 3))
    s.f_mat[0, 0], s.f_mat[2, 1] = [-1.0, 0, 0], _v(30, 1.0)          # the thumb on the glass, the index on its cap: one thing
    s.f_mat[2, 2] = [0, 9, 0]                                          # the index leans on the rack too: not the thing it holds
    s.gripped, s.fitted = (lambda side: grip), (lambda name: ())
    return s


def test_g1d_reads_its_own_contact_table(on):
    assert _g1().press_angle("left") == {"press_off_deg": 30, "press_by": ["index"]}
    assert _g1(grip=None).press_angle("left") == {} and _g1(shape="power").press_angle("left") == {}


def test_g1d_off_does_not_even_ask(monkeypatch):
    monkeypatch.setenv("HOST2_PRESS_ANGLE", "0")
    s = _g1()
    s.gripped = lambda side: pytest.fail("asked")
    assert s.press_angle("left") == {}


def test_h2plus_reads_its_own_contact_table(on):
    from rua.bodies.unitree_h2plus import spec as HS
    from rua.bodies.unitree_h2plus.session import Session
    s = object.__new__(Session)
    s.onames, s.gripped, s.hand = ["vial"], {"left": "vial"}, {"left": {"shape": "nip", "value": -1.0}}
    s.cl = {("left", f): [i] for i, f in enumerate(HS.FINGERS)}
    s.mat = np.zeros((len(HS.FINGERS), 1, 3))
    k = list(HS.FINGERS)
    s.mat[k.index("thumb"), 0], s.mat[k.index("index"), 0] = [-1.0, 0, 0], _v(12, 1.0)
    s._piece = lambda name: (name,)
    assert s.press_angle("left") == {"press_off_deg": 12, "press_by": ["index"]}


def test_words_are_a_number_and_no_advice():
    w = P.words({"press_off_deg": 24, "press_by": ["index", "middle"]})
    assert w == "; the thumb and the index and middle fingers press 24 deg from straight against each other"
    assert P.words({}) == "" and not any(x in w for x in ("should", "try", "better", "pitch", "slip", "limit"))


def test_the_reply_line():
    a = {"control": "hand", "hand": "left", "shape": "tip", "value": -1}
    o = {"status": "stopped", "reason": "contact", "holding": "vial_2ml_3", "fingers_stopped": {"thumb": True, "index": True}, "measured_opening_m": 0.012, "hands": {"left": {"holding": "vial_2ml_3"}}}
    was = SS.say(a, dict(o))
    now = SS.say(a, dict(o, press_off_deg=24, press_by=["index"]))
    w = "; the thumb and the index finger press 24 deg from straight against each other"
    assert w not in was and now.replace(w, "") == was and "holding vial_2ml_3" + w in now
