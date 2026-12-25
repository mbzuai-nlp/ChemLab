"""HOST2_TOP_FELT (rua/bodies/unitree_g1d_dex3/thing_felt.py): a finger that comes down on top of the step's own free thing stops at the touch."""
import numpy as np
import pytest

from rua.bodies.unitree_g1d_dex3 import thing_felt as TF
from rua.host2 import step_session as SS
from rua.tests.test_thing_felt_1223 import REST, Ses as Ses0

WORDS = "; a finger that comes down on top of such a thing taller than twice its width stops already at the touch (0.1 N, or the thing's own weight where that is more)"
INDEX = "right_hand_index_1_link"


class Ses(Ses0):
    kg = {"vial": 0.002, "vial_cap": 0.0002, "rack": 0.5}

    def felt_mass(self, n):
        return self.kg[n]

    def press(self, up, side=0.0, link=INDEX, on="vial_cap"):
        """the force on the finger: up when it presses down on the thing"""
        self.f[self.si[link], self.obj_names.index(on)] = [side, 0.0, up]


@pytest.fixture
def both(monkeypatch):
    monkeypatch.setenv(TF.ENV, "1")
    monkeypatch.setenv(TF.ENV_TOP, "1")


def test_off_and_alone(monkeypatch):
    for a, b in (("1", "0"), ("0", "1")):
        monkeypatch.setenv(TF.ENV, a)
        monkeypatch.setenv(TF.ENV_TOP, b)
        s = Ses()
        m = TF.start(s)
        assert m is None if a == "0" else m["top"] is None
        s.press(5.0)
        assert TF.look(s, m) is None and WORDS not in TF.manual()


def test_down_on_it_stops_at_the_touch(both):
    s = Ses()
    m = TF.start(s)
    s.press(0.09)
    assert TF.look(s, m) is None                                             # a fingertip hardly feels that
    s.press(0.5, side=0.3)
    msg, f = TF.look(s, m)
    assert f["contact_with"] == "vial" and f["contact_by"] == "right" and f["contact_on"] == "hand_index_1" and f["contact_unit"] == "N" and f["contact_limit"] == 0.1 and f["felt"] == {"mm": 0.0, "deg": 0.0, "above": 0.5}
    assert "came down on vial" in msg and TF.on_it(m, f) and TF.back(s, m, [0]) is True
    line = SS.say(dict(control="move", hand="right", xyz=[0.5, -0.2, 1.0]), dict(f, control="move", status="stopped", reason="contact", message=msg))
    assert "met vial from above with 0.5 N, which no hand holds: it leans 0 deg more than before this motion, and the motion ended there and went back to the touch" in line and "with 0 N" not in line


def test_along_the_wall_or_from_below_is_no_press_from_above(both):
    s = Ses()
    m = TF.start(s)
    for up, side in ((0.74, 1.0), (-3.0, 0.0), (0.0, 5.0)):                  # sliding down a wall (friction 0.75), under the cap's edge, a push
        s.press(up, side)
        assert TF.look(s, m) is None


def test_a_heavy_thing_takes_its_own_weight(both):
    s = Ses()
    s.kg = dict(s.kg, vial=0.4)                                              # a 250 mL bottle: 3.9 N
    m = TF.start(s)
    s.press(3.5)
    assert TF.look(s, m) is None
    s.press(4.2)
    assert TF.look(s, m)[1]["contact_limit"] == pytest.approx(3.93, abs=0.01)


def test_a_finger_that_rests_on_it_can_leave(both):
    s = Ses()
    s.press(1.0)
    m = TF.start(s)
    assert TF.look(s, m) is None
    s.press(1.05)
    assert TF.look(s, m) is None
    s.press(1.2)
    assert TF.look(s, m) is not None


def test_not_in_a_grip_and_not_an_arm_that_is_meant_to_push(both):
    s = Ses(digits={"right": {"thumb": "vial_cap", "index": "vial_cap"}})
    m = TF.start(s)
    assert m is None
    s = Ses()
    m = TF.start(s)
    s.digits = {"right": {"thumb": "vial_cap", "index": "vial_cap"}}         # closed on it in this very motion
    s.press(2.0)
    assert TF.look(s, m) is None
    s = Ses()
    m = TF.start(s)
    m["skip"] = ("right",)
    s.press(2.0)
    assert TF.look(s, m) is None


def test_the_manual_says_it(both):
    assert TF.manual().endswith(REST + WORDS)


def test_both_bodies_have_the_weight():
    import inspect
    from rua.bodies.unitree_h2plus import session as H
    assert "omass" in inspect.getsource(H._Eyes.felt_mass)

    class G:
        pass
    g = G()
    g._rperm, g.rv_obj = [1, 0], type("V", (), {"get_masses": lambda s: np.array([[0.2], [0.1]])})()
    import sys
    sys.modules[G.__module__]._np = np.asarray
    try:
        assert TF._weight_n(g, "a", [0, 1]) == pytest.approx(9.81 * 0.3)
    finally:
        del sys.modules[G.__module__]._np


def test_only_a_slender_thing(both, monkeypatch):
    from types import SimpleNamespace as NS
    from rua.host2 import free_thing as FT
    from rua.skills import _facts as F
    cap = dict(on=True, hi=np.array([0.0, 0.0, 0.932]))
    things = dict(vial=dict(n="s_vial", r=0.0059, base=np.array([0.0, 0.0, 0.9]), top=np.array([0.0, 0.0, 0.9305]), cap=cap),
                  crucible=dict(n="s_crucible", r=0.0225, base=np.array([0.0, 0.0, 0.9]), top=np.array([0.0, 0.0, 0.936]), cap=None))
    monkeypatch.setattr(F, "item", lambda sess, n: things[n])
    monkeypatch.setattr(F, "holder_top", lambda *a, **k: None)
    s = NS(bs=NS())
    for n, slim in (("vial", True), ("crucible", False)):
        FT.tell(s, dict(name=n, held=False, tilt=0.0))
        assert s.bs.felt == "s_" + n and s.bs.felt_slim is slim
    assert FT.slim(s, dict(name="unknown")) is False
    b = Ses()
    b.felt_slim = False
    m = TF.start(b)
    b.press(5.0)
    assert m["top"] is None and TF.look(b, m) is None
    monkeypatch.setenv(TF.ENV_TOP, "0")
    s = NS(bs=NS())
    FT.tell(s, dict(name="vial", held=False, tilt=0.0))
    assert not hasattr(s.bs, "felt_slim")
