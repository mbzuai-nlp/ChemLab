"""HOST2_POUR_CLEAR (rua/skills/pour/more.py, rua/bodies/unitree_g1d_dex3/tilt_clear.py): the line of a pour counts what stands beside the receiver, and names no way because a vessel
happens to hang that way."""
import json
import math
import re
import sys
import types
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rua.skills.pour import more as PM
from rua.tests.test_pour_more_1223 import LITRE, TUBE, line, pc, reading, turned, world      # noqa: F401 - pc is a fixture

PUMP = "vacuubrand_pc3001_vario_select_01"


def body(monkeypatch, free, clear=True):
    """A body whose joints give every turn; toward -y (about +x) its left wrist meets the pump after `free` deg."""
    room, asked = types.ModuleType("a_body.tilt_room"), []
    room.reach = lambda bs, side, about, c, deg: deg
    pkg = types.ModuleType("a_body")
    pkg.__path__ = []
    monkeypatch.setitem(sys.modules, "a_body", pkg)
    monkeypatch.setitem(sys.modules, "a_body.tilt_room", room)
    if clear:
        mod = types.ModuleType("a_body.tilt_clear")

        def reach(bs, side, about, c, deg):
            asked.append((tuple(np.round(about, 2)), round(deg, 1)))
            m = about[0] > 0.9 and deg > free
            return {"deg": free if m else deg, "joints": deg, "part": "left_wrist_pitch" if m else None, "thing": PUMP if m else None}

        mod.reach = reach
        monkeypatch.setitem(sys.modules, "a_body.tilt_clear", mod)
    else:
        monkeypatch.setitem(sys.modules, "a_body.tilt_clear", None)
    return type("S", (), {"__module__": "a_body.session"})(), asked


def the_line(pc, monkeypatch, lean, bs, about=(1, 0, 0)):      # noqa: F811
    s = world(pc, monkeypatch, TUBE, (0.5, 0.0, 1.1), turned(about, lean))
    s.bs = bs
    return line(s, reading(10.0, 10.0))


def on(monkeypatch, *names, off=()):
    for n in names:
        monkeypatch.setenv(n, "1")
    for n in off:
        monkeypatch.setenv(n, "0")


def test_upright_the_four_ways_with_the_pump(pc, monkeypatch):      # noqa: F811
    on(monkeypatch, "HOST2_POUR_FACTS", "HOST2_POUR_ROOM", "HOST2_POUR_CLEAR")
    bs, asked = body(monkeypatch, 43.0)
    t = the_line(pc, monkeypatch, 0.0, bs)
    assert re.search(r"it forward to \d+ deg and more, to the right to 43 deg \(there the left wrist[a-z ]* meets " + PUMP + r"\), to the left to \d+ deg and more, back to \d+ deg and more "
                     r"\(what stands there now counted, without what the hand holds\)", t), t
    assert "joints alone" not in t and "deg (upright: a turn about [0, 1, 0] leans its mouth forward, by a negative angle back; about [1, 0, 0] to the right, by a negative angle to the left)" in t
    assert len(asked) == 4


def test_an_empty_vessel_is_told_no_way(pc, monkeypatch):      # noqa: F811
    """next_g4's rehearsal, 23:37, lab 1 k 273: after 2 of 2 mL the line went on "leans it forward to 2 deg and more, to the right to 2 deg and more, .."."""
    on(monkeypatch, "HOST2_POUR_FACTS", "HOST2_POUR_ROOM", "HOST2_POUR_CLEAR")
    bs, asked = body(monkeypatch, 43.0)
    s = world(pc, monkeypatch, TUBE, (0.5, 0.0, 1.1), turned((1, 0, 0), 0.0))
    s.bs = bs
    t = line(s, dict(reading(10.0, 10.0), left_in_source_ml=0.0, into_opening_ml=10.0))
    assert "10 of 10 mL" in t and "arm leans it" not in t and not asked, t


def test_nearly_upright_no_way_is_named(pc, monkeypatch):      # noqa: F811
    """run4: 'tilted 3.6 deg toward [-0.34, -0.94, 0.00] (a positive turn about [0.94, -0.34, 0.00] leans it further that way)' and the first turn went 93 deg about just that, into the pump."""
    on(monkeypatch, "HOST2_POUR_FACTS", "HOST2_POUR_ROOM", off=("HOST2_POUR_CLEAR",))
    bs, _ = body(monkeypatch, 43.0)
    assert "deg toward [" in the_line(pc, monkeypatch, 10.0, bs)
    on(monkeypatch, "HOST2_POUR_CLEAR")
    for lean in (3.6, 10.0, 14.0):
        t = the_line(pc, monkeypatch, lean, bs)
        assert "toward [" not in t and "(nearly upright: a turn about" in t and "to the right to" in t, t
        right = float(re.search(r"to the right to (\d+) deg", t)[1])
        assert abs(right - (43.0 + lean)) < 1.0                      # it hangs to the right already: 43 deg of turn from there
    assert "deg toward [" in the_line(pc, monkeypatch, 16.0, bs)     # a vessel that is being poured: its own way, as before


def test_a_turn_from_a_lean_is_reckoned_on_the_vessel(monkeypatch):
    rot = lambda a, th, v: v * math.cos(th) + np.cross(a, v) * math.sin(th) + a * (a @ v) * (1 - math.cos(th))      # noqa: E731
    for lean_to, lean in ((0.3, 0.0), (0.3, 12.0), (2.0, 14.0), (-2.5, 8.0)):
        v = np.array([math.sin(math.radians(lean)) * math.cos(lean_to), math.sin(math.radians(lean)) * math.sin(lean_to), math.cos(math.radians(lean))])
        for _n, h in PM.WAYS:
            about = np.array([-h[1], h[0], 0.0])
            deg, to = PM.by_turn(v, about, 95.0)
            for x in (20.0, 50.0, deg):
                w = rot(about, math.radians(x), v)
                assert abs(math.degrees(math.acos(w[2])) - to(x)) < 1e-6
            assert abs(to(deg) - 95.0) < 1e-6 and 75.0 < deg < 115.0


def test_leaned_already_the_way_and_the_two_others_say_what_is_met(pc, monkeypatch):      # noqa: F811
    on(monkeypatch, "HOST2_POUR_FACTS", "HOST2_POUR_ROOM", "HOST2_POUR_WAYS", "HOST2_POUR_CLEAR")
    bs, _ = body(monkeypatch, 5.0)
    t = the_line(pc, monkeypatch, 30.0, bs)
    assert re.search(r"it further that way to 35 deg \(there the left wrist[a-z ]* meets " + PUMP + r"\), turned \d+ deg about \[", t) and "what stands there now counted" in t, t
    bs, _ = body(monkeypatch, 500.0)
    t = the_line(pc, monkeypatch, 30.0, bs)
    assert "further that way to" in t and "and more (what stands there" in t and "meets" not in t


def test_off_and_a_body_without_it(pc, monkeypatch):      # noqa: F811
    on(monkeypatch, "HOST2_POUR_FACTS", "HOST2_POUR_ROOM", "HOST2_POUR_WAYS", off=("HOST2_POUR_CLEAR",))
    bs, asked = body(monkeypatch, 43.0)
    old = [the_line(pc, monkeypatch, x, bs) for x in (0.0, 3.6, 30.0)]
    assert not asked and all("(the joints alone, nothing in the way counted)" in t for t in old)
    monkeypatch.setenv("HOST2_POUR_ROOM", "0")
    monkeypatch.setenv("HOST2_POUR_CLEAR", "1")
    assert "arm leans it " not in the_line(pc, monkeypatch, 0.0, bs) and not asked       # (it is a part of the room's line)
    monkeypatch.setenv("HOST2_POUR_ROOM", "1")
    bs, _ = body(monkeypatch, 43.0, clear=False)
    assert "(the joints alone, nothing in the way counted)" in the_line(pc, monkeypatch, 0.0, bs)


def test_the_reading_goes_over_the_wire(pc, monkeypatch):      # noqa: F811
    on(monkeypatch, "HOST2_POUR_FACTS", "HOST2_POUR_ROOM", "HOST2_POUR_CLEAR")
    bs, _ = body(monkeypatch, 43.0)
    s = world(pc, monkeypatch, TUBE, (0.5, 0.0, 1.1), turned((1, 0, 0), 3.6))
    s.bs = bs
    d = PM.now(s, reading(10.0, 10.0), "right")
    back = json.loads(json.dumps(d))
    assert PM.room_words(back["room"], "right") == PM.room_words(d["room"], "right") and PM.lean_words(back["lean"], "4") == PM.lean_words(d["lean"], "4")


# ---- the body's own reckoning

class Scene:
    """Two links of the arm and two things of the room; the second link comes 1 mm a pose nearer to the pump."""

    def __init__(self, at0):
        self.lf, self.own, self.links, self.at0 = np.array([-1, 0, 2]), np.array([False, False, True]), ["pelvis_link", "left_elbow_link", "left_wrist_pitch_link"], at0

    def pairs(self, Q):
        D = np.full((len(Q), 3, 3), 0.05)
        D[:, 0, :] = -0.5                    # a link that does not move: never asked
        D[:, :, 2] = -0.5                    # the robot's own: never asked
        D[:, 2, 1] = self.at0 - 0.001 * np.arange(len(Q))
        D[:, 1, 0] = -0.004                  # what the elbow leans on where it stands now
        return D


@pytest.mark.parametrize("at0,deg", ((0.0105, 11.0), (-0.004, 2.0), (0.5, 40.0)))
def test_what_is_met_first(monkeypatch, at0, deg):
    from rua.bodies.unitree_g1d_dex3 import nearstart as NB, tilt_clear as TC

    sc = Scene(at0)
    f = NS(picture=lambda js, q, root: (None, sc), thing=lambda _sc, j: ("bench", PUMP, "me")[j])
    monkeypatch.setattr(TC.AW, "finder", lambda ses: f)
    monkeypatch.setattr(NB, "_in_hand", lambda *_a: np.zeros(3, bool))
    ses = NS(qdict=lambda q=None: {"a": 0.0}, root_R=np.eye(3), root_p=np.zeros(3))
    r = TC._met(ses, "left", ["a"], {"a": 0.0}, np.linspace(0, 1, 41)[:, None], 40.0)
    if deg == 40.0:
        assert r == {}
    else:
        assert r["part"] == "left_wrist_pitch" and r["thing"] == PUMP and abs(r["deg"] - deg) < 1.01
