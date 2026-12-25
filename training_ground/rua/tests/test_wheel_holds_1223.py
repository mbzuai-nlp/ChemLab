"""HOST2_WHEEL_HOLDS: how far the arm goes round with a valve's wheel in each clear hold.  The degrees are those of the robot's own model; run4's simulator refused the same turns with
"the joints allow 4 deg" (right hand, fingers left, palm down, toward open, 7 of 7)."""
import re
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rua.bodies.unitree_g1d_dex3 import closing as CL
from rua.bodies.unitree_g1d_dex3 import follow as FO
from rua.bodies.unitree_g1d_dex3 import spec as S
from rua.host2 import first_text as FT
from rua.host2 import hand_words as HW
from rua.skills.valve import facts as VF
from rua.skills.valve import holds as HO
from rua.tests.test_doors6_1223 import ses  # noqa: F401 - the robot's model without a simulator

WHEEL = [0.566, 0.0, 1.617]                              # the Parr's nitrogen wheel as run4's facts give it


def rows(*holds):
    out = []
    for h, f, m, sh in holds:
        q = HW.orientation({"fingers": f, "palm": m}, [0, 0, 0, 1.0])
        out.append((h, f, m, HW.shift(WHEEL, q, CL.of_hand(CL.grip_from_point(sh), h), -1.0), q, sh, 0.1))
    return out


def sess_of(follows, room=lambda *a: {"room": True, "part": None}):
    return NS(ad=NS(follows=follows, stands_so=room), bs=None)


def test_nothing_is_said_or_asked_without_the_switch(monkeypatch):
    s = sess_of(lambda *a: 1 / 0)
    for v in (None, "0", ""):
        monkeypatch.delenv("HOST2_WHEEL_HOLDS", raising=False) if v is None else monkeypatch.setenv("HOST2_WHEEL_HOLDS", v)
        assert not HO.on() and HO.line(s, WHEEL, rows(("right", "left", "down", "power")), True) == []


@pytest.mark.parametrize("opens", [True, False])
def test_the_side_holds_turn_one_way_only(monkeypatch, ses, opens):  # noqa: F811
    monkeypatch.setenv("HOST2_WHEEL_HOLDS", "1")
    monkeypatch.setenv("HOST2_TURN_SENSE", "1")
    ses.M = {h: np.array(S.PALM_IN_HAND[h]) for h in ("left", "right")}
    s = sess_of(lambda bs, h, xyz, R, c, k, a: FO.follow_deg(ses, h, xyz, R, c, k, a))
    (t,) = HO.line(s, WHEEL, rows(("left", "right", "down", "power"), ("right", "left", "down", "power")), opens)
    d = {m[1]: int(m[2]) for m in re.finditer(r"(left|right) hand, fingers \w+, palm down: (\d+) deg", t)}
    good, bad = ("left", "right") if opens else ("right", "left")
    assert d[good] == 90 and d[bad] <= 10 and t.index(f"{good} hand") < t.index(f"{bad} hand")
    assert ("round with it counter-clockwise seen from above (about [0, 0, 1] a positive" in t) == opens and ("round with it clockwise" in t) != opens


def test_no_room_no_reach_no_such_body(monkeypatch):
    monkeypatch.setenv("HOST2_WHEEL_HOLDS", "1")
    seen = rows(("left", "right", "down", "power"), ("right", "left", "down", "power"), ("right", "left", "down", "pinch"))
    asked = []
    s = sess_of(lambda bs, h, *a: asked.append(h) or (None if h == "left" else 40.0), lambda *a: {"room": False, "part": "head_link"})
    (t,) = HO.line(s, WHEEL, seen, True)
    assert asked == ["left", "right"] and t.endswith("counted): right hand, fingers left, palm down: none (the robot's head has no room there).")
    assert HO.line(sess_of(lambda *a: None), WHEEL, seen, True) == [] and HO.line(NS(ad=NS(), bs=None), WHEEL, seen, True) == []


def test_the_first_message_puts_it_behind_the_clear_ways():
    assert FT.WHEEL_HOLDS == HO.BEGIN
    ways = ("- With its grip point at the wheel's middle a hand touches nothing else there when it is turned so: fingers right, palm down (left hand): power open 90 to 177 mm. "
            "Turned so it does touch something, however far open: fingers forward, palm left (tried: pinch open 40 to 126 mm).")
    ls = ["- The handwheel on top of c: 60 mm across", "- It stands at 90 deg now.", "- Free space around the wheel: 1", ways, "- " + HO.BEGIN + "how far ..: left hand: 90 deg."]
    out = FT._clear(list(ls), {})
    assert [l[:24] for l in out] == [ls[0][:24], "- With its grip point at", ls[4][:24], ls[1][:24], ls[2][:24]] and len(out) == 5


def test_the_facts_ask_for_the_steps_own_sense(monkeypatch):
    from rua.skills import _facts as AF
    got = []
    monkeypatch.setattr(AF, "valve", lambda s, c, a: ["one", "two"])
    monkeypatch.setattr(VF, "_fits", lambda s, cid, opens: got.append(opens) or [])
    for ctx in (None, {}, {"sense": 1}, {"sense": -1}):
        VF.short_facts(None, ctx, ["c"])
    assert got == [True, True, True, False]
