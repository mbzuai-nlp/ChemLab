"""HOST2_TURN_KEEPS (turn(regrip=True) does not let go of what only this hand carries), HOST2_TURN_SENSE (the texts name the sign of a turn), HOST2_CAP_START_AT (the hand's place in a recap's
first message)."""
import math
import types

import numpy as np
import pytest

from rua.bodies.unitree_g1d_dex3 import regrip as RG
from rua.host2 import turn_words as TW
from rua.tests.test_last_degrees_1223 import SIDE, _ses as _fake, _turn

CAP = "jar_cap"


def _ses(monkeypatch, lo, hi, holding=None, thread=None, held=CAP):
    ses, did = _fake(monkeypatch, lo, hi)
    ses.gripped, ses.holding = (lambda s: held), (lambda s: holding)
    if thread is not None:
        ses.cap_on_thread = lambda c: thread
    return ses, did


def test_a_loose_cap_in_the_air_is_not_let_go(monkeypatch):
    """run3: the held start's hand stands at the end of its arc the way the model turned (room 0): the hand opened at once 30 mm over the mouth and the cap fell"""
    monkeypatch.setenv("HOST2_TURN_KEEPS", "0")
    r = _turn(_ses(monkeypatch, -124.0, 0.0, holding=CAP, thread=False)[0], 450)
    assert "fingers" in _ses(monkeypatch, -124.0, 0.0)[1] or r["grips"] > 1
    monkeypatch.setenv("HOST2_TURN_KEEPS", "1")
    ses, did = _ses(monkeypatch, -124.0, 0.0, holding=CAP, thread=False)
    r = _turn(ses, 450)
    assert "fingers" not in did and r["reason"] == "joint_limit" and f"nothing but this hand carries {CAP}: it was not opened to grip again" in r["message"], (r, did)
    ses, did = _ses(monkeypatch, -124.0, 0.0, holding=CAP, thread=False)
    r = _turn(ses, -450)                                                  # the other way: one grip's worth, then it says so
    assert did == [-124.0] and r["reason"] == "joint_limit" and abs(r["turned_deg"] + 124) < 1 and "turns the hand no further that way in one grip" in r["message"], (r, did)


def test_what_a_stroke_met_is_said_first():
    """"the elbow met mt_xpr204e with 20 N" stood nowhere, the call said joint_limit"""
    met = "the left arm's elbow met mt_xpr204e with 20 N, 20 deg into the 90 deg turn"
    for last in ({"status": "stopped", "reason": "contact", "message": met}, {"status": "stopped", "reason": "contact", "msg": met}):          # the two bodies' own outcomes
        assert RG.kept_words("left", "vial", last) == ("contact", met + "; nothing but this hand carries vial: it was not opened to grip again")
    for last in (None, {"status": "reached", "message": "reached: 0.1 mm"}):
        assert RG.kept_words("left", "vial", last)[0] == "joint_limit" and "0.1 mm" not in RG.kept_words("left", "vial", last)[1]


@pytest.mark.parametrize("why", ["on its thread", "own bottle off", "not held, only gripped", "0"])
def test_everything_else_regrips_as_before(monkeypatch, why):
    monkeypatch.setenv("HOST2_TURN_KEEPS", "0" if why == "0" else "1")
    kw = {"on its thread": dict(holding=CAP, thread=True), "own bottle off": dict(holding=CAP), "not held, only gripped": dict(holding=None, thread=False), "0": dict(holding=CAP, thread=False)}[why]
    ses, did = _ses(monkeypatch, -20.0, 25.0, **kw)
    r = _turn(ses, 100)
    assert r["status"] == "reached" and did == [25.0, "fingers", -45.0, "fingers", 45.0, "fingers", -33.0, "fingers", 30.0], (r, did)


def test_a_vessel_in_the_hand_is_not_let_go(monkeypatch):
    monkeypatch.setenv("HOST2_TURN_KEEPS", "1")
    ses, did = _ses(monkeypatch, -20.0, 25.0, holding="beaker", held="beaker")
    assert _turn(ses, 100)["reason"] == "joint_limit" and "fingers" not in did
    assert _turn(_ses(monkeypatch, -20.0, 25.0, held="handwheel")[0], 100)["status"] == "reached"      # a valve's wheel, a knob: carried by the room


def test_h2_plus_the_same(monkeypatch):
    H = pytest.importorskip("rua.tests.test_h2plus_1222")
    from rua.bodies.unitree_h2plus import regrip as R2
    a = {"hand": H.H, "axis": [0, 0, 1], "angle_deg": 450.0, "speed_deg_s": 60.0}
    for on, held, regrips in (("0", "x_cap", True), ("1", "x_cap", False), ("1", None, True)):
        monkeypatch.setenv("HOST2_TURN_KEEPS", on)
        ses = H._gripping()
        ses.gripped[H.H], ses.holding[H.H], ses.cap_on_thread = "x_cap", held, lambda c: False
        n, drive = [], ses._drive_fingers

        def fingers(*q, **k):
            n.append(1)
            r = drive(*q, **k)
            ses.gripped[H.H] = ses.gripped[H.H] and "x_cap"
            return r
        ses._drive_fingers = fingers
        r = R2.turn(ses, dict(a), 0.0)
        assert bool(n) is regrips, (on, held, r)
        if not regrips:
            assert r["reason"] == "joint_limit" and "it was not opened to grip again" in r["message"], r


def test_the_sign_in_the_texts(monkeypatch):
    from rua.bodies.unitree_g1d_dex3 import manual as GM
    from rua.bodies.unitree_h2plus import manual as HM
    from rua.host2 import manual as M
    for m in (GM, HM):
        for cls in ("recap", "uncap", "valve", "regulator", "pick"):
            monkeypatch.setenv(TW.SENSE, "0"), monkeypatch.setenv(TW.KEEPS, "0")
            c = M.brief(m.short(cls)["controls"], cls)
            assert TW.tool(c) == c and TW.way(True) == TW.way(False) == ""
            monkeypatch.setenv(TW.SENSE, "1")
            t = TW.tool(c)
            assert {k for k in c if t[k] != c[k]} == {"turn"} and t["turn"].replace(": about [0, 0, 1] + is counter-clockwise seen from above, - clockwise", "") == c["turn"], (m.__name__, cls)
            monkeypatch.setenv(TW.KEEPS, "1")
            assert ("does not let go of" in TW.tool(c)["turn"]) is ("grips again and goes on." in c["turn"]), (m.__name__, cls)
    assert TW.way(True) == " (about [0, 0, 1] a positive angle_deg)" and TW.way(False, [-1.0, 0.0, 0.0]) == " (about [-1.0, 0.0, 0.0] a negative angle_deg)"


def test_the_convention_is_the_controllers():
    from rua.bodies.unitree_g1d_dex3 import kin
    R = kin.rotvec_to_mat(np.array([0.0, 0.0, math.radians(90.0)]))                                      # the arc's own (regrip._Arc turns by rotvec_to_mat(axis * angle))
    assert np.allclose(R @ np.array([1.0, 0.0, 0.0]), [0.0, 1.0, 0.0])                                 # + about up: x goes to y: counter-clockwise seen from above


def test_the_first_message_names_the_hands_place(monkeypatch):
    from rua.skills import _facts as F, _now as NW
    from rua.skills.recap import reward as RW
    asked = []
    monkeypatch.setattr(F, "holder", lambda s, n: "right" if n == "jar_cap" else None)
    monkeypatch.setattr(F, "model_xyz", lambda s, h: [0.503, -0.055, 1.056])
    monkeypatch.setattr(RW, "seat", lambda inner, n: ([0.5, 0.0, 1.9], None))
    monkeypatch.setattr(NW, "cap_hand_at", lambda s, h, c, up, seat, cfg: asked.append((h, seat)) or ([0.503, -0.055, 1.031], None))
    d = {"n": "jar", "axis": [0, 0, 1], "cap": {"p": [0, 0, 0], "axis": [0, 0, 1], "on": False}}
    s = types.SimpleNamespace(inner=None)
    assert F.start_at_line(s, d, None) == ("The cap is not on the thread now: it stands on the thread start once the right hand is at [0.503, -0.055, 1.031], turned as now, which is [+0.000, +0.000, -0.025] from where "
                                           "that hand is.") and asked == [("right", [0.5, 0.0, 1.9])]
    monkeypatch.setattr(NW, "cap_hand_at", lambda *a: ([0.5, 0.0, 1.0], [0, 15, 0]))
    assert "it stands on the thread start, upright, once the right hand is at [0.5, 0.0, 1.0], ypr [0, 15, 0], which is [-0.003, +0.055, -0.056] from" in F.start_at_line(s, d, None)
    monkeypatch.setattr(NW, "cap_hand_at", lambda *a: ([0.503, -0.055, 1.055], None))
    assert F.start_at_line(s, d, None) is None                                                      # it is there
    monkeypatch.setattr(NW, "cap_hand_at", lambda *a: None)
    assert F.start_at_line(s, d, None) is None and F.start_at_line(s, dict(d, cap=dict(d["cap"], on=True)), None) is None
    monkeypatch.setattr(F, "holder", lambda s, n: None)
    assert F.start_at_line(s, d, None) is None


def test_the_target_line_says_that_the_cap_is_not_there_yet(monkeypatch):
    from rua.skills import _facts as F, _now as NW
    from rua.tests.test_cap_hand_at_1223 import D
    q = dict(D, hand_at=[0.494, -0.055, 1.032], hand_ypr=None)
    monkeypatch.setattr(F, "CAP_START_AT", False)
    old = NW._t_cap(dict(q))
    monkeypatch.setattr(F, "CAP_START_AT", True)
    a, b = "it stands on the thread start with the right hand at", "it is not on the thread now: it stands on the thread start once the right hand is at"
    assert a in old and NW._t_cap(dict(q)) == old.replace(a, b)
    assert NW._t_cap(dict(q, to_seat=[0.001, 0.0, -0.006])) .count(a) == 1                          # it is there
