"""HOST2_POUR_ONE_GRIP: turn(regrip=True) of the hand that holds a pour's open vessel is carried out as the plain turn (run6, slot 10, k 277: 0 of 95 deg, then the hand opened over the funnel and the flask fell)."""
import re
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from rua.skills.pour import closed as CL, more as PM

A = {"control": "turn", "hand": "right", "axis": [-1, 0, 0], "angle_deg": 95.0, "regrip": True}
GRIP = [0.655, 0.0, 1.294]          # the middle between the pads


def sess(held="flask", closed=False, monkeypatch=None):
    monkeypatch.setenv("HOST2_POUR_FACTS", "1")
    monkeypatch.setenv("HOST2_POUR_ONE_GRIP", "1")
    monkeypatch.setattr(CL, "closed", lambda inner, n: closed)
    return NS(ctx={"container": "flask", "pour_watch": NS(src="flask")}, inner=None, bs=None, ad=NS(gripped=lambda bs, h: held, observe=lambda bs: {"hands": {"right": {"xyz": [0.60, 0.01, 1.30], "grip_xyz": GRIP}}}))


def test_the_vessel_that_is_poured_from(monkeypatch):
    s = sess(monkeypatch=monkeypatch)
    b = PM.one_grip(s, A)
    assert b == dict(A, regrip=False, center=GRIP) and A["regrip"] is True and "center" not in A
    monkeypatch.delenv("HOST2_POUR_ONE_GRIP")
    assert PM.one_grip(s, A) is A


def test_the_same_centre_as_the_plain_turn(monkeypatch):
    """the driver gives a plain turn the middle between the pads as its centre and a turn with regrip none: the body then goes round the hand's own point, 50 to 80 mm off"""
    from rua.host2 import hand_words as HW, step_session as SS

    s, st = sess(monkeypatch=monkeypatch), {"hands": {"right": {"xyz": [0.60, 0.01, 1.30], "quat_xyzw": [0, 0, 0, 1], "grip_xyz": GRIP, "gripped": "flask", "shape": "custom"}}}
    monkeypatch.setattr(HW, "offset", lambda points, h, v: [0.05, 0.0, 0.0])
    d = NS(points={"right": [0.05, 0.0, 0.0]})
    d.state_now = HW.shown(d.points, st)
    plain, regrip = (SS.StepSession._sent(d, dict(A, regrip=r))[0] for r in (False, True))
    assert "center" not in regrip
    assert PM.one_grip(s, regrip)["center"] == plain["center"] == GRIP
    own = dict(A, center=[0.7, 0.1, 1.2])
    assert PM.one_grip(s, own) == dict(own, regrip=False)


@pytest.mark.parametrize("kw,a", (({"held": "flask_cap"}, A), ({"held": None}, A), ({"held": "beaker"}, A), ({"closed": True}, A), ({}, dict(A, regrip=False)), ({}, dict(A, control="move"))))
def test_every_other_call_is_as_it_was(monkeypatch, kw, a):
    """its cap is still turned off by several grips, a closed vessel, another thing, a plain turn"""
    s = sess(monkeypatch=monkeypatch, **kw)
    assert PM.one_grip(s, a) is a


def test_no_pour_and_an_error(monkeypatch):
    s = sess(monkeypatch=monkeypatch)
    s.ctx.pop("pour_watch")
    assert PM.one_grip(s, A) is A
    s = sess(monkeypatch=monkeypatch)
    s.ad = NS(gripped=lambda bs, h: 1 / 0)
    assert PM.one_grip(s, A) is A and "ZeroDivisionError" in s.ctx["pour_one_grip_error"]


def test_it_is_said():
    n = "; flask is being poured from and was not let go: turned in one grip, as without regrip"
    assert PM.leaned_words({"name": "flask", "one_grip": True}) == n
    t = PM.leaned_words({"name": "flask", "from_deg": 14.0, "end_deg": 99.0, "n": 0, "one_grip": True})
    assert t == n + PM.leaned_words({"name": "flask", "from_deg": 14.0, "end_deg": 99.0, "n": 0})


def test_the_host_carries_out_what_it_says():
    s = (Path(PM.__file__).resolve().parents[2] / "host2" / "session.py").read_text()
    i, j, k = (s.index(x) for x in ("asked_, a = a, _PM.one_grip(self, a)", "r = self.ad.act(self.bs, a)", "if a is not asked_:"))
    assert i < s.index("at_lip = _PM.lip_watch(self, a)") < j < k and not re.search(r"\n        a = ", s[i + 40:k])


@pytest.mark.parametrize("on,ends", (("1", ("reached", 60.0)), ("0", ("refused", None))))
def test_a_turn_too_far_goes_as_far_as_the_arm_allows(monkeypatch, on, ends):
    """a plain turn that is too far is refused whole and the driver then asks for the part the arm allows; for one with regrip it did not, and the turn stood at 0 deg as before"""
    from rua.host2 import step_session as SS

    s = sess(monkeypatch=monkeypatch)
    monkeypatch.setenv("HOST2_POUR_ONE_GRIP", on)

    def host(asked):                                    # session.py: the call as it is carried out; the body refuses what is over 60 deg
        a = PM.one_grip(s, asked)
        o = {"status": "refused", "reason": "IK_UNREACHABLE", "reachable_deg": 60.4} if abs(a["angle_deg"]) > 60.4 else {"status": "reached", "turned_deg": a["angle_deg"]}
        return dict(o, leaned={"name": "flask", "one_grip": True}) if a is not asked else o

    out = host(A)
    part = SS.turn_part(A, out)
    assert part == ends[1]
    assert (out if part is None else host(dict(A, angle_deg=part)))["status"] == ends[0]
