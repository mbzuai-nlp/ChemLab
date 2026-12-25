"""HOST2_CAP_FROM_ABOVE: a move that carries a loose cap from beside its container onto the mouth comes over the mouth first."""
import math

import pytest

from rua.skills.recap import above as AB

SEAT = {"p": [0.750, 0.055, 1.073], "axis": [0.0, 0.0, 1.0]}
HAND = {"xyz": [0.55, 0.29, 0.99], "quat_xyzw": [0.0, 0.0, 0.0, 1.0]}
CAP = {"p": [0.609, 0.292, 0.964], "axis": [0.0, 0.0, 1.0]}                 # beside the bottle, 50 mm over the bench


def to(dx=0.0, dy=0.0, dz=0.005):
    """the hand's xyz with which the cap stands (dx, dy, dz) from its seat, turned as now"""
    return [SEAT["p"][i] + e + HAND["xyz"][i] - CAP["p"][i] for i, e in enumerate((dx, dy, dz))]


def up(xyz, cap=CAP, hand=HAND, seat=SEAT, **kw):
    return AB.raised(dict(control="move", hand="left", xyz=xyz, **kw), hand, cap, seat)


def test_from_beside_onto_the_mouth_goes_over_it_first():
    assert up(to()) == pytest.approx(0.040, abs=1e-6)
    assert up(to(dz=-0.030)) == pytest.approx(0.075, abs=1e-6)              # too low: from above all the same, it ends in contact with the mouth
    assert up(to(dx=0.015, dy=-0.010)) == pytest.approx(0.040, abs=1e-6)


def test_every_other_move_stays_as_it_is():
    assert up(to(dx=0.040)) is None                                         # beside the mouth
    assert up(to(dz=0.060)) is None                                         # over it already at the goal
    assert up(to(dz=-0.100)) is None                                        # along the bottle's side
    assert up([0.55, 0.29, 1.05]) is None                                   # only up
    assert up(to(), push_n=20) is None and up(to(), path="straight") is None
    over = {"p": [0.752, 0.057, 1.100], "axis": [0.0, 0.0, 1.0]}
    assert up(to(), cap=over, hand={"xyz": [0.693, 0.055, 1.126], "quat_xyzw": [0, 0, 0, 1]}) is None                # stands over the mouth: straight down as asked
    t = math.radians(30.0)
    assert up(to(), seat=dict(SEAT, axis=[math.sin(t), 0.0, math.cos(t)])) is None and up(to(), cap=dict(CAP, axis=[0.0, 0.0, -1.0])) is None


def test_the_hand_s_turn_on_the_way_is_reckoned_with():
    """the move also turns the hand by 90 deg: the cap swings round the hand's point"""
    d = [c - g for c, g in zip(CAP["p"], HAND["xyz"])]
    e = [-d[1], d[0], d[2]]
    xyz = [SEAT["p"][i] - e[i] + (0.005 if i == 2 else 0.0) for i in range(3)]
    q = [0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4)]
    assert up(xyz, quat_xyzw=q) == pytest.approx(0.040, abs=1e-6) and up(xyz, yaw_deg=90.0, pitch_deg=0.0, roll_deg=0.0) == pytest.approx(0.040, abs=1e-6)
    assert up(xyz) is None                                                  # the same place without the turn: not on the mouth


def test_the_two_parts_and_what_is_said(monkeypatch):
    A, did = {"control": "move", "hand": "left", "xyz": [0.7, 0.05, 1.10]}, []

    def act(r):
        def f(b):
            did.append(b["xyz"][2])
            return dict(r[len(did) - 1])
        return f
    monkeypatch.setattr(AB, "first", lambda _s, a: [dict(a, xyz=[0.7, 0.05, 1.14])])
    out = AB.run(None, A, act([{"status": "reached", "steps": 50, "went_around": ["acid"], "extra_m": 0.12}, {"status": "reached", "steps": 20}]))
    assert did == [1.14, 1.10] and out["steps"] == 70 and out["went_around"] == ["acid"] and out["extra_m"] == 0.12 and out["over_mouth"] == "from there down"
    did.clear()
    assert AB.run(None, A, act([{"status": "stopped", "reason": "contact", "steps": 9}]))["reason"] == "contact" and did == [1.14]
    did.clear()
    assert AB.run(None, A, act([{"status": "refused", "reason": "IK_UNREACHABLE"}, {"status": "reached", "steps": 5}])) == {"status": "reached", "steps": 5, "over_mouth": "not to be had"} and did == [1.14, 1.10]
    monkeypatch.setattr(AB, "first", lambda _s, a: [dict(a, xyz=[0.5, 0.2, 1.12]), dict(a, xyz=[0.7, 0.05, 1.14])])
    did.clear()
    out = AB.run(None, A, act([{"status": "reached", "steps": 30}, {"status": "reached", "steps": 40}, {"status": "stopped", "reason": "contact", "steps": 5}]))
    assert did == [1.12, 1.14, 1.10] and out["steps"] == 75 and out["reason"] == "contact" and out["over_mouth"] == "from there down"
    did.clear()
    out = AB.run(None, A, act([{"status": "refused", "reason": "IK_UNREACHABLE"}, {"status": "reached", "steps": 40}, {"status": "reached", "steps": 5}]))
    assert did == [1.12, 1.14, 1.10] and out["status"] == "reached" and out["steps"] == 45                  # it cannot rise there: over the mouth all the same
    did.clear()
    out = AB.run(None, A, act([{"status": "stopped", "reason": "contact", "steps": 7}]))
    assert did == [1.12] and out["reason"] == "contact" and out["steps"] == 7 and out["over_mouth"] == "on the way there"
    monkeypatch.setattr(AB, "first", lambda _s, a: 1 / 0)
    did.clear()
    assert AB.run(None, A, act([{"status": "reached", "steps": 3}])) == {"status": "reached", "steps": 3} and did == [1.10]


def test_off_unless_asked_for(monkeypatch):
    monkeypatch.delenv(AB.ENV, raising=False)
    assert not AB.on()
    monkeypatch.setenv(AB.ENV, "1")
    assert AB.on()


def test_only_the_recap_s_own_moves_ask(monkeypatch):
    import inspect

    from rua.host2 import session as SE
    src = inspect.getsource(SE)
    assert src.count("self._onto_mouth") == 1 and 'self.step.get("verb_class") == "recap"' in src


def test_the_places_are_read_in_the_robot_s_own_frame(monkeypatch):
    """a["xyz"] is in the robot's frame; the facts give it only inside session._in_body_frame (without it the cap was sought 24 m away and the piece never acted)"""
    seen = []

    class S:
        def _in_body_frame(self, f):
            seen.append("in")
            r = f()
            seen.append("out")
            return r
    monkeypatch.setattr(AB, "first", lambda _s, a: seen.append("asked"))
    AB.run(S(), {"control": "move", "hand": "left", "xyz": [0, 0, 0]}, lambda b: {"status": "reached"})
    assert seen == ["in", "asked", "out"]


def test_the_cap_rises_first_when_the_line_would_pass_the_rim():
    """std_cu_1000 with its cap 108 mm beside the mouth and 63 mm under it: the line to 45 mm over the seat met the rim 43 mm before the mouth (two tries of two)"""
    s = {"p": [0.750, 0.065, 1.024], "axis": [0.0, 0.0, 1.0]}
    c = lambda d, z: {"p": [0.750 - d, 0.065, 1.024 + z], "axis": [0.0, 0.0, 1.0]}          # noqa: E731
    assert AB.rise(c(0.108, -0.063), s, 0.046) == pytest.approx(0.108)
    assert AB.rise(c(0.290, -0.109), s, 0.058) == pytest.approx(0.154)
    assert AB.rise(c(0.290, 0.020), s, 0.058) is None                      # high enough all the way
    assert AB.rise(c(0.030, 0.060), s, 0.046) is None and AB.rise(c(0.030, 0.010), s, 0.046) == pytest.approx(0.035)


def test_first_reads_the_lab_and_gives_the_parts(monkeypatch):
    """the whole of first() with a small stand-in lab: the names it reads are those of rua/skills/_facts.item"""
    from types import SimpleNamespace as N

    from rua.skills import _facts as F
    from rua.skills.recap import reward as RW
    it = {"n": "b", "axis": [0.0, 0.0, 1.0], "cap": {"p": CAP["p"], "axis": CAP["axis"], "r": 0.029}}
    monkeypatch.setattr(F, "item", lambda _s, _c: it)
    monkeypatch.setattr(F, "holder", lambda _s, n: "left" if n == "b_cap" else None)
    monkeypatch.setattr(F, "at", lambda _s, p: [float(x) for x in p])
    monkeypatch.setattr(RW, "seat", lambda _i, _n: (SEAT["p"], N(on=[False])))
    s = N(ctx={"container": "b"}, inner=N(), bs=None, ad=N(observe=lambda _b: {"hands": {"left": HAND}}))
    a = {"control": "move", "hand": "left", "xyz": to(), "quat_xyzw": [0, 0, 0, 1], "speed_m_s": 0.1}
    b = AB.first(s, a)
    assert len(b) == 2 and b[0]["xyz"][:2] == HAND["xyz"][:2] and "quat_xyzw" not in b[0] and b[0]["speed_m_s"] == 0.1
    assert b[0]["xyz"][2] - HAND["xyz"][2] == pytest.approx(SEAT["p"][2] + AB.UP_M - CAP["p"][2]) and b[1]["xyz"][2] == pytest.approx(to()[2] + 0.040)
    assert AB.first(s, dict(a, hand="right")) is None and AB.first(s, dict(a, xyz=[0.4, 0.3, 1.0])) is None
