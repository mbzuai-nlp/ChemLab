"""HOST2_CIRCLE: circle() on the second body: its own session on its own model, every joint exactly at its target after a control step; no simulator, no grip physics."""
import math

import numpy as np
import pytest

pytest.importorskip("warp")
from rua.bodies.unitree_h2plus import circle as HC  # noqa: E402
from rua.tests.test_around_h2_1222 import R_REF, SM, _Body, box  # noqa: E402


def body(monkeypatch, H, rows=(), holds="flask"):
    monkeypatch.setenv("HOST2_MOVE_AROUND", "1")
    s = _Body(None, None, "/World/Robot", objects={}, stations={}).start(rows)
    s.gripped[H] = holds
    s.fitted, s.ran = lambda h: (), []
    tick = s._tick

    def seen(*a, **k):
        tick(*a, **k)
        s.ran.append(s._hand_meas(H))
    s._tick = seen
    return s


def go(s, H, **k):
    return HC.run(s, dict(control="circle", hand=H, **{"radius_m": 0.02, "rounds": 2.0, **k}), s.sim_t, SM.Task, SM.Refused, R_REF)


@pytest.mark.parametrize("H,sg", [("left", 1), ("right", 1), ("right", -1)])
def test_either_hand_goes_round_turned_as_it_is(monkeypatch, H, sg):
    s = body(monkeypatch, H)
    p0, R0 = s._hand_meas(H)
    o = go(s, H, rounds=2.0 * sg)
    P = np.array([p for p, _ in s.ran])
    turn = max(math.degrees(np.arccos(np.clip((np.trace(R @ R0.T) - 1) / 2, -1, 1))) for _, R in s.ran)
    print(o["message"], o.get("off_circle_mm"), s.lines, round(turn, 2), np.ptp(P, axis=0))
    assert not s.lines and o["status"] == "reached" and o["rounds_made"] == pytest.approx(2.0 * sg, abs=0.1)
    assert np.linalg.norm(P[-1] - p0) < 0.006 and np.ptp(P[:, 2]) < 0.006 and turn < 3.0
    assert np.ptp(P[:, 0]) == pytest.approx(0.04, abs=0.006) and np.ptp(P[:, 1]) == pytest.approx(0.04, abs=0.006)


def test_it_ends_when_the_grip_is_gone(monkeypatch):
    s = body(monkeypatch, "right")
    tick = s._tick

    def lost(*a, **k):
        tick(*a, **k)
        if len(s.ran) > 40:
            s.gripped["right"] = None
    s._tick = lost
    o = go(s, "right")
    assert (len(s.ran) - 41) * HC.S.CONTROL_DT_S <= 0.13          # said within a tenth of a second, as on the G1-D (it was 0.24 s)
    assert (o["status"], o["reason"]) == ("stopped", "grip_lost") and abs(o["rounds_made"]) < 2 and "no longer grips flask" in o["message"]


def test_a_hand_that_would_lean_on_the_way_does_not_begin(monkeypatch):
    s = body(monkeypatch, "right")
    fk = s._hand_model

    def leans(side, q, pt, h=None):                                # the model's hand 5 deg over while it is off its start
        p, R, j = fk(side, q, pt, h)
        off = side == "right" and np.linalg.norm(p - s._hand_meas("right")[0]) > 0.03
        return p, (R @ np.array([[1, 0, 0], [0, math.cos(0.09), -math.sin(0.09)], [0, math.sin(0.09), math.cos(0.09)]]) if off and leans.on else R), j
    leans.on, plan = False, s._plan

    def planned(*a, **k):
        leans.on = False
        out = plan(*a, **k)
        leans.on = True
        return out
    s._hand_model, s._plan = leans, planned
    with pytest.raises(SM.Refused) as e:
        go(s, "right")
    assert e.value.reason == "IK_UNREACHABLE" and not s.ran


def test_a_circle_that_is_not_whole_is_not_begun(monkeypatch):
    s = body(monkeypatch, "right")
    p = s._hand_meas("right")[0]
    walls = [box(f"wall{i}", -1, (p[0] + 0.16 * math.cos(a), p[1] + 0.16 * math.sin(a), p[2]), (0.05, 0.05, 0.5)) for i, a in enumerate(np.linspace(0, 2 * math.pi, 14, endpoint=False))]
    s = body(monkeypatch, "right", walls)
    q = s.q_cmd.copy()
    try:
        o = go(s, "right", radius_m=0.06)
        assert o["status"] == "stopped" and o["reason"] == "in_the_way"
    except SM.Refused as e:
        assert e.reason == "IK_UNREACHABLE"
    assert np.array_equal(q, s.q_cmd) and not s.ran


def test_both_hands_on_one_thing_moves_nothing(monkeypatch):
    s = body(monkeypatch, "right")
    s.gripped["left"] = s.gripped["right"]
    o = go(s, "right")
    assert s.gripped["right"] and (o["status"], o["reason"]) == ("stopped", "in_the_way") and "the left hand holds" in o["message"] and not s.ran
