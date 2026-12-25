"""a thing that stands inside an instrument: how a hand stands clear at it, turned about the vertical (HOST2_PICK_TURN, default 0; rua/skills/_clear_turn.py ways_in, asked by
_facts.py low_turned and by the message of a refused move, host2/session.py _clear_ways)."""
import types

import numpy as np
import pytest

from rua.bodies.unitree_g1d_dex3 import closing as C
from rua.host2 import hand_words as HW
from rua.host2 import session as HS
from rua.host2 import step_session as SS
from rua.skills import _clear_turn as CT
from rua.skills import _facts as F

P = {k: C.grip_from_point(k) for k in C.low_table()}


def ypr(R):
    R = np.asarray(R, float)
    return tuple(int(round(np.degrees(x))) for x in (np.arctan2(R[1][0], R[0][0]), -np.arcsin(np.clip(R[2][0], -1, 1)), np.arctan2(R[2][1], R[2][2])))


class Body:
    """quick(hand, (yaw, pitch, roll), shape) -> lowest clear height of the quick look or None; sure(hand, ypr, shape, z) -> the refusing check's yes or no at that height."""

    def __init__(self, quick, sure):
        self.quick, self.sure, self.asked, self.checked = quick, sure, [], []

    def hands(self, bs):
        return ("left", "right")

    def low_clear(self, bs, h, xy, zs, rows, wide, skip=()):
        assert skip == ("cr", "cr_cap") and all(a > b for a, b in zip(zs, zs[1:]))
        self.asked.append((h, len(rows)))
        out = []
        for k, _g, R in rows:
            z = self.quick(h, ypr(R), k)
            got = [c for c in zs if z is not None and c >= z - 1e-9]
            out.append(got[-1] if got else None)
        return out

    def openings(self, bs, h, poses):
        out = {}
        for k, (x, R) in poses.items():
            z = float(HW.shift(x, HW.quat(R), C.of_hand(P[k], h))[2])                 # the grip point back from the hand's point
            self.checked.append((h, ypr(R), k, round(z, 3)))
            out[k] = ([0.05] if k != "power" else [0.03, 0.06, 0.09]) if self.sure(h, ypr(R), k, z) else []
        return out

    TRIED_MM = {"pinch": (50,), "power": (30, 60, 90, 177), "tip": (50,), "nip": (46,)}

    def open_words(self, shape, v):
        return f"{shape} open {1e3 * min(v):.0f} to {1e3 * max(v):.0f} mm"


def scene(monkeypatch, quick, sure, where=None, on="1"):
    monkeypatch.setenv("HOST2_PICK_TURN", on)
    monkeypatch.setattr(F, "at", lambda sess, p: [float(c) for c in p])
    monkeypatch.setattr(F, "closing", lambda s: C)
    monkeypatch.setattr(F, "shape_points", lambda s: P)
    ad = Body(quick, sure)
    sess = types.SimpleNamespace(ad=ad, bs=None, inner=types.SimpleNamespace(where=lambda n: ({"instrument": "mt_xpr204e", "slot": "pan"} if where is None else where, "x")))
    d = dict(n="cr", held=None, tilt=0.0, r=0.0225, cap=None, base=np.array([0.647, 0.411, 1.012]), top=np.array([0.647, 0.411, 1.048]))
    return sess, d, ad


def test_the_turns_are_named_that_the_refusing_check_lets_pass(monkeypatch):
    quick = lambda h, a, k: 1.034 if k == "tip" and (a[0] in (60, 90) or a == (0, 45, 0)) else None      # noqa: E731
    sess, d, ad = scene(monkeypatch, quick, lambda h, a, k, z: h == "right" and a[0] == 90 and a[1] in (0, 15) and a[2] == 0 and z > 1.027)
    s = F.low_turned(sess, "crucible_2", d)
    assert "Right hand: yaw_deg 90, pitch_deg 0, roll_deg 0: tip at z 1.0" in s and "yaw_deg 90, pitch_deg 15, roll_deg 0: tip" in s and "yaw_deg 60" not in s
    assert "Left hand: at none of 30, 60, 90 deg to either side" in s and "(from its middle to 4 mm under its top) no hand stands clear with the fingers forward" in s
    assert any(a == (0, 45, 0) for _h, a, _k, _z in ad.checked)          # what the quick look alone called clear was asked of the refusing check


def test_not_said_where_a_way_with_the_fingers_forward_is_open(monkeypatch):
    sess, d, _ = scene(monkeypatch, lambda *a: 1.02, lambda h, a, k, z: a[0] == 0)
    assert F.low_turned(sess, "crucible_2", d) is None


def test_none_at_any_turn_is_said_too(monkeypatch):
    sess, d, ad = scene(monkeypatch, lambda *a: None, lambda *a: True)
    assert F.low_turned(sess, "crucible_2", d).endswith("nor turned about the vertical by 30, 60 or 90 deg to either side.") and not ad.checked


@pytest.mark.parametrize("on,where,held", [("0", None, None), ("", None, None), ("1", {"place": "bench_pad", "position": "P3"}, None), ("1", None, "right")])
def test_not_asked_when_off_on_an_open_pad_or_in_a_hand(monkeypatch, on, where, held):
    sess, d, ad = scene(monkeypatch, lambda *a: None, lambda *a: False, where=where, on=on)
    d["held"] = held
    assert F.low_turned(sess, "crucible_2", d) is None and not ad.asked


def refused(monkeypatch, sure, on="1", cls="pick", p=(0.647, 0.411, 1.030), twice=False):
    sess, d, ad = scene(monkeypatch, lambda *a: 1.0, sure, on=on)
    monkeypatch.setattr(F, "item", lambda s, c: d)
    me = types.SimpleNamespace(ctx={"container": "cr"}, step={"verb_class": cls}, ad=ad, bs=None, inner=sess.inner, _shapes_for=HS.TwoHandSession._shapes_for)
    frame = []
    me._in_body_frame = lambda fn: (frame.append(1), fn(), frame.pop())[1]
    monkeypatch.setattr(F, "at", lambda sess, p: [float(c) for c in p] if frame else [float(c) - 8.0 for c in p])      # outside it a point is in another frame (simulator)
    go = lambda: HS.TwoHandSession._clear_ways(me, "right", list(p), C, lambda s: C.of_hand(P[s], "right"), 0.045)      # noqa: E731
    r = go()
    if twice:
        n = len(ad.asked)
        assert go() == r and len(ad.asked) == n == 1                     # the quick look and its checks once a verb and hand
    return r, getattr(me, "_turns_asked", False)


def test_the_refused_move_names_the_turn_too(monkeypatch):
    r, _ = refused(monkeypatch, lambda h, a, k, z: k == "tip" and a == (90, 15, 0) and z > 1.032, twice=True)
    assert [w for w, _s in r] == ["yaw_deg 90, pitch_deg 15, roll_deg 0"] and r[0][1][0].startswith("tip at z 1.03")
    out = {"control": "move", "status": "stopped", "reason": "goal_inside", "goal_inside": {"part": "right_hand_palm_link", "thing": "mt_xpr204e", "depth_mm": 90}, "clear_open": {"tip": []}, "clear_ways": r}
    assert "turned otherwise, its grip point there, it stands clear with yaw_deg 90, pitch_deg 15, roll_deg 0: tip at z 1.03" in SS._way(out, {})


def test_the_refused_move_as_before_when_off_or_a_way_without_a_turn_is_there_or_it_was_not_at_the_thing(monkeypatch):
    turned = lambda h, a, k, z: a[0] == 90      # noqa: E731
    assert refused(monkeypatch, turned, on="0") == ([], False) == refused(monkeypatch, turned, cls="press") == refused(monkeypatch, turned, p=(0.60, 0.411, 1.03))
    r, asked = refused(monkeypatch, lambda h, a, k, z: a == (0, 15, 0) or a[0] == 90)
    assert [w for w, _s in r] == ["fingers forward, palm down with pitch_deg 15"] and not asked
    assert refused(monkeypatch, lambda *a: False) == ([], True)          # asked, none: the message says that turned it does not either


def test_a_shape_that_is_clear_only_partly_open_says_how_far_and_an_opening_the_thing_does_not_go_into_does_not_count(monkeypatch):
    sess, d, _ = scene(monkeypatch, lambda *a: 1.02, lambda h, a, k, z: h == "right" and a == (90, 0, 90) and k == "power")
    assert "yaw_deg 90, pitch_deg 0, roll_deg 90: power open 60 to 90 mm at z 1.0" in F.low_turned(sess, "crucible_2", d)


def test_a_told_turn_says_how_far_open_and_the_turn_asked_for_is_not_called_another(monkeypatch):
    """HOST2_WAYS_OPEN: the refusal's other turns came without their openings, and 120 of 1,121 named the very turn that was asked for."""
    from rua.host2 import hand_words as HW

    class Ad:
        TRIED_MM = {"tip": (20, 46, 126), "nip": (20, 46, 126), "pinch": (100, 126, 177), "power": (177,)}

        def observe(self, bs):
            return {"hands": {"right": {"shape": "open", "quat_xyzw": HW.quat(HW.rot_ypr(0.0, 0.0, 0.0)), "opening_m": 0.177}}}

        def open_words(self, k, v):
            return f"{k} open {1e3 * min(v):.0f} to {1e3 * max(v):.0f} mm"

        def openings(self, bs, hand, poses, tried=None):
            down = lambda R: R[2][0] < -0.9          # noqa: E731 - only with the fingers down
            level = lambda R: abs(R[2][0]) < 0.1 and abs(R[2][1]) < 0.1          # noqa: E731
            return {k: [0.046, 0.126] if k == "nip" and (down(R) or level(R)) else [] for k, (_p, R) in poses.items()}
    monkeypatch.setattr(F, "closing", lambda s: C)
    monkeypatch.setattr(F, "shape_points", lambda s: P)
    me = types.SimpleNamespace(ctx={"container": "cr"}, step={"verb_class": "press"}, ad=Ad(), bs=None, _shapes_for=HS.TwoHandSession._shapes_for, _thing_wide=lambda: 0.0)
    for f in ("_clear_ways", "_same_turn"):
        setattr(me, f, types.MethodType(getattr(HS.TwoHandSession, f), me))
    level = {"xyz": [0.5, -0.2, 1.0], "quat_xyzw": HW.quat(HW.rot_ypr(0.0, 0.0, 0.0))}
    say = lambda: SS._way(dict({"control": "move", "status": "stopped", "reason": "goal_inside", "goal_inside": {"part": "right_hand_palm_link", "thing": "x", "depth_mm": 9}},          # noqa: E731
                               **HS.TwoHandSession._opens_here(me, "right", level)), {})
    monkeypatch.setenv("HOST2_WAYS_OPEN", "0")
    t0 = say()
    assert "turned otherwise, its grip point there, it stands clear with " in t0 and ": nip" in t0 and "nip open" not in t0 and "turned as asked" not in t0
    monkeypatch.setenv("HOST2_WAYS_OPEN", "1")
    t1 = say()
    assert "turned as asked, its grip point there, it stands clear in the shape nip open 46 to 126 mm" in t1 and "nip open 46 to 126 mm" in t1.split("turned otherwise")[1]
    assert HW.facing(level["quat_xyzw"]) + ":" in t0 and HW.facing(level["quat_xyzw"]) + ":" not in t1
