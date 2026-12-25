"""HOST2_WAYS_BODY (a way of holding the hand is named only when arm, trunk and head have room too) and HOST2_PICK_TURN_NEAR (the ways that stand clear at a thing with another one close
beside it, in the first message); rua/skills/_near_ways.py.  Both 0: as before."""
import types

import numpy as np
import pytest

from rua.host2 import hand_words as HW
from rua.skills import _clear_turn as CT, _facts as F, _near_ways as NW
from rua.tests.test_pick_turn_1223 import refused, scene, ypr



def body(ad, room):
    """The whole robot's look: room(hand, ypr, shape) -> the part that has none, or None; asked is kept."""
    ad.whole = []

    def stands_so(bs, h, xyz, R, shape="open", open_m=None):
        ad.whole.append((h, ypr(R), shape, open_m))
        part = room(h, ypr(R), shape)
        return {"room": part is None, "part": None if part == "no reach" else part}
    ad.stands_so = stands_so
    return ad


@pytest.mark.parametrize("part,kept", [(None, True), ("head_link", False), ("right_wrist_yaw_link", False), ("left_hand_index_1_link", False), ("right_hand_index_1_link", True), ("no reach", False)])
def test_a_way_counts_when_the_rest_of_the_robot_has_room(monkeypatch, part, kept):
    monkeypatch.setenv(NW.BODY, "1")
    ad = body(types.SimpleNamespace(), lambda *_a: part)
    places = {"tip": ([0.6, 0.1, 1.0], np.eye(3)), "nip": ([0.6, 0.1, 1.0], np.eye(3))}
    r = NW.roomy(ad, None, "right", places, {"tip": [0.03, 0.05], "nip": []})
    assert r == {"tip": [0.03, 0.05] if kept else [], "nip": []} and [(a[0], a[2], a[3]) for a in ad.whole] == [("right", "tip", 0.05)]      # only what the hand's own look let pass is asked, once


def test_off_or_a_body_that_does_not_say_nothing_changes(monkeypatch):
    r = {"tip": [0.05]}
    ad = body(types.SimpleNamespace(), lambda *_a: "head_link")
    monkeypatch.setenv(NW.BODY, "0")
    assert NW.roomy(ad, None, "right", {"tip": ([0, 0, 0], np.eye(3))}, r) is r and not ad.whole
    monkeypatch.setenv(NW.BODY, "1")
    assert NW.roomy(types.SimpleNamespace(), None, "right", {"tip": ([0, 0, 0], np.eye(3))}, r) == r and NW.roomy(ad, None, "right", {}, None) is None


def with_body(monkeypatch, room):
    """test_pick_turn's scene, its body with a whole-robot look."""
    import rua.tests.test_pick_turn_1223 as T

    was = T.Body.__init__

    def init(self, *a):
        was(self, *a)
        body(self, room)
    monkeypatch.setattr(T.Body, "__init__", init)


def test_the_refused_move_names_no_way_in_which_the_head_is_in_the_cabinet(monkeypatch):
    sure = lambda h, a, k, z: a[1] == 90 or (a[0] == 30 and a[1] < 90)                                                       # noqa: E731 - the hand alone: fingers down, or turned by 30
    monkeypatch.setenv(NW.BODY, "0")
    with_body(monkeypatch, lambda h, a, k: "head_link" if a[1] == 90 else None)
    r, _ = refused(monkeypatch, sure)
    assert r and all("fingers down" in w for w, _s in r)                                                     # as it was
    monkeypatch.setenv(NW.BODY, "1")
    r, _ = refused(monkeypatch, sure)
    assert r and all(w.startswith("yaw_deg 30") for w, _s in r)                                               # the turned ways are asked now, and named


def test_the_turned_ways_too_are_asked_with_the_whole_robot(monkeypatch):
    with_body(monkeypatch, lambda h, a, k: "torso_link" if a[0] == 30 else None)
    monkeypatch.setenv(NW.BODY, "1")
    sess, d, _ad = scene(monkeypatch, lambda *a: 1.02, lambda h, a, k, z: a[0] in (30, 60))
    s = F.low_turned(sess, "crucible_2", d)
    assert "yaw_deg 60" in s and "yaw_deg 30" not in s


def near(monkeypatch, sure, by, on="1"):
    monkeypatch.setenv(NW.NEAR, on)
    sess, d, ad = scene(monkeypatch, lambda *a: 1.0, sure, where={"place": "standards_cabinet", "position": "S1-02"})
    d["spec"] = {}
    monkeypatch.setattr(NW, "beside", lambda *_a: by)
    return NW.line(sess, "std_zn", d), ad


def test_the_first_message_says_how_a_hand_stands_clear_beside_a_neighbour(monkeypatch):
    s, _ = near(monkeypatch, lambda h, a, k, z: h == "right" and a == (0, 15, 0) and k == "pinch", [("-y", 18.0, "the room's bench, wall or shelf")])
    assert s.startswith(" Beside std_zn there are only 18 mm on its right. With that counted (the hand and its wrist looked at, not the arm's way there)")
    assert "Right hand: yaw_deg 0, pitch_deg 15, roll_deg 0: pinch at z 1.0" in s and "Left hand: at none" in s and "yaw_deg 30" not in s
    s, _ = near(monkeypatch, lambda *a: False, [("+y", 12.0, "x"), ("-y", 20.0, "x")])
    assert "12 mm on its left and 20 mm on its right" in s and "no hand stands clear between its middle and 4 mm under its top" in s


def test_nothing_near_or_off_nothing_is_said_or_asked(monkeypatch):
    s, ad = near(monkeypatch, lambda *a: True, [])
    assert s == "" and not ad.asked
    s, ad = near(monkeypatch, lambda *a: True, [("-y", 18.0, "x")], on="0")
    assert s == "" and not ad.asked


def test_it_stands_behind_the_line_that_counts_nothing_beside_the_thing(monkeypatch):
    monkeypatch.setenv(NW.NEAR, "1")
    free = "b and the hand's shapes: pinch opens wider. It reaches from z 0.360 to 0.491; how low an open hand's grip point gets there before the hand itself touches the surface it stands on (z 0.360) or, palm down, its top: pinch 0.4."
    monkeypatch.setattr(NW, "line", lambda *a: " NEAR")
    for text, said in ((free, True), (free.replace("the surface it stands on", "what stands round it"), False), ("b stands in mt. With its grip point on b no hand stands clear", False), (None, False)):
        monkeypatch.setattr(F, "_low_line", lambda *a, t=text: t)
        assert F.low_line(None, "b", None) == (text + " NEAR" if said else text)
    monkeypatch.setenv(NW.NEAR, "0")
    monkeypatch.setattr(F, "_low_line", lambda *a: free)
    assert F.low_line(None, "b", None) == free


def test_the_words_of_the_first_message_keep_the_line(monkeypatch):
    from rua.host2 import first_text as FT
    import inspect
    assert " or, palm down, its top:" in inspect.getsource(FT)                                               # it changes only that head, not what stands behind the heights


def test_what_stands_beside_is_measured_level_with_the_middle(monkeypatch):
    import sys
    got = {}
    CL = types.ModuleType("rua.isaac.clearance"); OB = types.ModuleType("rua.isaac.observe")
    CL.measure = lambda inner, T, top, ax, r, mid, skip_names=(): got.update(r=r, mid=[round(float(c), 3) for c in mid], skip=skip_names) or {
        "side": [("+x", (10.0, "a")), ("+y", (44.0, "/World/L6/x")), ("-y", (18.0, "/World/L6/y")), ("-x-y", None)]}
    OB.T_world_base = lambda inner: np.eye(4)
    import rua.isaac as I
    monkeypatch.setitem(sys.modules, "rua.isaac.clearance", CL); monkeypatch.setitem(sys.modules, "rua.isaac.observe", OB)
    monkeypatch.setattr(I, "clearance", CL, raising=False); monkeypatch.setattr(I, "observe", OB, raising=False)
    d = dict(n="z", r=0.030, spec={"max_extent_m": 0.031}, base=np.array([0.6, 0.2, 0.36]), top=np.array([0.6, 0.2, 0.478]), axis=np.array([0.0, 0.0, 1.0]), h=0.118)
    assert [(n, mm) for n, mm, _w in NW.beside(types.SimpleNamespace(inner=None), d)] == [("-y", 18.0), ("+y", 44.0)] and got == {"r": 0.031, "mid": [0.6, 0.2, 0.419], "skip": ("z", "z_cap")}


def test_at_most_two_ways_a_hand_the_lowest_and_the_roomiest():
    w = lambda t, k, z, n: (t, (t, 0, 90), k, z, [0.05] * n)  # noqa: E731
    three = [w(30, "pinch", 0.430, 3), w(60, "pinch", 0.412, 2), w(60, "power", 0.420, 1), w(90, "pinch", 0.425, 9)]
    got = NW.few(three)
    assert [x[0] for x in got] == [60, 60, 90]               # 60 deg reaches lowest (both its shapes stay), 90 deg has the most room
    assert NW.few(three[:3]) == three[:3] and NW.few([]) == []
