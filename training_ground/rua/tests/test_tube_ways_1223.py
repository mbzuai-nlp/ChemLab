"""HOST2_TUBE_WAYS (rua/skills/_tube_ways.py): the turns in which an open hand stands clear round a tube end's free tube, in the place of what the joints alone reach."""
from types import SimpleNamespace as NS

import numpy as np

from rua.bodies.unitree_g1d_dex3 import closing as C
from rua.host2 import hand_words as HW
from rua.skills import _facts as F, _rare as RA, _tube_ways as TW

PORT, OUT = [0.520, 0.075, 1.288], (-1.0, 0.0, 0.0)


def scene(monkeypatch, clear, q=None):
    asked = []

    def openings(bs, h, poses, tried=None):
        out = {}
        for k, (xyz, R) in poses.items():
            p = HW.shift(xyz, HW.quat(R), C.of_hand(C.grip_from_point(k), h))
            asked.append((h, k, [round(v, 3) for v in p], np.array(R)))
            out[k] = [1e-3 * mm for mm in tried[k]] if clear(h, np.array(R)) else []
        return out
    q = q or {}
    ad = NS(openings=openings, observe=lambda bs: {"hands": {h: {"xyz": [0, 0, 0], "quat_xyzw": q.get(h, [0.0, 0.0, 0.0, 1.0])} for h in ("left", "right")}})
    monkeypatch.setattr(F, "closing", lambda s: C)
    monkeypatch.setattr(F, "shape_points", lambda s: {k: C.grip_from_point(k) for k in ("pinch", "power", "tip", "nip")})
    monkeypatch.setattr(F, "at", lambda s, p: [float(c) for c in p])
    return NS(ad=ad, bs=None), asked


def test_every_turn_asked_has_the_tube_between_thumb_and_index_and_its_grip_point_on_it(monkeypatch):
    s, asked = scene(monkeypatch, lambda h, R: False)
    for axis in (OUT, (0.0, 0.0, 1.0), (0.669, -0.744, 0.0), (0.0, 0.0, -1.0)):
        asked.clear()
        assert TW.ways(s, "left", PORT, axis) == [] and len(asked) == 24
        want = np.array(HW.rot_ypr(0.0, 15.0, 0.0))[2]                                     # an upright thing in the hand's own frame, taken with the palm down, pitch 15
        for _h, k, p, R in asked:
            got = R.T @ (np.array(axis) / np.linalg.norm(axis))
            assert k == "nip" and np.allclose(p, PORT, atol=2e-3) and min(np.linalg.norm(got - want), np.linalg.norm(got + want)) < 1e-4


def test_the_line_names_the_nearest_clear_turns_and_the_hand_as_it_is(monkeypatch):
    monkeypatch.setenv(TW.ENV, "1")
    now = HW.quat(HW.rot_ypr(35, -65, -37))                                                # how a hand held a tube end on the Parr's port (run4 slot57 k166)
    s, asked = scene(monkeypatch, lambda h, R: h == "left", {"left": now})
    t = TW.line(s, [("a tube end on p:gas_in", PORT, OUT)])
    assert "on a tube end on p:gas_in, [0.520, 0.075, 1.288]: left hand as at the start, or ypr [" in t and "right hand in none of the turns looked at (looked at every 30 deg" in t and t.endswith("not looked at).")
    assert "round the tube; not more than 2 a hand are named, the nearest to how it is turned now; the way there not looked at)." in t      # k 79
    assert sum(h == "left" for h, *_x in asked) == TW.SAID and sum(h == "right" for h, *_x in asked) == 24                              # it stops when enough are found
    s, _ = scene(monkeypatch, lambda h, R: h == "left")                                    # a hand turned another way: nothing is said of "now"
    assert "as at the start" not in TW.line(s, [("x", PORT, OUT)])


def test_off_or_a_body_that_does_not_say_leaves_the_old_line(monkeypatch):
    s, asked = scene(monkeypatch, lambda h, R: True)
    monkeypatch.delenv(TW.ENV, raising=False)
    assert TW.line(s, [("x", PORT, OUT)]) == "" and not asked
    monkeypatch.setenv(TW.ENV, "1")
    s.ad.openings = lambda *a, **k: None
    assert TW.line(s, [("x", PORT, OUT)]) == ""
    plug = NS(PAS=NS(SPEC=NS(STUB={"tube_od_m": 0.003175, "nut_len_m": 0.0119, "tube_len_m": 0.060})), verb="disconnect", ends=["p:gas_in"], port=lambda p: ([0.556, 0.075, 1.288], OUT))
    monkeypatch.setattr(F, "reach_rows", lambda s, rows: f"joints alone {[w for w, _p in rows]}")
    assert RA._reach(s, plug, []) == "joints alone ['the free tube of a tube end on p:gas_in']"
    s, _ = scene(monkeypatch, lambda h, R: True)
    t = RA._reach(s, plug, [])
    assert t.startswith("With its grip point on the middle of the free tube") and "on the free tube of a tube end on p:gas_in, [0.520, 0.075, 1.288]: left hand ypr" in t
    monkeypatch.setenv(TW.ENV, "0")
    assert RA._reach(s, plug, []).startswith("joints alone")


def test_a_turn_with_the_robots_own_trunk_in_the_way_is_not_named(monkeypatch):
    """12-23 (slot 88): the right hand's named turn stood 18 mm inside the torso: openings() asks the hand alone."""
    monkeypatch.setenv(TW.ENV, "1")
    s, asked = scene(monkeypatch, lambda h, R: h == "left")
    whole = []
    s.ad.stands_so = lambda bs, h, x, R, shape, open_m: whole.append((h, shape, open_m)) or {"room": len(whole) > 2, "part": "torso_link"}
    w = TW.ways(s, "left", PORT, OUT)
    assert len(w) == TW.SAID and len(whole) == 4 and whole[0] == ("left", "nip", 0.046) and len(asked) == 4      # the first two are left out, the next two named
    s.ad.stands_so = lambda *a: {"room": False, "part": "torso_link"}
    assert "left hand in none of the turns looked at" in TW.line(s, [("x", PORT, OUT)])


def test_nothing_is_said_of_an_open_hand_once_a_hand_has_its_tube_end(monkeypatch):
    """The rehearsal of next_g4, lab 5 k 79: begun with the tube end in the left hand, "left hand in none of the turns looked at" of the port that hand reached with its first call."""
    s, asked = scene(monkeypatch, lambda h, R: False)
    plug = NS(PAS=NS(SPEC=NS(STUB={"tube_od_m": 0.003175, "nut_len_m": 0.0119, "tube_len_m": 0.060})), verb="connect", ends=["p:gas_in"], port=lambda p: ([0.556, 0.075, 1.288], OUT), in_hand={"left": "stub_3"})
    monkeypatch.setattr(F, "reach_rows", lambda sess, rows: "the old line")
    monkeypatch.setenv(TW.ENV, "1")
    assert RA._reach(s, plug, []) is None and not asked
    plug.in_hand = {}
    assert "left hand in none of the turns looked at" in RA._reach(s, plug, [])
    plug.in_hand = {"left": "stub_3"}
    monkeypatch.setenv(TW.ENV, "0")
    assert RA._reach(s, plug, []) == "the old line"


def test_a_refused_move_to_the_tube_names_the_turns_that_hold_it(monkeypatch):
    """The rehearsal of next_g4, lab 5 k 108: "it stands clear with fingers forward, palm down: nip open 46 mm": the tube lies along those fingers, four closings held nothing."""
    s, asked = scene(monkeypatch, lambda h, R: True)
    s.plug = NS(homes={"stub_0": {}, "stub_3": {}}, in_hand={})
    monkeypatch.setattr(RA, "_tube", lambda plug, n: (None, np.array(OUT), np.array(PORT if n == "stub_3" else [0.443, -0.217, 0.941])))
    forward_down = [0.0, 0.0, 0.0, 1.0]
    monkeypatch.setenv(TW.ENV, "1")
    t = TW.refused(s, "right", [0.530, 0.078, 1.290], forward_down)
    assert len(t) == TW.SAID and all("palm" in w and "(ypr [" in w and op for w, op in t)
    for w, _op in t:                                                                       # none of them has the tube along the fingers
        y = [float(v) for v in w.split("[")[1].split("]")[0].split(",")]
        assert abs((np.array(HW.rot_ypr(*y)).T @ np.array(OUT))[0]) < 0.6
    assert TW.refused(s, "right", [0.530, 0.120, 1.290], forward_down) is None and TW.refused(s, "right", [0.480, 0.075, 1.288], forward_down) is None      # not on the tube
    monkeypatch.setenv(TW.ENV, "0")
    assert TW.refused(s, "right", [0.530, 0.078, 1.290], forward_down) is None
