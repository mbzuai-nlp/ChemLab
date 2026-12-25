"""HOST2_HELD_ON: the reply of a closing at a leaf's grip says which digit is on what and how wide the grip is; the start text says when a wide hand round the grip reaches past the leaf's free edge."""
import types

import numpy as np
import pytest

from rua.host2 import step_session as SST
from rua.skills.door import held_on as HO

I3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]


def test_pieces_are_read_from_the_words_the_door_pack_gives():
    assert HO.piece("its door_right's grip (a push on it there moves it toward the asked value)") == "grip" == HO.piece("a post of its door's grip")
    assert HO.piece("its door_right, edge, 53 mm from the grip's middle") == "edge" and HO.piece("its door, outer side, 45 mm from the grip's middle (a push on it there ..)") == "outer side"
    assert HO.piece("its fixed body, not its door") == "" == HO.piece(None)


def test_words():
    g, e = {"grip"}, {"edge"}
    assert HO.words({"thumb": g, "index": g, "middle": g}, 16.0) == ": the grip alone"
    assert HO.words({"thumb": e, "index": g, "middle": g}, 16.2) == ": the thumb is on the leaf's edge, index and middle are on the grip; the grip itself is 16 mm wide"
    assert HO.words({"thumb": g, "index": {"grip", "outer side"}}, None) == ": the thumb is on the grip, index is on the grip and the leaf's outer side"
    assert HO.words({"index": g, "middle": g}, 16.0) == "" == HO.words({"thumb": e, "index": {"outer side"}}, 16.0)      # one side only; no grip between them
    for w in ("should", "better", "instead", "try", "narrow", "must"):                                                    # facts, no advice
        assert w not in HO.words({"thumb": e, "index": g}, 16.0)


def test_how_wide_the_grip_is_along_the_line_between_the_digits():
    b = (np.zeros(3), np.array(I3), [0.008, 0.012, 0.1])                                                                   # 16 x 24 mm, 200 long upright
    assert HO.wide(b, [1.0, 0.0, 0.0]) == pytest.approx(16.0) and HO.wide(b, [0.5, 1.0, 0.4]) == pytest.approx(24.0) and HO.wide(b, [1.0, 0.7, 3.0]) == pytest.approx(16.0)     # askew: the nearest side


def _leaf(v=0.0, gap=0.027, y=-0.067):
    """Lab 4's right flammables leaf (run4 k 94): hinge at y -0.572, 545 mm wide, 40 mm thick, the bar 40 mm from its free edge."""
    return {"type": "revolute", "v": v, "point": [0.718, -0.572, 0.15], "axis": [0.0, 0.0, 1.0], "gap": gap, "leaf": {"c": [0.717, -0.2995, 1.05], "ax": I3, "h": [0.02, 0.2725, 0.95]},
            "grip": {"c": [0.653, y, 1.0], "ax": I3, "h": [0.008, 0.008, 0.1]}, "out": [-1.0, 0.0, 0.0]}


def test_the_free_edge_beside_the_grip(monkeypatch):
    monkeypatch.setattr(HO, "beside", lambda s: "door_left")
    monkeypatch.delenv(HO.ENV, raising=False)
    assert HO.line(None, _leaf(), room=lambda *a: True) is None                                                            # default 0: nothing
    monkeypatch.setenv(HO.ENV, "1")
    e = HO.edge_at(_leaf())
    assert e["from_mm"] == pytest.approx(40.0) and np.allclose(e["p"], [0.717, -0.027, 1.0]) and np.allclose(e["to"], [0, 1, 0]) and e["t"] == 0.02
    t = HO.line(None, _leaf(), room=lambda s, e, d: d < 0.06)
    assert t == "The leaf's free edge is 40 mm beside the grip's middle, past it 50 mm or more are free (door_left beside it stands open): a hand round the grip that is open wider than 80 mm reaches past that edge."
    assert HO.line(None, _leaf(), room=lambda *a: False) is None                                                          # the leaf beside it is shut: no digit fits there
    assert HO.line(None, _leaf(v=1.5), room=lambda *a: True) is None and HO.line(None, _leaf(gap=0.0), room=lambda *a: True) is None
    assert HO.line(None, _leaf(y=-0.50), room=lambda *a: True) is None and HO.line(None, dict(_leaf(), type="prismatic"), room=lambda *a: True) is None


def test_added_to_the_reply_once(monkeypatch):
    from rua.skills import _reward as RW
    from rua.skills.door import facts as DF
    from rua.skills.door import swing as SW
    at = {"thumb": [0.70, -0.027, 1.0], "index": [0.653, -0.075, 1.04], "middle": [0.653, -0.075, 0.96]}
    monkeypatch.setattr(RW, "touches_of", lambda s: lambda: [{"hand": "right", "link": f"right_hand_{d}_1_link", "at": p, "n": 5.0, "prim": "x"} for d, p in at.items()] + [{"hand": "left", "link": "left_hand_thumb_2_link", "at": [0, 0, 0], "n": 9.0, "prim": "x"}])
    monkeypatch.setattr(RW, "part_links", lambda *a: ("", []))
    monkeypatch.setattr(RW, "_lookups", lambda s: None)
    monkeypatch.setattr(SW, "on_part", lambda *a: True)
    monkeypatch.setattr(DF, "met", lambda s, p, m: "its door_right, edge, 53 mm from the grip's middle" if p[1] > -0.05 else "its door_right's grip")
    P = types.SimpleNamespace(v0=0.0, move=lambda c, d: np.asarray(c, float), boxes=lambda v: [(np.array([0.717, -0.2995, 1.05]), np.array(I3), [0.02, 0.2725, 0.95]), (np.array([0.653, -0.067, 1.0]), np.array(I3), [0.008, 0.008, 0.1])])
    sess = types.SimpleNamespace(inner=None, reward_mem={}, step={"instrument": "c", "gesture": {"joint": "door_right_joint"}}, _swing_grip=(np.array([0.653, -0.067, 1.0]), None))
    r = {"between": "its door_right's grip with the leaf's edge", "fingers_on": "its door_right's grip; its door_right, edge, 53 mm from the grip's middle"}
    monkeypatch.delenv(HO.ENV, raising=False)
    assert HO.add(sess, (P, "c", "door_right", 0.0, 1.5), {"hand": "right"}, dict(r)) == r
    monkeypatch.setenv(HO.ENV, "1")
    q = HO.add(sess, (P, "c", "door_right", 0.0, 1.5), {"hand": "right"}, dict(r))
    assert "fingers_on" not in q and q["between_on"].startswith(": the thumb is on the leaf's edge, index and middle are on the grip; the grip itself is 16 mm wide")
    out = {"control": "hand", "hand": "right", "status": "stopped", "reason": "contact", "measured_opening_m": 0.050, "fingers_stopped": {"thumb": True, "index": True, "middle": True}, **q}
    line = SST.say({"control": "hand", "hand": "right", "shape": "pinch", "value": -1}, out)
    assert "opening 50 mm; its door_right's grip with the leaf's edge is between its thumb and its fingers: the thumb is on the leaf's edge, index and middle are on the grip; the grip itself is" in line
    assert line.count("edge") == 2 and "the fingers touch" not in line


def test_both_bodies_digits():
    from rua.skills.door import facts as DF
    for link, d in (("right_hand_thumb_2_link", "thumb"), ("left_hand_index_1_link", "index"), ("left_pinky_DP", "pinky"), ("left_thumb_DP", "thumb"), ("right_ring_MP", "ring")):
        assert HO.name_of(link) == d and DF.digit(link) == ("thumb" if d == "thumb" else "finger")
    assert HO.name_of("right_hand_palm_link") is None
