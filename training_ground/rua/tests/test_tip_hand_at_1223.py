"""HOST2_TIP_HAND_AT: what the line of a held pipette says more: the hand's xyz in the place itself, out of the vessel the tip is still in, and what does not fit at the named place."""
import os
import types

import numpy as np
import pytest

from rua.skills import _facts as F
from rua.skills import _now as NW

NS = types.SimpleNamespace
UP = (0.0, 0.0, 0.0, 1.0)


def sess(xyz, would=None, clear=None):
    ad = NS(observe=lambda _b: {"hands": {"right": {"quat_xyzw": list(UP), "xyz": list(xyz)}}})
    if would:
        ad.would = would
    if clear:
        ad.stands_clear = clear
    return NS(ad=ad, bs=NS(hand_pose=lambda h: (np.asarray(xyz, float), np.eye(3))), reward_mem={}, inner=None)


@pytest.fixture(autouse=True)
def frames(monkeypatch):
    monkeypatch.setattr(F, "at", lambda _s, p: [float(c) for c in p])
    monkeypatch.setattr(F, "model_xyz", lambda s, h: s.ad.observe(None)["hands"][h]["xyz"])
    monkeypatch.setattr(NW, "_mouth", lambda s, tu, ph, w: ph.mouth)


PIP = NS(spec={"parts": {"handle": ("box", (0.0, 0.0, 0.3375), (0.030, 0.026, 0.115))}})      # the lab's 10 mL pipette: its handle from 280 to 395 mm over its tip


def tool(loaded=False, still=None):
    ph = lambda cid, m: NS(holder=NS(cid=cid), mouth=m)      # noqa: E731
    return NS(name="pip", tool=PIP, phase=lambda k, w: ph("src", still) if w == "draw" else ph("dst", None))


def case(over=(0.1, 0.2, 0.09), what="draw", **kw):
    """The hand 0.3 m up the upright pipette, its tip 60 mm below the rim beside the source; the way to the draw place ends 70 mm under the point over the mouth."""
    d = {"kind": "tool", "name": "pip", "verb": "pipette", "hand": "right", "held": True, "docked": False, "loaded": what == "release", "from": "src", "to": "dst", "done": 0, "loads": 1, "spilled": False,
         "off_mm": 300.0, "ml": 5.0, "at": [0.40, -0.10, 1.00], "end": "the tip's end", "lean": {"deg": 1, "about": None}}
    w = [over[0], over[1], over[2] - 0.07]
    n = {"what": what, "in": "src" if what == "draw" else "dst", "way": w, "mouth": {"up_mm": -80.0, "off_mm": 200.0, "over": list(over)}, "over": True,
         "hand_at": [round(a + b, 3) for a, b in zip([0.40, -0.10, 1.30], over)], "hand_ypr": None}
    d["next"] = n
    d.update(kw)
    return d, n


FREE = lambda *a: {"free": True, "why": None}      # noqa: E731


def test_the_hands_place_in_the_place_itself():
    d, n = case()
    s = sess([0.40, -0.10, 1.30], FREE)
    NW.tip_more(s, tool(), "right", d, n, [0.40, -0.10, 1.00], [0, 0, 0.3])
    assert n["in_at"] == [0.5, 0.1, 1.32] and n["room"] is None and "still" not in n
    t = NW.text(d)
    assert "10 mm above the rim with the right hand at [0.500, 0.100, 1.390], turned as now; it is in the draw place with the right hand at [0.500, 0.100, 1.320], turned the same" in t
    assert t.endswith("turned the same")


def test_the_tip_still_in_the_bottle_it_drew_from():
    d, n = case(what="release")
    NW.tip_more(sess([0.40, -0.10, 1.30], lambda *a: {"free": False, "why": "in_the_way", "thing": "src"}), tool(still={"off_mm": 0.0, "up_mm": -79.0}), "right", d, n, [0.40, -0.10, 1.00], [0, 0, 0.3])
    assert n["still"] == {"in": "src", "down_mm": 79.0, "hand_at": [0.4, -0.1, 1.389]} and n["room"] is None        # no way out of a bottle sideways: the line says that it is in it
    assert "the tip's end is still in src, 79 mm below its rim; it is out of it, 10 mm above that rim, straight up, with the right hand at [0.400, -0.100, 1.389]" in NW.text(d)
    d, n = case(what="release")
    NW.tip_more(sess([0.40, -0.10, 1.30], FREE), tool(still={"off_mm": 0.0, "up_mm": 12.0}), "right", d, n, [0.40, -0.10, 1.00], [0, 0, 0.3])
    assert "still" not in n


def test_what_does_not_fit_and_the_turn_that_does():
    asked = []

    def would(bs, h, p, R):
        yaw = round(np.degrees(np.arctan2(R[1, 0], R[0, 0])))
        asked.append(yaw)
        return {"free": yaw == -60, "why": None if yaw == -60 else "goal_inside", "part": "right_wrist_yaw_link", "thing": "esco", "mm": 65}
    d, n = case()
    s = sess([0.40, -0.10, 1.30], would, lambda bs, h, p, R, skip: round(np.degrees(np.arctan2(R[1, 0], R[0, 0]))) in (-60, 90) and skip == ("pip",))
    NW.tip_more(s, tool(), "right", d, n, [0.40, -0.10, 1.00], [0, 0, 0.3])
    assert asked == [0, -60] and n["room"]["clear"] == {"turn": -60, "hand_at": [0.5, 0.1, 1.39], "ypr": [-60, 0, 0]}
    assert ("; over the opening, turned as now, the right wrist yaw would be 65 mm inside esco; turned 60 deg about the upright to the right the hand stands clear there: at [0.500, 0.100, 1.390], ypr [-60, 0, 0]"
            in NW.text(d))
    d2, n2 = case()
    NW.tip_more(s, tool(), "right", d2, n2, [0.40, -0.10, 1.00], [0, 0, 0.3])
    assert asked == [0, -60] and n2["room"] == n["room"]                                             # asked once for the same hand, tip and place


def test_no_turn_is_clear_but_a_lower_grip_on_the_handle_is():
    d, n = case()
    NW.tip_more(sess([0.40, -0.10, 1.30], lambda *a: {"free": False, "why": "goal_inside", "part": "right_wrist_yaw_link", "thing": "esco", "mm": 65},
                     lambda bs, h, p, R, skip: p[2] < 1.32), tool(), "right", d, n, [0.40, -0.10, 1.00], [0, 0, 0.3])
    assert n["room"]["lower_mm"] is None and NW.text(d).endswith("does it stand clear there")               # 80 mm lower the hand would be on the bare shaft: not named
    d, n = case()
    d["at"] = [0.40, -0.10, 0.92]                                                       # held 380 mm over the tip: 80 mm lower is still the handle
    NW.tip_more(sess([0.40, -0.10, 1.30], lambda *a: {"free": False, "why": "goal_inside", "part": "right_wrist_yaw_link", "thing": "esco", "mm": 65},
                     lambda bs, h, p, R, skip: p[2] < 1.32), tool(), "right", d, n, [0.40, -0.10, 0.92], [0, 0, 0.38])
    assert n["room"]["lower_mm"] == 80
    assert NW.text(d).endswith("at no turn about the upright (30, 60, 90 deg to either side) does it stand clear there; held 80 mm lower on its handle, turned as now, it does")


def test_another_bench_a_leaning_tool_and_a_tool_in_its_stand():
    d, n = case(over=(0.1, -3.2, 0.09))
    d["next"].update({"in": "dst"})
    s = sess([0.40, -0.10, 1.30], FREE)
    s.bs.stations = {k: {"origin_xy": (0.8, y), "direction_xy": (0.0, 1.0), "u_range": (-0.5, 0.5)} for k, y in (("ws_gc", 4.3), ("pads_analysis", 7.6), ("analysis", 7.6))}
    s.step, s.inner = {"stations": ["ws_gc", "pads_analysis"]}, NS(pose=lambda n: ([0.4, 7.7, 1.0], None), scene=NS(containers={"dst": "dst"}))
    NW.tip_more(s, tool(), "right", d, n, [0.40, -0.10, 1.00], [0, 0, 0.3])
    t = NW.text(d)
    assert t.endswith("; dst is 3.3 m from the robot, at the station pads_analysis: a move goes no farther than 1.5 m from where the robot stands") and "room" not in n and "hand at" not in t
    d, n = case(lean={"deg": 12, "about": [0.0, 1.0, 0.0]})
    n["hand_ypr"] = [0, 12, 0]
    NW.tip_more(sess([0.40, -0.10, 1.30], FREE), tool(), "right", d, n, [0.40, -0.10, 1.00], [0, 0, 0.3])
    assert n["beside_mm"] == 62 and "turned as now, not to that ypr, the tool leans on and the tip's end comes 62 mm beside" in NW.text(d)
    d, n = case(off_mm=0.4)
    NW.tip_more(sess([0.40, -0.10, 1.30], lambda *a: 1 / 0), tool(), "right", d, n, [0.40, -0.10, 1.00], [0, 0, 0.3])
    assert "room" not in n and n["in_at"]


def test_back_says_only_what_the_tip_is_still_in(monkeypatch):
    d, n = case(done=1)
    n.update(what="back", mouth=None, over=False)
    n.pop("in")
    tu = NS(name="pip", phase=lambda k, w: NS(holder=NS(cid="dst"), mouth={"off_mm": 0.0, "up_mm": -9.0}))
    NW.tip_more(sess([0.40, -0.10, 1.30], lambda *a: 1 / 0), tu, "right", d, n, [0.40, -0.10, 1.00], [0, 0, 0.3])
    t = NW.text(d)
    assert "its stand is" not in t and "the tip's end is still in dst, 9 mm below its rim" in t and t.index("still in dst") < t.index("from the tool to its place in the stand") and "room" not in n


def test_off_unless_asked_for_and_the_old_line_unchanged():
    assert NW.TIP_HAND_AT == (os.environ.get("HOST2_TIP_HAND_AT", "0") == "1")
    d, n = case()
    assert NW.text(d).endswith("10 mm above the rim with the right hand at [0.500, 0.100, 1.390], turned as now")


# ------------------------------------------------------------------ the start: is there room over the mouth, before the grip is chosen (skills/_tool_room.py)
def _room_sess(free):
    """free(hand, z of the grip point, yaw) -> bool; the grip point is the hand frame's own point."""
    from rua.host2 import hand_words as HW

    def openings(bs, h, poses, tried=None):
        (xyz, R), = poses.values()
        q0 = HW.orientation({"fingers": "forward", "palm": "left" if h == "right" else "right"}, [0.0, 0.0, 0.0, 1.0])
        D = np.asarray(R) @ np.asarray(HW.rot(q0)).T
        return {"pinch": [0.04] if free(h, float(xyz[2]), round(float(np.degrees(np.arctan2(D[1, 0], D[0, 0]))))) else []}
    return NS(ad=NS(openings=openings), bs=None)


@pytest.fixture
def room(monkeypatch):
    from rua.skills import _tool_room as TR
    monkeypatch.setattr(F, "closing", lambda s: NS(of_hand=lambda p, h: [0.0, 0.0, 0.0]))
    monkeypatch.setattr(F, "shape_points", lambda s: {"pinch": [0, 0, 0], "power": [0, 0, 0]})
    monkeypatch.setattr(F, "reach_ways", lambda s, p: ({"right": ["palm left", "palm down"]}, 0.9))
    return TR


def test_the_start_says_the_turn_and_how_high_on_the_handle(room):
    low = room.handle_low(PIP)
    assert low == pytest.approx(0.290) and room.handle_low(NS(spec={})) is None
    say = lambda free, long_m=0.323, tip_z=0.992: room.over_line(_room_sess(free), long_m, [("bottle", [0.5, 0.1, 1.093 + long_m])], "the tip's end", tip_z, low)      # noqa: E731
    assert say(lambda h, z, yaw: z < 1.36 or yaw == 90) == (
        "Room for the hand with the tip's end over an opening, 10 mm above the rim, the tool upright: over bottle the right hand (fingers forward with palm left) has no room at the held place, "
        "323 mm above the tip's end; there is room at the held place, turned 90 deg about the upright to the left.")                      # only the bare shaft would be low enough: not named
    assert "there is room when it holds the tool at most 303 mm above the tip's end (z 1.295 while it is in its stand), or at the held place, turned 90 deg" in say(lambda h, z, yaw: z < 1.40 or yaw == 90)
    assert say(lambda h, z, yaw: True) is None
    assert say(lambda h, z, yaw: False, tip_z=None).endswith("; neither lower on its handle nor turned about the upright.")


def test_the_start_line_only_with_the_switch(monkeypatch, room):
    monkeypatch.delenv("HOST2_TIP_HAND_AT", raising=False)
    assert not room.on()
    monkeypatch.setenv("HOST2_TIP_HAND_AT", "1")
    assert room.on()


def test_the_stand_on_another_bench():
    d, n = case(done=1)
    n.update(what="back", mouth=None, over=False, hand_at=[0.7, 3.47, 1.276])
    n.pop("in")
    s = sess([0.40, -0.10, 1.30])
    s.bs.stations = {k: {"origin_xy": (0.8, y), "direction_xy": (0.0, 1.0)} for k, y in (("ws_gc", 4.3), ("pads_analysis", 7.6))}
    s.step, s.inner = {"stations": ["ws_gc", "pads_analysis"]}, NS(_dock_pose=lambda t: ([0.5, 4.2, 0.95], None))
    NW.tip_more(s, tool(), "right", d, n, [0.40, -0.10, 1.00], [0, 0, 0.3])
    t = NW.text(d)
    assert "; its stand is 3.5 m from the robot, at the station ws_gc: a move goes no farther than 1.5 m from where the robot stands; let go within" in t and "hand at" not in t


def test_a_lower_hold_is_not_said_to_help_where_the_pipette_itself_is_in_the_way(monkeypatch):
    """HOST2_LOWER_TRUE: PLGA k 53, the balance's roof shut over the vial: "the held pipette would be 7 mm inside mt_xpr204e; ...; held 20 mm lower on its handle, turned as now, it does"."""
    def ask(part):
        d, n = case()
        d["at"] = [0.40, -0.10, 0.92]
        NW.tip_more(sess([0.40, -0.10, 1.30], lambda *a: {"free": False, "why": "goal_inside", "part": part, "thing": "mt_xpr204e", "mm": 7}, lambda bs, h, p, R, skip: p[2] < 1.32),
                    tool(), "right", d, n, [0.40, -0.10, 0.92], [0, 0, 0.38])
        return n["room"].get("lower_mm"), NW.text(d)
    monkeypatch.delenv("HOST2_LOWER_TRUE", raising=False)
    assert ask("held pip")[0] == 80
    monkeypatch.setenv("HOST2_LOWER_TRUE", "1")
    low, text = ask("held pip")
    assert low is None and text.endswith("does it stand clear there")
    assert ask("right_wrist_yaw_link")[0] == 80
