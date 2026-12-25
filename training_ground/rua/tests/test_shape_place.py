"""HOST2_SHAPE_KEEPS_PLACE (rua/host2/shape_place.py): hand(h, shape) of an empty hand keeps the place the hand was sent to."""
import copy
import importlib
import math
from types import SimpleNamespace as NS

import types

import pytest

from rua.host2 import hand_words as HW
from rua.host2 import shape_place as SP

BODIES = ("unitree_g1d_dex3", "unitree_h2plus")
Q = (0.0, 0.0, 0.0, 1.0)


class Body:
    """A hand that goes where it is sent; `wall` = no further in x than that while the hand is open."""

    def __init__(self, spec, room, wall=None):
        self.spec, self.room, self.wall, self.asked = spec, room, wall, []
        self.h = {"left": dict(shape="open", xyz=[0.4, 0.2, 1.0], quat_xyzw=list(Q), opening_m=0.17), "right": dict(shape="open", xyz=[0.4, -0.2, 1.0], quat_xyzw=list(Q), opening_m=0.17)}

    def observe(self, _bs):
        return {"hands": copy.deepcopy(self.h)}

    def validate_action(self, a):
        return dict(a)

    def openings(self, _bs, hand, poses, tried=None):
        self.asked.append(poses)
        return {s: [o for o in self.room.get(s, ())] for s in poses}


def sess(body, room, wall=None, wide=0.012, near=True):
    M = importlib.import_module(f"rua.bodies.{body}.spec")
    ad = Body(M.SPEC, room, wall)
    ad.name = body
    s = NS(ad=ad, bs=None, spec=M.SPEC, step={"verb_class": "pick"}, sim_s=0.0, done=[], _item_now=lambda: None, _thing_wide=lambda: wide, _in_the_gap=lambda h, a: None, _near_point=lambda f, o: None)
    SP._near = lambda *a, **k: near
    return s


def plain(s):
    def f(a):
        s.done.append(a)
        h, out = s.ad.h[a["hand"]], {"control": a["control"], "status": "reached", "steps": 10}
        if a["control"] == "move":
            p = list(a["xyz"])
            if s.ad.wall is not None and h["shape"] == "open" and p[0] > s.ad.wall:
                p[0], out["status"], out["reason"] = s.ad.wall, "stopped", "goal_inside"
            h["xyz"], h["quat_xyzw"] = p, list(a.get("quat_xyzw") or h["quat_xyzw"])
        else:
            h["shape"], v = a["shape"], a.get("value")
            if v == -1:
                h["opening_m"] = 0.0
            else:
                h["opening_m"] = (v + 1) / 2 * s.spec.shapes[a["shape"]]["aperture_max_m"]
            out["measured_opening_m"] = h["opening_m"]
        return out
    return f


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv(SP.ENV, "1")
    near = SP._near
    yield
    SP._near = near


def grip(s, h):
    v = s.ad.h[h]
    return HW.shift(v["xyz"], v["quat_xyzw"], SP._offs(s, h)[v["shape"]])


def go(s, h, p):
    """The model's move of the hand's grip point to p, as step_session sends it, and what session.act keeps of it."""
    was = SP._hand(s, h)
    a = {"control": "move", "hand": h, "xyz": HW.shift(p, was["quat_xyzw"], SP._offs(s, h)[was["shape"]], -1.0)}
    out = plain(s)(a)
    SP.remember(s, a, out, was)
    s.done.clear()
    return out


@pytest.mark.parametrize("body", BODIES)
@pytest.mark.parametrize("h", ("left", "right"))
def test_the_new_shapes_point_comes_to_where_the_hand_was_sent(body, h):
    s = sess(body, {"tip": [0.05]})
    p = [0.5, 0.2 if h == "left" else -0.2, 1.0]
    go(s, h, p)
    assert math.dist(grip(s, h), p) < 1e-3
    out = SP.hand(s, {"control": "hand", "hand": h, "shape": "tip", "value": -1.0}, plain(s))
    assert [a["control"] for a in s.done] == ["move", "hand", "move", "hand"]              # back, the shape, there, closed
    assert s.done[0]["xyz"][0] < s.done[2]["xyz"][0] - 0.05 and s.done[1]["value"] > -1 and s.done[3]["value"] == -1.0
    assert math.dist(grip(s, h), p) < 1.5e-3 and out["kept"]["short_mm"] < 1.5 and out["steps"] == 40
    assert "is at [" in SP.say(out)


@pytest.mark.parametrize("body", BODIES)
def test_a_move_the_open_hand_stopped_short_is_made_up_for(body):
    s = sess(body, {"tip": [0.03, 0.04]}, wall=0.45)
    assert go(s, "right", [0.5, -0.2, 1.0])["status"] == "stopped"
    out = SP.hand(s, {"control": "hand", "hand": "right", "shape": "tip", "value": -1.0}, plain(s))
    assert out["kept"]["came_open_mm"] == 40 and math.dist(grip(s, "right"), [0.5, -0.2, 1.0]) < 1.5e-3


def test_no_room_there_is_as_before_and_said():
    s = sess("unitree_g1d_dex3", {"tip": []}, wall=0.45)
    go(s, "right", [0.5, -0.2, 1.0])
    a = {"control": "hand", "hand": "right", "shape": "tip", "value": -1.0}
    out = SP.hand(s, a, plain(s))                                                          # nothing where it would close from here: the fingers stay
    assert s.done == [] and out["not_closed"] and out["reason"] == "no_room" and "the fingers did not move" in SP.say(out)
    s._near_point = lambda f, o: "vial"
    out = SP.hand(s, a, plain(s))
    assert [x["control"] for x in s.done] == ["hand"] and "no room there" in SP.say(out)


def test_opened_into_another_shape_without_room_the_fingers_stay_and_the_same_shape_opens_in_place():
    s = sess("unitree_g1d_dex3", {"tip": []}, wall=0.45)
    go(s, "right", [0.5, -0.2, 1.0])
    out = SP.hand(s, {"control": "hand", "hand": "right", "shape": "tip", "value": 1.0}, plain(s))
    assert s.done == [] and "however far open" in SP.say(out) and "on nothing" not in SP.say(out)
    s.ad.h["right"]["shape"] = "tip"
    assert SP.hand(s, {"control": "hand", "hand": "right", "shape": "tip", "value": 1.0}, plain(s)) is None


def test_room_for_less_than_the_thing_is_wide_is_said():
    s = sess("unitree_g1d_dex3", {"tip": [0.02]}, wide=0.03)
    go(s, "right", [0.5, -0.2, 1.0])
    out = SP.hand(s, {"control": "hand", "hand": "right", "shape": "tip", "value": -1.0}, plain(s))
    assert s.done == [] and "for no more than 20 mm of opening" in SP.say(out)


def test_a_finger_in_the_way_of_the_shape_goes_higher_and_tries_again():
    s = sess("unitree_g1d_dex3", {"tip": [0.05]})
    go(s, "right", [0.5, -0.2, 1.0])
    f, met = plain(s), []

    def g(a):
        out = f(a)
        if a["control"] == "hand" and not met:
            met.append(1)
            out.update(status="stopped", reason="contact")
        return out
    SP.hand(s, {"control": "hand", "hand": "right", "shape": "tip", "value": -1.0}, g)
    assert [a["control"] for a in s.done] == ["move", "hand", "move", "hand", "move", "hand"] and s.done[2]["xyz"][2] > s.done[0]["xyz"][2] + 0.03


def test_a_hand_with_a_thing_the_same_shape_and_a_moved_hand():
    s = sess("unitree_g1d_dex3", {"tip": [0.05], "power": [0.09]})
    go(s, "right", [0.5, -0.2, 1.0])
    assert SP.hand(s, {"control": "hand", "hand": "right", "shape": "power", "value": -1.0}, plain(s)) is None          # power and open have one grip point (a pick)
    s.ad.h["right"]["gripped"] = "vial"
    assert SP.hand(s, {"control": "hand", "hand": "right", "shape": "tip", "value": -1.0}, plain(s)) is None
    s.ad.h["right"].pop("gripped")
    s.ad.h["right"]["xyz"][2] += 0.05                                                      # moved by something else since: the place is where its grip point is now
    at = grip(s, "right")
    SP.hand(s, {"control": "hand", "hand": "right", "shape": "tip", "value": 1.0}, plain(s))
    assert math.dist(grip(s, "right"), at) < 1.5e-3 and [a["control"] for a in s.done] == ["move", "hand", "move"]
    assert s.ad.h["right"]["opening_m"] == pytest.approx(0.05, abs=1e-3)


def test_with_nothing_near_the_shape_changes_in_place():
    s = sess("unitree_g1d_dex3", {"tip": [0.05]}, near=False)
    go(s, "left", [0.5, 0.2, 1.2])
    SP.hand(s, {"control": "hand", "hand": "left", "shape": "tip", "value": 1.0}, plain(s))
    assert [a["control"] for a in s.done] == ["hand", "move"]


@pytest.mark.parametrize("body", BODIES)
def test_the_manual_says_what_holds(body, monkeypatch):
    M = importlib.import_module(f"rua.bodies.{body}.manual")
    on = M.short("pick")["robot"]
    monkeypatch.setenv(SP.ENV, "0")
    off = M.short("pick")["robot"]
    assert SP.WORDS in on and SP.WORDS not in off and "closes beside the thing by that much" in off and "closes beside the thing by that much" not in on


def test_only_the_models_own_hand_call_goes_through_it(monkeypatch):
    """not the regrip inside turn(), not the helper: both give the body their actions (ad.act), the switch sits in the session's own act."""
    import inspect

    from rua.host2 import session as HS
    from rua.host2.labtask import assist as AS
    asked = []
    monkeypatch.setattr(SP, "hand", lambda sess, a, plain: asked.append(a["shape"]) or {"control": "hand", "status": "reached", "kept": {}})
    cls = next(c for _, c in inspect.getmembers(HS, inspect.isclass) if "_act_main" in vars(c))
    me = NS(ad=NS(act=lambda bs, a: {"outcome": {"status": "reached"}}, observe=lambda bs: {"hands": {}}), bs=None, press_hand=None, shape_cmd={}, _in_place=False, _item_now=lambda: None, ctx=None,
            _knocked=lambda: [], _knocked_told={}, _peak=[], _peak_on=False, step={}, inner=NS(station=None), station=None)
    me._act_main = lambda a: cls._act_main(me, a)
    for a in ({"control": "turn", "hand": "left", "axis": [0, 0, 1], "angle_deg": 30.0, "regrip": True}, {"control": "tuck", "hand": "both"}, {"control": "hold", "steps": 3}):
        me._act_main(a)
    assert asked == []
    assert me._act_main({"control": "hand", "hand": "left", "shape": "tip", "value": -1.0})["kept"] == {} and asked == ["tip"]
    monkeypatch.setenv(SP.ENV, "0")
    assert "kept" not in me._act_main({"control": "hand", "hand": "left", "shape": "tip", "value": -1.0}) and asked == ["tip"]
    assert "shape_place" not in inspect.getsource(AS) and all("shape_place" not in inspect.getsource(importlib.import_module(f"rua.bodies.{b}.session")) for b in BODIES)


@pytest.mark.parametrize("at", ("move", "hand", "last"))
def test_what_the_other_hand_loses_on_the_way_is_said(at):
    """an inner motion's own outcome names it (session._act_main, HOST2_HELD_LOSS); the call's did not."""
    from rua.host2 import step_session as SS
    s = sess("unitree_g1d_dex3", {"tip": [0.05]})
    go(s, "right", [0.5, -0.2, 1.0])
    f, n = plain(s), []

    def g(a):
        out = f(a)
        n.append(a["control"])
        if a["control"] == at and n.count(at) == 1 or at == "last" and a["control"] == "hand" and a["value"] == -1.0:
            out["left_hand"] = {"left": "vial_a_1"}
        return out
    a = {"control": "hand", "hand": "right", "shape": "tip", "value": -1.0}
    out = SP.hand(s, a, g)
    assert out["left_hand"] == {"left": "vial_a_1"}
    assert "the left hand no longer holds" in SS.say(a, out)


@pytest.mark.parametrize("room, cmd", (({"tip": []}, 1.0), ({"tip": [0.05]}, -1.0)))
def test_fingers_that_stayed_open_do_not_count_as_told_to_close(room, cmd, monkeypatch):
    """(its F6): shape_cmd said -1 after 'the fingers did not move'."""
    from rua.host2 import session as HS
    cls = next(c for c in vars(HS).values() if isinstance(c, type) and "_act_main" in vars(c))
    monkeypatch.setenv(SP.ENV, "1")
    s = sess("unitree_g1d_dex3", room)
    go(s, "right", [0.5, -0.2, 1.0])
    f = plain(s)
    s.ad.act = lambda bs, a: {"outcome": f(a)}
    s.__dict__.update(press_hand=None, shape_cmd={"right": 1.0, "left": None}, _in_place=False, ctx=None, _knocked=lambda: [], _knocked_told={}, _peak=[], _peak_on=False, inner=NS(station=None), station=None)
    s._act_main = lambda a: cls._act_main(s, a)
    out = s._act_main({"control": "hand", "hand": "right", "shape": "tip", "value": -1.0})
    assert (out.get("reason") == "no_room") == (not room["tip"]) and s.shape_cmd["right"] == cmd


@pytest.mark.parametrize("room_mm, here", ((50, True), (30, False), (0, False)))
def test_opening_is_refused_only_without_room_where_the_hand_stands(room_mm, here):
    """a hand 100 mm short of a goal inside a rack was not opened though it stood in free air; an earlier check: room for a smaller opening (30 of 46 mm) is not room for the one asked."""
    s = sess("unitree_g1d_dex3", {"nip": []}, wall=0.45)
    go(s, "right", [0.55, -0.2, 1.0])
    s.ad.openings = lambda _bs, hand, poses, tried=None: {S: [1e-3 * o for o in (tried or {S: (20, 46)})[S] if o <= room_mm and math.dist(xyz, s.ad.h[hand]["xyz"]) < 1e-6] for S, (xyz, _R) in poses.items()}
    s.done.clear()
    out = SP.hand(s, {"control": "hand", "hand": "right", "shape": "nip", "value": 1.0}, plain(s))
    assert [a["control"] for a in s.done] == (["hand"] if here else []) and (s.ad.h["right"]["shape"] == "nip") == here
    assert ("the fingers moved where the hand stood" if here else "the fingers did not move") in SP.say(out) and out.get("reason") == (None if here else "no_room")


@pytest.mark.parametrize("body", BODIES)
def test_a_hand_that_leaves_does_not_come_back(body, monkeypatch):
    """12-23: the hand() before a move of its own (note LEAVING) draws back, takes the shape and stays there; no room at the old place is no matter."""
    monkeypatch.setenv(SP.ENV, "1")
    s = sess(body, {})                                       # room for no shape anywhere: without the note the fingers would not move
    s._sent_to = {"left": {"p": [0.4, 0.2, 1.0], "q": list(Q), "at": [0.4, 0.2, 1.0], "short": 0.0, "why": None}}
    x0 = list(s.ad.h["left"]["xyz"])
    a = {"control": "hand", "hand": "left", "shape": "pinch", "value": 0.2, "note": SP.LEAVING}
    out = SP.hand(s, a, plain(s))
    assert [d["control"] for d in s.done] == ["move", "hand"] and s.ad.h["left"]["shape"] == "pinch" and out["status"] == "reached"
    assert SP.BACK_MIN_M < math.dist(s.ad.h["left"]["xyz"], x0) < 0.14
    assert "drew the hand" in SP.say(out) and "no room" not in SP.say(out)
    s = sess(body, {}, near=False)                           # nothing near: the fingers alone, as ever
    assert SP.hand(s, a, plain(s)) is None and not s.done


@pytest.mark.parametrize("cls,on,opens", [("door", "1", 0.040), ("door", "0", 0.126), ("pick", "1", 0.126)])
def test_a_doors_bar_is_closed_on_from_the_smallest_opening(monkeypatch, cls, on, opens):
    """from the widest opening the thumb came in behind the free edge of the leaf (HOST2_BAR_NARROW)."""
    monkeypatch.setenv("HOST2_BAR_NARROW", on)
    assert SP.width([0.040, 0.055, 0.126], 0.0, None, SP.bar({"verb_class": cls})) == opens
    assert SP.width([0.040, 0.055, 0.126], 0.0, 0.055, SP.bar({"verb_class": cls})) == 0.055            # an opening asked for is what comes
    if on == "1" and cls == "door":                                                                      # the furnace's bar is 32 mm thick, 40 mm leave 4 mm to each side
        assert SP.width([0.040, 0.055, 0.126], 0.0, None, True, 0.016) == 0.040 and SP.width([0.040, 0.055, 0.126], 0.0, None, True, 0.032) == 0.055
        assert SP.width([0.040], 0.0, None, True, 0.032) == 0.040                                       # nothing wider has room there: as today
    s = sess("unitree_g1d_dex3", {"pinch": [0.040, 0.055, 0.126]}, wide=0.0)
    s.step = {"verb_class": cls}
    f = plain(s)
    f(dict(control="move", hand="right", xyz=[0.5, -0.2, 1.0]))
    SP.remember(s, dict(control="move", hand="right", xyz=[0.5, -0.2, 1.0]), {"status": "reached"}, None)
    SP.hand(s, dict(control="hand", hand="right", shape="pinch", value=-1.0), f)
    first = [a for a in s.done if a["control"] == "hand"][0]
    assert first["shape"] == "pinch"
    from rua.bodies._twohand import contract as TC
    assert first["value"] != -1.0 and TC.aperture_m(s.spec, "pinch", first["value"]) == pytest.approx(opens, abs=1e-3)


def test_how_thick_the_bar_is(monkeypatch):
    from rua.skills import _facts as F
    s = types.SimpleNamespace(step={"verb_class": "door", "instrument": "nabertherm_l9", "gesture": {"joint": "door_joint"}})
    monkeypatch.setattr(F, "part_geometry", lambda sess, iid, j, unit=None: {"grip": {"h": [0.146, 0.016, 0.016]}})
    assert SP.bar_wide(s) == pytest.approx(0.032)
    monkeypatch.setattr(F, "part_geometry", lambda *a, **k: {})
    assert SP.bar_wide(s) == 0.0


@pytest.mark.parametrize("on", ["1", "0"])
def test_a_doors_bar_the_opening_is_said_and_one_that_was_named_stays(monkeypatch, on):
    """Two conditions."""
    monkeypatch.setenv("HOST2_BAR_NARROW", on)
    s = sess("unitree_g1d_dex3", {"pinch": [0.040, 0.055, 0.126]}, wide=0.0)
    s.step = {"verb_class": "door"}
    f, at = plain(s), dict(control="move", hand="right", xyz=[0.5, -0.2, 1.0])
    f(dict(at))
    SP.remember(s, dict(at), {"status": "reached"}, None)
    out = SP.hand(s, dict(control="hand", hand="right", shape="pinch", value=-1.0), f)
    assert ("it came there open 40 mm (there is room for 126 mm)" in SP.say(out)) is (on == "1") and "came there open" not in SP.say(dict(out, kept={k: v for k, v in out["kept"].items() if k != "narrow"}))
    from rua.bodies._twohand import contract as TC
    s = sess("unitree_g1d_dex3", {"pinch": [0.040, 0.055, 0.126]}, wide=0.0)                         # the model names 55 mm first: 55 mm it is, and the closing after it starts from there
    s.step = {"verb_class": "door"}
    f = plain(s)
    f(dict(at))
    SP.remember(s, dict(at), {"status": "reached"}, None)
    v55 = round(2.0 * 0.055 / TC.aperture_m(s.spec, "pinch", 1.0) - 1.0, 3)
    out = SP.hand(s, dict(control="hand", hand="right", shape="pinch", value=v55), f)
    assert out["commanded_opening_m"] == pytest.approx(0.055, abs=1e-3) and "came there open" not in SP.say(out)
    n = len(s.done)
    assert SP.hand(s, dict(control="hand", hand="right", shape="pinch", value=-1.0), f) is None and len(s.done) == n                 # None: it closes where it stands, as open as it is


@pytest.mark.parametrize("gaps,back", [({66: 4.9, 86: 1.2, 106: -8.7}, 66), ({66: 8.1, 86: -4.4, 106: 0.4}, 66), ({66: 30, 86: 12, 106: 11}, 106), ({66: 30, 86: 12, 106: 4}, 86), ({66: 30, 86: 5, 106: 12}, 66),
                                       ({66: -1, 86: -5, 106: 3}, 106), ({66: 6, 86: 6, 106: 6}, 106)])
def test_no_place_with_the_room_the_one_with_the_most(monkeypatch, gaps, back):
    """the two recorded knocks played by hand, and what is tight on the way."""
    monkeypatch.setenv("HOST2_BACK_ROOM", "1")
    s = sess("unitree_g1d_dex3", {"pinch": [0.1]}, wide=0.012)
    s.ad.gap_at = lambda bs, h, p, R: 1e-3 * gaps[round(1e3 * (0.5 - p[0]))]
    assert SP._how_far(s, "right", [0.5, -0.2, 1.0], list(Q), (1.0, 0.0, 0.0), 0.012) == pytest.approx(1e-3 * back)


@pytest.mark.parametrize("on,wide,behind,back", [("1", 0.012, 0.18, 0.086), ("1", 0.012, 0.60, 0.106), ("0", 0.012, 0.18, 0.106), ("1", 0.060, 0.18, 0.130), ("1", 0.0, 0.18, 0.100), ("1", 0.012, 0.10, 0.106)])
def test_it_goes_back_less_far_where_something_stands_behind(monkeypatch, on, wide, behind, back):
    """HOST2_BACK_ROOM: a vial 180 mm on the robot's side of the asked one was knocked over by the thumb drawn back over it.  The thumb of the open hand hangs 69 mm behind the grip point."""
    monkeypatch.setenv("HOST2_BACK_ROOM", on)
    s, went = sess("unitree_g1d_dex3", {"pinch": [0.1]}, wide=wide), []
    s.ad.gap_at = lambda bs, h, p, R: p[0] - 0.069 - (0.5 - behind)
    SP._back(s, "right", {"xyz": [0.5, -0.2, 1.0], "quat_xyzw": list(Q)}, lambda **k: went.append(k) or s.ad.h["right"].update(xyz=list(k["xyz"])) or {"status": "reached"}, wide)
    assert went[0]["xyz"][0] == pytest.approx(0.5 - back, abs=1e-6) and len(went) == 1
