"""HOST2_FITS_SHUT: a part asked shut, a grip that is its own leaf or stands little out of it: the start text says how a hand stands clear there too."""
import json
import math
import os
from types import SimpleNamespace as NS

import numpy as np

from rua.skills.door import facts as DF
from rua.skills.door import far as FAR
from rua.skills.door import shutfits as SF
from rua.skills.door.swing import Part
from rua.tests import needs

I = np.eye(3)
LEAF, BAR = ((0.70, 0.30, 1.0), I, (0.01, 0.30, 0.9)), ((0.65, 0.05, 1.0), I, (0.008, 0.008, 0.1))


def part(kind="revolute", boxes=(LEAF, BAR)):
    return Part(kind, (0.70, 0.60, 0.0), (0, 0, 1.0) if kind == "revolute" else (1.0, 0, 0), list(boxes), opens=-1.0 if kind == "revolute" else 1.0)


def ask(monkeypatch, P, v, goal, grip=None):
    from rua.skills import _facts as AF
    asked = []
    monkeypatch.setattr(DF, "fits_at", lambda s, p, where, seen=None, **k: asked.append(([round(float(x), 3) for x in p], where)) or seen.append("a hold") or ["CLEAR."])
    monkeypatch.setattr(AF, "part_geometry", lambda *a, **k: {"grip": grip} if grip else {})
    monkeypatch.setattr(FAR, "held_lines", lambda s, P_, v_, g_, seen, bar=None: [f"HELD {len(seen)} BAR {round(1e3 * bar)}"])
    return SF.lines(NS(step={"instrument": "i", "gesture": {"joint": "j"}}), P, v, goal), asked


def test_a_door_asked_shut_is_told_what_one_asked_open_is_told(monkeypatch):
    monkeypatch.setenv("HOST2_DOOR_FACTS5", "1")
    monkeypatch.delenv("HOST2_FITS_NEAR", raising=False)
    P, open_ = part(), -math.radians(90.0)
    assert ask(monkeypatch, P, 0.0, open_) == ([], [])                          # opened: way_lines says it already
    L, asked = ask(monkeypatch, P, open_, 0.0)
    assert L == ["CLEAR.", "HELD 1 BAR 16"] and asked == [([round(float(x), 3) for x in P.boxes(open_)[1][0]], "the middle of its grip")]
    monkeypatch.setenv("HOST2_DOOR_FACTS5", "0")
    assert ask(monkeypatch, P, open_, 0.0)[0] == ["CLEAR."]


def test_a_handle_that_is_its_own_leaf_and_a_grip_that_stands_little_out_are_asked_for(monkeypatch):
    monkeypatch.setenv("HOST2_DOOR_FACTS5", "0")
    vent = part(boxes=[((0.47, -0.23, 1.3), I, (0.005, 0.02, 0.005))])
    for v, goal in ((0.0, -1.5), (-1.5, 0.0)):                                  # both ways
        L, asked = ask(monkeypatch, vent, v, goal, {"c": [0.47, -0.23, 1.3], "h": [0.005, 0.02, 0.005]})
        assert L == ["CLEAR."] and asked == [([0.47, -0.23, 1.3], "the middle of its grip")]
    top = part("prismatic", [((0.70, 0.02, 1.227), I, (0.083, 0.086, 0.002)), ((0.63, 0.02, 1.234), I, (0.007, 0.011, 0.005))])
    assert ask(monkeypatch, top, 0.0, 0.15, {"c": [0.63, 0.02, 1.234], "h": [0.007, 0.011, 0.005]})[0] == ["CLEAR."]


def test_nothing_is_said_of_a_part_without_a_grip_a_hand_closes_round(monkeypatch):
    bare = part(boxes=[LEAF])
    assert ask(monkeypatch, bare, -1.5, 0.0) == ([], [])
    assert ask(monkeypatch, bare, -1.5, 0.0, {"c": [0.7, 0.3, 1.0], "h": [0.01, 0.30, 0.9]}) == ([], [])       # its "grip" is the whole leaf


def test_the_switch(monkeypatch):
    monkeypatch.delenv("HOST2_FITS_SHUT", raising=False)
    assert not SF.on()
    monkeypatch.setenv("HOST2_FITS_SHUT", "1")
    assert SF.on()



def lid(monkeypatch, sill=None, gap=0.05):
    """A front flap 0.23 m high, hinged at its top, with a lip along its lower edge (the mixer's); sill: a thing that stands so far under it (m).  The robot stands at x 0.2."""
    from rua.skills import _facts as AF
    flap = Part("revolute", (0.90, 0.05, 1.25), (0, 1.0, 0), [((0.585, 0.05, 1.10), I, (0.0015, 0.10, 0.117)), ((0.588, 0.05, 0.985), I, (0.005, 0.10, 0.003))], opens=1.0, friction=1.5)
    monkeypatch.setattr(AF, "part_geometry", lambda *a, **k: {"grip": {"c": [0.588, 0.05, 0.985]}, "gap": gap})
    monkeypatch.setattr(AF, "way", lambda s, n: str([round(float(x), 2) + 0.0 for x in n]))
    monkeypatch.setattr(AF, "at", lambda s, p: str([round(float(x), 2) for x in p]))

    def free(o, n, length):
        if n[2] < -0.9:                                                         # down: to the sill
            return length if sill is None else max(0.0, min(length, float(o[2]) - (0.982 - sill)))
        return length if n[0] < -0.9 and o[2] < 0.982 else 0.0                  # toward the robot: under the lip only, the flap itself is in the way
    monkeypatch.setattr(SF, "_free", free)
    return NS(step={"instrument": "i", "gesture": {"joint": "j"}}, _o0=lambda: [0.0, 0.0, 0.0], bs=None, ad=NS(base_xy_yaw=lambda bs: (0.2, 0.05, 0.0))), flap


def test_a_shut_lid_is_told_the_side_under_its_lip_and_not_its_inner_side(monkeypatch):
    monkeypatch.setenv("HOST2_DOOR_FACTS5", "1")
    monkeypatch.setenv("HOST2_FITS_SHUT", "2")
    s, P = lid(monkeypatch)
    assert P.toward(P.boxes(0.0)[1][0], 1.0)[2] > 0.5 and float(DF.outward(P, 0.0)[0]) < -0.9      # it opens upward and toward the robot
    was = FAR.push_lines(s, P, 0.0, 1.75)
    assert len(was) == 1 and "that looks along [1.0, 0.0, 0.0]" in was[0]       # today: the side behind the shut flap
    L = SF.pushed(s, P, 0.0, 1.75, ["TOUCHES.", *was, "LAST."])
    assert L[0] == "TOUCHES." and L[2] == "LAST." and len(L) == 3
    assert L[1].startswith("A push without a hold moves it toward the asked value from where it stands now on: the side of it that looks along [0.0, 0.0, -1.0], free to a finger over 190 x ")
    assert "0.98]" in L[1] and "pushed along [0.0, 0.0, 1.0] with" in L[1] and "room in front" not in L[1]
    assert SF.pushed(s, P, 0.0, 1.75, ["The grip held so, ..: none in the left hand."])[1:] == [L[1]]       # no arm goes round with the hold: the same side
    for at in (["The grip held so, ..: 77 deg in the left hand."], ["TOUCHES."], ["A hold."]):
        assert SF.pushed(s, P, 0.0, 1.75, list(at)) == at
    assert SF.pushed(s, P, 0.8, 1.75, was) == was and SF.pushed(s, P, 1.75, 0.0, was) == was       # it stands open, or is asked shut: as before
    s, P = lid(monkeypatch, gap=0.006)                                          # a grip 6 mm out of its leaf: a hold that stands clear there is told, and the side under the lip too
    at = ["The grip held so, ..: 77 deg in the left hand."]
    assert SF.pushed(s, P, 0.0, 1.75, list(at)) == at + [L[1]]
    from rua.skills import _facts as AF                                         # the piece that stood out of it is not in the scene: a plain leaf, the side under it stays named (PLGA k 89 lost that line)
    for q, more in (({"was": {"c": [0.588, 0.05, 0.985]}}, [L[1]]), ({}, [])):
        monkeypatch.setattr(AF, "part_geometry", lambda *a, q=q, **k: q)
        assert SF.pushed(s, P, 0.0, 1.75, list(at)) == at + more
    s, P = lid(monkeypatch, gap=0.006)
    at += ["Behind the leaf's free edge the housing has a recess for fingers: .."]
    assert SF.pushed(s, P, 0.0, 1.75, list(at)) == at
    s, P = lid(monkeypatch, sill=0.062)
    assert "60 mm of room in front of it" in SF.pushed(s, P, 0.0, 1.75, was)[0]
    s, P = lid(monkeypatch, sill=0.01)
    assert SF.pushed(s, P, 0.0, 1.75, ["X.", *was]) == ["X."]                   # no finger gets under it: the inner side is not named all the same
    monkeypatch.setenv("HOST2_FITS_SHUT", "1")
    assert SF.pushed(s, P, 0.0, 1.75, was) == was


def test_a_flap_with_a_bar_keeps_the_side_named(monkeypatch):
    monkeypatch.setenv("HOST2_DOOR_FACTS5", "1")
    monkeypatch.setenv("HOST2_FITS_SHUT", "2")
    s, _ = lid(monkeypatch)
    P = Part("revolute", (0.608, -0.02, 1.135), (0, -1.0, 0), [((0.626, -0.02, 1.282), I, (0.02, 0.197, 0.147)), ((0.579, -0.02, 1.395), I, (0.016, 0.146, 0.016))], opens=1.0, friction=1.0)
    was = FAR.push_lines(s, P, 0.0, 1.571)
    assert "its grip that looks along [0.0, 0.0, 1.0]" in was[0] and SF.pushed(s, P, 0.0, 1.571, was) == was


def test_the_lines_ask_at_the_grip_the_text_names(monkeypatch):
    """The mixer's block: a plate with the front edge as its grip, a heater hangs 0.11 m under it: grip_index took the heater's end."""
    from rua.host2.labtask.stand_clear import grip_index
    from rua.skills import _facts as AF
    P = Part("revolute", (0.66, 0.10, 1.205), (0, 1.0, 0), [((0.615, 0.10, 1.207), I, (0.05, 0.056, 0.013)), ((0.605, 0.10, 1.223), I, (0.02, 0.05, 0.003)), ((0.616, 0.06, 1.085), I, (0.001, 0.001, 0.003))], opens=1.0)
    grip = {"c": [0.605, 0.10, 1.223], "h": [0.02, 0.05, 0.003]}
    monkeypatch.setattr(AF, "part_geometry", lambda *a, **k: {"grip": grip, "v": 0.0})
    s = NS(step={"instrument": "i", "gesture": {"joint": "j"}})
    assert grip_index(P) == 2
    SF.mark(s, P, "i", "j")
    assert grip_index(P) == 1
    turned = [round(float(x), 4) for x in P.move(np.array(grip["c"]), 0.8)]     # read while it stands open: the grip is said where it is now
    Q = Part("revolute", (0.66, 0.10, 1.205), (0, 1.0, 0), list(P._boxes) if hasattr(P, "_boxes") else P.boxes(0.0), opens=1.0)
    monkeypatch.setattr(AF, "part_geometry", lambda *a, **k: {"grip": {"c": turned, "h": grip["h"]}, "v": 0.8})
    SF.mark(s, Q, "i", "j")
    assert grip_index(Q) == 1
    B = part()                                                                  # a bar in front of its leaf: the same piece in both, nothing to mark
    monkeypatch.setattr(AF, "part_geometry", lambda *a, **k: {"grip": {"c": list(BAR[0]), "h": list(BAR[2])}, "v": 0.0})
    SF.mark(s, B, "i", "j")
    assert getattr(B, "grip_i", None) is None and grip_index(B) == 1
    H = Part("revolute", (0.66, 0.10, 1.205), (0, 1.0, 0), P.boxes(0.0), opens=1.0)                              # that edge piece is not in the scene; asked open its place is meant still (PLGA k 89, read in a room 18:55: the heater's end was named)
    monkeypatch.setattr(AF, "part_geometry", lambda *a, **k: {"was": grip, "v": 0.0})
    SF.mark(s, H, "i", "j")
    assert grip_index(H) == 1
    N = Part("revolute", (0.66, 0.10, 1.205), (0, 1.0, 0), P.boxes(0.0), opens=1.0)
    monkeypatch.setattr(AF, "part_geometry", lambda *a, **k: {"v": 0.0})
    SF.mark(s, N, "i", "j")
    assert getattr(N, "grip_i", None) is None


def test_a_marked_grip_says_which_side_is_out(monkeypatch):
    """The photo reactor's lid slides back in its own plane; what hangs into the reactor reaches further from the lid's plane than the ledge a hand takes: "out" was down, into the box."""
    from rua.skills import _facts as AF
    P = Part("prismatic", (0.573, 0.10, 1.188), (0.99, 0, 0.12), [((0.573, 0.10, 1.188), I, (0.067, 0.067, 0.004)), ((0.573, 0.10, 1.198), I, (0.0055, 0.054, 0.003)), ((0.573, 0.10, 1.144), I, (0.02, 0.02, 0.002))], opens=1.0)
    s = NS(step={"instrument": "i", "gesture": {"joint": "j"}})
    monkeypatch.setattr(AF, "part_geometry", lambda *a, **k: {"grip": {"c": [0.573, 0.10, 1.198], "h": [0.0055, 0.054, 0.003]}, "v": 0.0})
    assert float(DF.outward(P, 0.0)[2]) < -0.9
    SF.mark(s, P, "i", "j")
    assert P.grip_i == 1 and float(DF.outward(P, 0.0)[2]) > 0.9


def test_a_sliding_lid_is_told_the_side_of_its_grip_a_finger_gets_to_and_not_what_hangs_into_the_box(monkeypatch):
    """The photo reactor: walls hang from its lid into the reactor; the ledge on it is 6 mm high.  Opened and shut."""
    from rua.skills import _facts as AF
    monkeypatch.setenv("HOST2_DOOR_FACTS5", "1")
    monkeypatch.setenv("HOST2_FITS_SHUT", "2")
    monkeypatch.setattr(AF, "way", lambda s, n: str([round(float(x), 2) + 0.0 for x in n]))
    monkeypatch.setattr(AF, "at", lambda s, p: str([round(float(x), 3) for x in p]))
    monkeypatch.setattr(AF, "part_geometry", lambda *a, **k: {"grip": {"c": [0.573, 0.10, 1.198], "h": [0.0055, 0.054, 0.003]}, "v": 0.0, "gap": 0.001})
    P = Part("prismatic", (0.573, 0.10, 1.188), (1.0, 0, 0), [((0.573, 0.10, 1.188), I, (0.067, 0.067, 0.004)), ((0.573, 0.10, 1.198), I, (0.0055, 0.054, 0.003)), ((0.52, 0.10, 1.144), I, (0.001, 0.04, 0.029))], opens=1.0, friction=1.8)
    s = NS(step={"instrument": "i", "gesture": {"joint": "j"}}, _o0=lambda: [0.0, 0.0, 0.0], bs=None, ad=NS(base_xy_yaw=lambda bs: (0.2, 0.10, 0.0)))
    SF.mark(s, P, "i", "j")
    monkeypatch.setattr(SF, "_free", lambda o, n, length: length)
    at = ["TOUCHES.", "A push without a hold moves it toward the asked value from where it stands now on: the side of it that hangs in the box."]
    L = SF.pushed(s, P, 0.0, 0.247, list(at))
    assert len(L) == 2 and L[0] == "TOUCHES." and "the side of its grip that looks along [-1.0, 0.0, 0.0], free to a finger over 103 x 6 mm, the middle of that at [0.568, 0.1, 1.198], pushed along [1.0, 0.0, 0.0] with 2 N" in L[1]
    L = SF.pushed(s, P, 0.247, 0.0, list(at))
    assert "the side of its grip that looks along [1.0, 0.0, 0.0]" in L[1] and "at [0.825, 0.1, 1.198], pushed along [-1.0, 0.0, 0.0]" in L[1]
    monkeypatch.setattr(SF, "_free", lambda o, n, length: length if abs(float(o[2]) - 1.198) < 0.5e-3 else 0.01)      # one row of the points looked at has room: its length is known, its width is not (a spectrometer's lid: "54 x 1 mm")
    L = SF.pushed(s, P, 0.0, 0.247, list(at))
    assert "free to a finger over 103 mm in a line, the middle of that at [0.568, 0.1, 1.198]" in L[1] and " x " not in L[1]
    monkeypatch.setattr(SF, "_free", lambda o, n, length: length if abs(float(o[2]) - 1.198) < 0.5e-3 and abs(float(o[1]) - 0.1) < 1e-3 else 0.01)      # one point: no side
    assert SF.pushed(s, P, 0.0, 0.247, list(at)) == ["TOUCHES."]
    monkeypatch.setattr(SF, "_free", lambda o, n, length: 0.01)                 # no finger gets there: nothing is said
    assert SF.pushed(s, P, 0.0, 0.247, list(at)) == ["TOUCHES."]
    monkeypatch.setenv("HOST2_FITS_SHUT", "1")
    assert SF.pushed(s, P, 0.0, 0.247, list(at)) == at


def test_a_part_asked_shut_with_no_clear_hold_is_told_the_side_a_push_shuts_it_by(monkeypatch):
    """HOST2_SHUT_PUSH: the mixer's block with a syringe in its port, asked shut."""
    from rua.skills import _facts as AF
    monkeypatch.setenv("HOST2_DOOR_FACTS5", "1")
    monkeypatch.delenv("HOST2_FITS_NEAR", raising=False)
    P, open_ = part(), -math.radians(90.0)
    holds = []
    monkeypatch.setattr(DF, "fits_at", lambda s, p, where, seen=None, **k: seen.extend(holds) or ["CLEAR." if holds else "TOUCHES."])
    monkeypatch.setattr(AF, "part_geometry", lambda *a, **k: {})
    monkeypatch.setattr(FAR, "held_lines", lambda s, P_, v_, g_, seen, bar=None: [f"HELD {len(seen)}"])
    monkeypatch.setattr(FAR, "push_lines", lambda s, P_, v_, g_: [f"PUSH {v_:.1f} {g_:.1f}"])
    s = NS(step={"instrument": "i", "gesture": {"joint": "j"}})
    monkeypatch.delenv("HOST2_SHUT_PUSH", raising=False)
    assert SF.lines(s, P, open_, 0.0) == ["TOUCHES.", "HELD 0"]
    monkeypatch.setenv("HOST2_SHUT_PUSH", "1")
    assert SF.lines(s, P, open_, 0.0) == ["TOUCHES.", "PUSH -1.6 0.0", "HELD 0"]
    assert SF.lines(s, P, 0.0, open_) == []                                      # asked open: way_lines says it already
    holds.append("a hold")
    assert SF.lines(s, P, open_, 0.0) == ["CLEAR.", "HELD 1"]                    # a clear hold is there: as before


def test_the_sides_of_the_mixers_block_are_those_of_the_pieces_in_the_scene(monkeypatch):
    """12-24 an earlier check after an earlier check: with the asset's own boxes at 77 deg the line named the asset's modelled syringe and outlet tube, both switched off in the scene."""
    from rua.skills import _facts as AF
    from rua.skills.door.swing import Part
    monkeypatch.setenv("HOST2_DOOR_FACTS5", "1")
    monkeypatch.setenv("HOST2_PUSH_ROOM", "1")
    monkeypatch.setattr(AF, "at", lambda s, p: [round(float(c), 3) for c in p])
    monkeypatch.setattr(AF, "way", lambda s, d, k=2: [round(float(c), 2) + 0.0 for c in d])
    BLOCK = json.load(open(os.path.join(os.path.dirname(__file__), "data_ignite_block_1224.json")))          # G.box_world of rotating_block_joint, hinge at [0.662, 0.059, 1.205]
    P = Part("revolute", BLOCK["point"], BLOCK["axis"], [(c, np.array(R), h) for c, R, h in BLOCK["boxes"]], opens=1.0, friction=0.05)
    P.hidden = frozenset(BLOCK["hidden"])
    s = NS(ad=NS(base_xy_yaw=lambda bs: (0.0, 0.0, 0.0)), bs=None, _o0=lambda: (0.0, 0.0, 0.0), reward_mem={})
    monkeypatch.delenv("HOST2_SHUT_PUSH", raising=False)
    was, up = FAR.push_lines(s, P, 1.35, 0.0)[0], FAR.push_lines(s, P, 0.0, 1.35)
    assert "made of 12 pieces" in was and ", 1.239]" in was and "at [0.669, 0.028, 1.263]" in was          # syringe_center, outlet
    monkeypatch.setenv("HOST2_SHUT_PUSH", "1")
    now = FAR.push_lines(s, P, 1.35, 0.0)[0]
    assert "looks along [0.98, 0.0, 0.22] (112 x 99 mm, its middle at [0.666, 0.096, 1.252])" in now and "made of 12" not in now and "0.669" not in now
    assert now.endswith("Whether a hand has room there was not looked at.")
    assert FAR.push_lines(s, P, 0.0, 1.35) == up                                                              # asked open: as before
    P.grip_i = max(i for i in range(len(P._b)) if i not in P.hidden)
    assert FAR.there(P)._b[FAR.there(P).grip_i] is P._b[P.grip_i] and P.hidden                                # the grip stays the same piece, the part itself is not changed


def test_a_piece_that_is_not_in_the_scene_is_no_grip_of_a_part_asked_shut(monkeypatch):
    """12-24 an earlier check after an earlier check: "Its grip: a box of 99 x 39 x 5 mm" of the mixer's block was the asset's own cartridge, switched off in the scene."""
    needs.lab()
    from rua.isaac import index as IX
    IX._ops()                                                                                                 # the build's modules without a simulator (as test_balance_frame_1223)
    from rua.skills import _facts as AF
    from rua.skills.door import swing as SW
    IID, J = "cytiva_nanoassemblrignite", "rotating_block_joint"
    BLOCK = json.load(open(os.path.join(os.path.dirname(__file__), "data_ignite_block_1224.json")))
    gone, q = {BLOCK["names"][i] for i in BLOCK["hidden"]}, {"type": "revolute", "lo": 0.0, "hi": 1.35}
    monkeypatch.setattr(SW, "hidden", lambda iid: set(gone))                                                  # (the build's own list, slots_index hidden_parts: not on the test's path)
    assert "cartridge" in gone and "rotating_block" not in gone
    was = AF.grip_part(IID, J)
    assert was["link"].endswith("cartridge") and sorted(round(1e3 * x) for x in was["size"]) == [5, 39, 99]
    assert AF.grip_part(IID, J, gone) is None                                                                 # nothing else stands out of its outer side
    assert AF.grip_part("binder_vd56", "door_joint", set()) == AF.grip_part("binder_vd56", "door_joint")
    s = lambda target: NS(step={"instrument": IID, "gesture": {"joint": J, "target": target}})  # noqa: E731
    monkeypatch.delenv("HOST2_SHUT_PUSH", raising=False)
    assert FAR.absent(s(0.0), IID, J, q) == set()
    monkeypatch.setenv("HOST2_SHUT_PUSH", "1")
    assert FAR.absent(s(0.0), IID, J, q) == gone
    assert FAR.absent(s(1.35), IID, J, q) == gone                    # asked open too
    assert set() == FAR.absent(s(0.0), IID, "lid_joint", q) == FAR.absent(s(0.0), IID, J, dict(q, type="prismatic"))
    assert FAR.opened(s(1.35), q) and not FAR.opened(s(0.0), q) and FAR.opened(s(0.0), dict(q, lo=-1.35, hi=-0.1)) and FAR.opened(s(0.5), {}) and not FAR.opened(s(0.0), {})


def test_the_place_of_the_switched_off_piece_is_named_by_its_numbers(monkeypatch):
    """PLGA k 89, 197, 262: the hands that opened the block (7 of 7) held it where its modelled cartridge would be; that is said as a place, not as "its grip"."""
    from rua.host2.labtask import stand_clear as SC
    from rua.skills import _facts as AF
    from rua.skills.door import facts as DF
    from rua.skills.door.swing import Part
    P = Part("revolute", (0.66, 0.06, 1.2), (0.0, -1.0, 0.0), [((0.61, 0.1, 1.207), np.eye(3), (0.05, 0.056, 0.013)), ((0.607, 0.101, 1.223), np.eye(3), (0.0195, 0.05, 0.0025))], opens=1.0, friction=0.05)
    monkeypatch.setattr(SC, "grip_index", lambda P_: 1)
    monkeypatch.setattr(AF, "at", lambda s_, c: [round(float(x), 3) for x in c])
    monkeypatch.setattr(DF, "outward", lambda P_, v: np.array([0.0, 0.0, 1.0]))
    asked = []
    monkeypatch.setattr(DF, "fits_at", lambda s_, p, where, seen=None: asked.append(where) or [where])
    s = NS(step={"instrument": "u", "gesture": {"joint": "j", "target": 1.35}})
    P.hidden = frozenset({1})
    monkeypatch.setattr(AF, "part_geometry", lambda *a, **k: {})
    DF.fits_line(s, P, 0.0)
    assert asked == ["[0.607, 0.101, 1.223], 3 mm over its outer side,"]
    monkeypatch.setattr(AF, "part_geometry", lambda *a, **k: {"was": {"c": (0.608, 0.063, 1.223)}})     # another piece than the one it was held at: nothing is said of it
    assert DF.fits_line(s, P, 0.0) == [] and len(asked) == 1
    monkeypatch.setattr(AF, "part_geometry", lambda *a, **k: {"was": {"c": (0.607, 0.101, 1.223)}})
    assert DF.fits_line(s, P, 0.0) == asked[:1] and asked.pop()
    monkeypatch.setattr(AF, "part_geometry", lambda *a, **k: {"grip": {"c": (0, 0, 0)}})     # the switch off: the piece still counts as its grip
    DF.fits_line(s, P, 0.0)
    P.hidden = frozenset()
    DF.fits_line(s, P, 0.0)
    assert asked[1:] == ["the middle of its grip"] * 2


def test_where_a_hand_over_the_edge_is_named_the_push_on_that_side_is_not_said_too(monkeypatch):
    """12-24 an earlier check after an earlier check: the block's outer side stood there by two names and with two places."""
    from rua.skills import _facts as AF
    from rua.skills.door import facts as DF, over_edge as OE
    from rua.skills.door.swing import Part
    P = Part("revolute", (0.66, 0.06, 1.2), (0.0, -1.0, 0.0), [((0.65, 0.1, 1.25), np.eye(3), (0.05, 0.05, 0.013))], opens=1.0, friction=0.05)
    push, edge = SF.PUSH + " toward the asked value from where it stands now on: one side.", ["over its free edge"]
    monkeypatch.setattr(DF, "moving", lambda s: (P, "u", "block", 1.35, 0.0))
    monkeypatch.setattr(DF, "near_grips", lambda *a: [])
    monkeypatch.setattr(SF, "on", lambda: True)
    monkeypatch.setattr(SF, "lines", lambda *a: ["a hold", push])
    monkeypatch.setattr(SF, "pushed", lambda s, P, v, goal, at: at)
    monkeypatch.setattr(OE, "on", lambda: True)
    monkeypatch.setattr(OE, "lines", lambda *a: list(edge))

    class Enough(Exception):
        pass

    got = []
    monkeypatch.setattr(AF, "part_geometry", lambda *a, **k: (_ for _ in ()).throw(Enough()))
    s = NS(observe=lambda: {"state": {}}, step={"instrument": "u", "gesture": {"joint": "j", "target": 0.0}})
    import sys

    def seen():                                          # the lines as they stand when the part's shape is asked for
        try:
            DF.way_lines(s)
        except Enough:
            t = sys.exc_info()[2]
            while t:
                if t.tb_frame.f_code.co_name == "way_lines":
                    got.append(list(t.tb_frame.f_locals["at"]))
                t = t.tb_next
        return got[-1]
    monkeypatch.setenv("HOST2_SHUT_PUSH", "1")
    assert seen() == ["a hold"] + edge
    edge.clear()
    assert seen() == ["a hold", push]                    # no hand has room over the edge: the side is said
    monkeypatch.setenv("HOST2_SHUT_PUSH", "0")
    edge.append("over its free edge")
    assert seen() == ["a hold", push, "over its free edge"]
