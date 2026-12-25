"""HOST2_SEAT_AXIS: the hand's place of a held thing at a seat where the thing lies along an axis (rua/skills/_seat_axis.py), in the [target] line."""
import math
import random
import sys
from types import ModuleType
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rua.host2 import hand_words as HW
from rua.skills import _facts, _now, _seat_axis as SA, _tenths

# the Ignite's two ports (three episodes), a level port, the other seats of the lab's joint table that slant (rotary evaporator 30 deg from level, PT 100 collar 34 deg from upright), one downward
AXES = [[-0.97, 0.0, -0.25], [-0.97, 0.0, -0.22], [0.0, 1.0, 0.0], [-0.866, 0.0, 0.5], [0.56, 0.0, 0.829], [0.1, 0.1, -0.99]]


def unit(v):
    return (np.array(v, float) / np.linalg.norm(v)).tolist()


@pytest.mark.parametrize("along", AXES)
def test_the_hand_s_place_sets_the_thing_on_its_seat_along_the_axis(along):
    along, rng = unit(along), random.Random(3)
    for _ in range(60):
        A = HW.rot_ypr(*(rng.uniform(-180, 180) for _ in range(3)))
        off, seat = [rng.uniform(-0.1, 0.1) for _ in range(3)], [rng.uniform(-0.5, 1.0) for _ in range(3)]
        axis = unit([rng.gauss(0, 1) for _ in range(3)]) if rng.random() < 0.5 else [0.0, 0.0, 1.0]
        for deg in (0, 45, -120, 180):
            w = SA.places(A, off, axis, seat, along, deg)
            T = np.array(HW.rot_ypr(*w["ypr"]) if w["ypr"] else A)                       # what a move to the printed angles does to the thing in the hand
            own, ax = np.array(A).T @ off, np.array(A).T @ axis
            assert np.abs(np.array(w["at"]) + T @ own - seat).max() < 1e-6                # the base on the seat
            assert math.degrees(math.acos(min(1.0, float(T @ ax @ along)))) < (SA.SAME_DEG + 0.1 if w["ypr"] is None else 0.15)
            assert np.abs(np.array(w["out"]) - w["at"] - SA.OUT_M * np.array(along)).max() < 1e-9


def test_the_syringe_picked_from_above_is_turned_to_fingers_up():
    """By hand: held from above, fingers forward, palm down; seated with the fingers up and the palm forward, pitch about -87."""
    A = HW.rot_ypr(0, 0, 0)
    w = SA.places(A, [0.0, 0.0, -0.044], [0.0, 0.0, 1.0], [0.637, 0.101, 1.255], unit([-0.97, 0.0, -0.25]))
    T = np.array(w["R"])
    assert T[2, 0] > 0.95 and -0.3 < T[0, 0] < 0.3                                         # its fingers point up (they pointed forward)
    assert w["at"][0] < 0.637 - 0.04                                                       # the hand on the robot's side of the port


def told(monkeypatch, along, would=None, hand=True, tilt=0.4, port=True, off=(0.001, 0.0, -0.044), at=(0.188, -0.233, 1.044)):
    A, base = np.array(HW.rot_ypr(21.0, 17.0, 0.0)), np.array(at) + off
    axis = np.array([math.sin(math.radians(tilt)), 0.0, math.cos(math.radians(tilt))])
    monkeypatch.setattr(_facts, "item", lambda s, c: {"n": "syringe_10ml_1", "base": base.tolist(), "top": (base + 0.092 * axis).tolist()})
    monkeypatch.setattr(_facts, "model_xyz", lambda s, h: list(at))
    monkeypatch.setattr(_facts, "shape_points", lambda s: None)
    monkeypatch.setattr(_tenths, "fine", lambda s, p: [float(c) for c in p])
    monkeypatch.setattr(SA, "seat_of", lambda s, n, t: None if along is None else {"base": [0.637, 0.101, 1.255], "axis": unit(along), "port": {"across": 1.5, "short": 2.4, "past": 12.0, "deg": 10.0} if port else None})
    asked = []

    def w_(bs, h, x, R):
        asked.append((x, R))
        return would(len(asked) - 1)
    ad = NS(observe=lambda bs: {"hands": {"right": {"xyz": list(at), "quat_xyzw": HW.quat(A.tolist()), "opening_m": 0.017}}}, **({"would": w_} if would else {}))
    s = NS(ad=ad, bs=NS(hand_pose=lambda h: (list(at), np.eye(3).tolist())), ctx={"container": "syringe_10ml_1"}, reward_mem={}, inner=None)
    d = {"kind": "place", "name": "syringe_10ml_1", "held": True, "up_mm": 0.0, "at": [round(float(c), 3) for c in base], "tilt": tilt,
         "place": {"name": "cytiva_nanoassemblrignite:syringe_C", "at": [0.637, 0.101, 1.255], "side_mm": 559.0, "up_mm": -255.0, "way": [0.448, 0.334, 0.255], "tol_mm": [40.0, 25.0]}}
    if hand:
        d["hand"] = "right"
    SA.add(s, d, NS())
    return s, d, asked


def test_the_line_names_the_axis_the_port_s_limits_and_the_hand_s_place(monkeypatch):
    monkeypatch.setenv("HOST2_SEAT_AXIS", "1")
    monkeypatch.setenv("HOST2_TRUE_WORDS", "1")
    _s, d, asked = told(monkeypatch, [-0.97, 0.0, -0.25], would=lambda k: {"free": True})
    line = _now.text(d)
    assert len(asked) == 1
    assert "it stands there once" not in line and "turned as now" not in line and "from its base centre to the place" not in line
    assert "; there it lies along the port's axis, which its own is 105 deg off now (asked: less than 10); it is seated once the right hand is at [" in line
    assert "60 mm out along that axis, turned the same, that hand is at [" in line and "asked: at most 40" not in line
    g = d["place"]["axis_seat"]["hand"]
    assert np.allclose(np.array(asked[0][0]), g["out"], atol=1e-6)                         # what was looked at is the point that is named
    assert "beside it (asked" not in line                                                    # far away: not yet


def test_near_the_port_the_judge_s_own_numbers(monkeypatch):
    monkeypatch.setenv("HOST2_SEAT_AXIS", "1")
    monkeypatch.setenv("HOST2_TRUE_WORDS", "1")
    _s, d, _ = told(monkeypatch, [-0.97, 0.0, -0.25], would=lambda k: {"free": True}, at=(0.616, 0.101, 1.320))
    d["place"].update(side_mm=22.0, up_mm=21.0)
    line = _now.text(d)
    assert "mm beside it (asked: at most 1.5) and " in line and "(asked: at most 40)" not in line and "(asked: at most 25)" not in line
    assert "short of its seat (asked: at most 2.4)" in line or "past its seat (asked: at most 12.0)" in line


def test_turned_so_already_it_says_turned_as_now(monkeypatch):
    monkeypatch.setenv("HOST2_SEAT_AXIS", "1")
    _s, d, _ = told(monkeypatch, [math.sin(math.radians(0.4)), 0.0, math.cos(math.radians(0.4))], would=lambda k: {"free": True})
    assert d["place"]["axis_seat"]["hand"]["ypr"] is None and ", turned as now; 60 mm out" in _now.text(d)


def test_the_hand_is_turned_round_the_axis_until_it_stands_clear(monkeypatch):
    monkeypatch.setenv("HOST2_SEAT_AXIS", "1")
    no = {"free": False, "why": "IK_UNREACHABLE", "mm": 40.0}
    s, d, asked = told(monkeypatch, [-0.97, 0.0, -0.25], would=lambda k: {"free": True} if k == 3 else no)
    g = d["place"]["axis_seat"]["hand"]
    assert len(asked) == 4 and g["spun"] == SA.SPINS[3] and not g["stop"]
    axis_now = np.array(HW.rot_ypr(21.0, 17.0, 0.0)).T @ [math.sin(math.radians(0.4)), 0.0, math.cos(math.radians(0.4))]
    assert float(np.array(g["R"]) @ axis_now @ unit([-0.97, 0.0, -0.25])) > 0.9999
    # once for a hold and a stand
    SA.add(s, dict(d, place={"name": "x", "at": [0, 0, 0], "side_mm": 1.0, "up_mm": 1.0}), NS())
    assert len(asked) == 4


def test_where_no_turn_is_clear_the_first_one_is_named_with_what_stops_it(monkeypatch):
    monkeypatch.setenv("HOST2_SEAT_AXIS", "1")
    _s, d, asked = told(monkeypatch, [-0.97, 0.0, -0.25], would=lambda k: {"free": False, "why": "IK_UNREACHABLE", "mm": 40.0 + k})
    assert len(asked) == len(SA.SPINS) and d["place"]["axis_seat"]["hand"]["spun"] == 0
    assert ", but that is out of the arm's reach by 40 mm" in _now.text(d)
    _s, d, asked = told(monkeypatch, [-0.97, 0.0, -0.25], would=lambda k: {"free": False, "why": "in_the_way" if k == 2 else "IK_UNREACHABLE", "mm": 40.0})
    g = d["place"]["axis_seat"]["hand"]
    assert g["spun"] == SA.SPINS[2] and not g["stop"]                                        # nothing is in its place there, only no way was found


def test_out_of_the_hand_only_the_seat_is_told(monkeypatch):
    monkeypatch.setenv("HOST2_SEAT_AXIS", "1")
    _s, d, _ = told(monkeypatch, [-0.97, 0.0, -0.25], hand=False)
    assert "hand" not in d["place"]["axis_seat"] and "seated once" not in _now.text(d)


def test_an_upright_seat_and_the_switch_off_leave_the_line_alone(monkeypatch):
    monkeypatch.setenv("HOST2_SEAT_AXIS", "1")
    _s, d, _ = told(monkeypatch, None)
    assert "axis_seat" not in d["place"] and d["place"]["tol_mm"] == [40.0, 25.0]
    monkeypatch.setenv("HOST2_SEAT_AXIS", "0")
    _s, d, _ = told(monkeypatch, [-0.97, 0.0, -0.25])
    assert "axis_seat" not in d["place"] and d["place"]["tol_mm"] == [40.0, 25.0]


def test_seat_of_reads_the_judge_s_numbers(monkeypatch):
    """The seat's base as skills/_facts.py reckons it at the start: the stated point less the way that is left along the port."""
    ax = unit([-0.97, 0.0, -0.25])
    hj, mnt, pkg, emb = ModuleType("hang_judge"), ModuleType("skills_mount"), ModuleType("matterix_tasks"), ModuleType("matterix_tasks.chemlab_embodied")
    hj.MOUNT_AXIS, hj.ALONG_UP_M, hj.TILT_DEG = True, 0.012, 10.0
    mnt.mount_info = lambda scene, t, n: {"up": ax, "mouth_h": 0.0, "seat": (np.array([0.6, 0.1, 1.2]) - 0.0068 * np.array(ax)).tolist(), "tip_first": True, "travel": 0.0048}
    mnt._seat_tols = lambda mi: (0.0024, 0.0015)
    emb.hang_judge, emb.skills_mount, pkg.chemlab_embodied = hj, mnt, emb
    for k, v in {"matterix_tasks": pkg, "matterix_tasks.chemlab_embodied": emb, "matterix_tasks.chemlab_embodied.hang_judge": hj, "matterix_tasks.chemlab_embodied.skills_mount": mnt}.items():
        monkeypatch.setitem(sys.modules, k, v)
    q = HW.quat(np.column_stack([np.cross([0, 1, 0], ax) / np.linalg.norm(np.cross([0, 1, 0], ax)), np.cross(ax, np.cross([0, 1, 0], ax) / np.linalg.norm(np.cross([0, 1, 0], ax))), ax]).tolist())
    s = SA.seat_of(NS(inner=NS(scene=None)), "syringe", NS(rest_w=[0.6, 0.1, 1.2], item_rot_w=q))
    assert np.allclose(s["axis"], ax, atol=1e-6) and np.allclose(s["base"], np.array([0.6, 0.1, 1.2]) - 0.0068 * np.array(ax), atol=1e-6)
    assert s["port"] == {"across": 1.5, "short": 2.4, "past": 12.0, "deg": 10.0}
    assert SA.seat_of(NS(inner=NS(scene=None)), "tube", NS(rest_w=[0.6, 0.1, 1.2], item_rot_w=[0, 0, 0, 1])) is None      # a rack: an orientation of its own, and it is upright
    assert SA.seat_of(NS(inner=NS(scene=None)), "tube", NS(rest_w=[0.6, 0.1, 1.2])) is None


@pytest.mark.parametrize("clear_at", [0, 1, 3, 11])
def test_the_told_turn_done_is_turned_as_now_and_half_way_there_it_stays_the_same(monkeypatch, clear_at):
    """with the spin kept in degrees and added to the hand as it is turned NOW, a hand that did what the line said was told the same spin once more, and so on."""
    monkeypatch.setattr(_facts, "shape_points", lambda s: None)
    no = {"free": False, "why": "IK_UNREACHABLE", "mm": 40.0}
    seat, along, A0 = [0.637, 0.101, 1.255], unit([-0.97, 0.0, -0.25]), np.array(HW.rot_ypr(21.0, 17.0, 0.0))
    own, ax, n = A0.T @ [0.001, 0.0, -0.044], A0.T @ unit([0.007, 0.0, 1.0]), []
    s = NS(ad=NS(would=lambda *a: n.append(1) or ({"free": True} if len(n) > clear_at else no)), bs=NS(hand_pose=lambda h: ([0, 0, 0], np.eye(3).tolist())), reward_mem={})
    see = lambda A: SA.look(s, "right", {"opening_m": 0.017, "quat_xyzw": HW.quat(A.tolist())}, A.tolist(), (A @ own).tolist(), (A @ ax).tolist(), seat, along)
    a = see(A0)
    asked, T = len(n), np.array(HW.rot_ypr(*a["ypr"]))
    half = np.array(SA.spin(unit([0.3, 0.5, 0.2]), 25.0)) @ T                              # somewhere on the way
    b = see(half)
    assert np.allclose(HW.rot_ypr(*b["ypr"]), T, atol=4e-3) and np.allclose(b["at"], a["at"], atol=3e-4)
    c = see(T)
    assert c["ypr"] is None and np.allclose(c["at"], a["at"], atol=1e-6) and len(n) == asked
    # a hold that has slipped a little: the same turn, set right for the thing's axis
    ax2 = np.array(SA.spin(unit([0.0, 1.0, 0.0]), 1.4)) @ ax
    d = SA.look(s, "right", {"opening_m": 0.017}, half.tolist(), (half @ own).tolist(), (half @ ax2).tolist(), seat, along)
    assert len(n) == asked and float(np.array(d["R"]) @ ax2 @ along) > math.cos(math.radians(0.15))


def go_in(answers):
    """A body that is asked for the way in too; answers: spin -> what it says."""
    n = []

    def f(bs, h, x, R, to):
        n.append((list(x), list(to), R))
        return answers.get(SA.SPINS[len(n) - 1], {"free": True, "why": None})
    return f, n


def test_the_way_in_is_looked_at_and_the_hand_turned_until_the_elbow_has_room(monkeypatch):
    """k 107: both ends clear, the right elbow met the housing 38 mm short; turned 20 deg round the port's axis it went in."""
    monkeypatch.setenv("HOST2_SEAT_AXIS", "1")
    line = {"free": False, "why": "line", "part": "right_elbow_link", "thing": "cytiva_nanoassemblrignite", "share": 0.4}
    f, n = go_in({0: line})
    s, d, _ = told(monkeypatch, None)
    d["place"].pop("axis_seat", None)
    s.ad.would, s.ad.would_go_in = (lambda *a: {"free": True}), f
    monkeypatch.setattr(SA, "seat_of", lambda s, n, t: {"base": [0.637, 0.101, 1.255], "axis": unit([-0.97, 0.0, -0.25]), "port": None})
    SA.add(s, d, NS())
    g = d["place"]["axis_seat"]["hand"]
    assert g["spun"] == 20 and not g["stop"] and len(n) == 2
    assert np.allclose(np.array(n[1][0]) - n[1][1], SA.OUT_M * np.array(unit([-0.97, 0.0, -0.25])), atol=1e-9) and np.allclose(n[1][1], g["at"])
    # no turn has room for the elbow: the first with a free end, and what stops it on the way in
    f, n = go_in({k: line for k in SA.SPINS})
    s.reward_mem, s.ad.would_go_in = {}, f
    d["place"].pop("axis_seat")
    SA.add(s, d, NS())
    assert d["place"]["axis_seat"]["hand"]["spun"] == 0 and len(n) == len(SA.SPINS)
    assert ", but on the straight way in from there the right elbow would meet cytiva_nanoassemblrignite 36 mm before the end" in _now.text(d)


def test_the_body_s_look_along_the_way_in():
    from rua.host2.bodies import G1D

    W = lambda **k: NS(goals=k.pop("goals", []), info=k, Q=None)  # noqa: E731
    said = []

    class B:
        would, would_stand, would_go_in = G1D.would, G1D.would_stand, G1D.would_go_in
        _found, _stand_in = staticmethod(G1D._found), staticmethod(G1D._stand_in)

        def _asked_move(self, ses, hand, xyz, R):
            said.append((ses, tuple(xyz)))
            return ANS[len(said) - 1]
    ses = NS(tgt=[0.0, 0.0], J={"a": 0, "b": 1}, qdict=lambda q=None: {}, _model_pose=None, grasp_local=[0, 0, 0])
    there = {"status": "asked", "way": None, "arrives": {"b": 0.7}}
    for second, want in (({"status": "asked", "way": None}, {"free": True, "why": None}),
                         ({"status": "asked", "way": W(part="held syringe", in_the_way=["port"], at_share=0.9)}, {"free": True, "why": None}),
                         ({"status": "asked", "way": W(part="right_elbow_link", in_the_way=["ignite"], at_share=0.4)}, {"free": False, "why": "line", "part": "right_elbow_link", "thing": "ignite", "share": 0.4}),
                         ({"status": "asked", "way": W(part="held syringe", in_the_way=["port"], at_share=0.8, goal_inside={"part": "right_hand_palm_link", "thing": "ignite", "depth_mm": 9})},
                          {"free": False, "why": "line", "part": "right_hand_palm_link", "thing": "ignite", "share": None}),
                         ({"status": "asked", "way": W(part="held syringe", in_the_way=["port"], at_share=0.8, goal_inside={"part": "held syringe", "thing": "ignite", "depth_mm": 9})}, {"free": True, "why": None}),
                         ({"status": "refused", "reason": "IK_UNREACHABLE"}, {"free": False, "why": "line", "part": None, "thing": None, "share": None})):
        ANS, said[:] = [there, second], []
        assert B().would_go_in(ses, "right", (0.5, 0, 1), None, (0.56, 0, 1)) == want
        assert said[0][0] is ses and said[1][0] is not ses and list(said[1][0].tgt) == [0.0, 0.7] and list(ses.tgt) == [0.0, 0.0] and said[1][1] == (0.56, 0, 1)
    ANS, said[:] = [{"status": "refused", "reason": "IK_UNREACHABLE", "ik_best_mm": 12.0}], []
    assert B().would_go_in(ses, "right", (0.5, 0, 1), None, (0.56, 0, 1)) == {"free": False, "why": "IK_UNREACHABLE", "mm": 12.0} and len(said) == 1


# ------------------------------------------------------------------------------------------ HOST2_SEAT_AXIS=2: the place out on the axis first, the seat as the end of the straight way from there
def test_level_2_names_the_place_on_the_axis_before_the_seat(monkeypatch):
    monkeypatch.setenv("HOST2_TRUE_WORDS", "1")
    monkeypatch.setenv("HOST2_SEAT_AXIS", "2")
    _s, d, _ = told(monkeypatch, [-0.97, 0.0, -0.25], would=lambda k: {"free": True})
    g, line = d["place"]["axis_seat"]["hand"], _now.text(d)
    out, at = _now.xyz(g["out"], 4), _now.xyz(g["at"], 4)
    assert "the port takes it along that axis only: with the right hand at " + out in line and "ends with the hand at " + at + ", where it is seated" in line
    assert line.index(out) < line.index(at) and line.count(out) == line.count(at) == 1 and "its end is beside the port" not in line
    monkeypatch.setenv("HOST2_SEAT_AXIS", "1")
    one = _now.text(d)
    assert one.index(at) < one.index(out)                                                  # 1 stays as it was


def test_level_2_beside_the_port_and_on_the_axis(monkeypatch):
    monkeypatch.setenv("HOST2_TRUE_WORDS", "1")
    monkeypatch.setenv("HOST2_SEAT_AXIS", "2")
    _s, d, _ = told(monkeypatch, [-0.97, 0.0, -0.25], would=lambda k: {"free": True})
    r = d["place"]["axis_seat"]
    r.update(deg=0.6, beside=6.2, short=23.9)                                                # the rehearsal's try at k 98 after its first move
    line = _now.text(d)
    assert "6.2 mm beside it (asked: at most 1.5) and 23.9 mm short of its seat (asked: at most 2.4): its end is beside the port, not in it" in line and "on the axis, 60 mm out" in line
    r.update(short=25.1)
    assert "its end is beside the port" not in _now.text(d) and "on the axis, 60 mm out" in _now.text(d)
    r.update(short=23.9)
    r.update(beside=0.9)
    line = _now.text(d)
    assert "it is on that axis now: straight on along it" in line and "60 mm out" not in line and "beside the port" not in line
    r.update(short=-0.1)                                                                     # by hand 16:18: 0.1 mm past its seat, still held
    assert _now.text(d).count("it is as far in as asked now") == 1 and "straight on along it" not in _now.text(d)
    r.update(deg=11.0)
    assert "on the axis, 60 mm out" in _now.text(d)                                          # on the axis but turned off it: the place out there again


def test_level_2_what_stops_the_hand_stands_behind_the_place_out_there(monkeypatch):
    monkeypatch.setenv("HOST2_TRUE_WORDS", "1")
    monkeypatch.setenv("HOST2_SEAT_AXIS", "2")
    _s, d, _ = told(monkeypatch, [-0.97, 0.0, -0.25], would=lambda k: {"free": False, "why": "IK_UNREACHABLE", "mm": 40.0})
    assert "it is on the axis, 60 mm out, but that is out of the arm's reach by 40 mm; the straight way" in _now.text(d)
