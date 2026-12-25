"""HOST2_HAND_POSE (rua/skills/_pose.py): one full pose of a hand at the end of the [target] line.  No simulator: a body that answers from a table."""
import math
from types import SimpleNamespace as NS

import pytest

from rua.bodies.unitree_g1d_dex3 import closing as C, manual as MN
from rua.host2 import hand_words as HW
from rua.host2.bodies import G1D
from rua.skills import _facts as F, _now as NW, _pose as PO

VIAL = dict(n="vial_2ml_1", base=[0.5, 0.1, 0.9], top=[0.5, 0.1, 0.94], r=0.006, cap=None, tilt=0.0)


def sess(clear, monkeypatch, it=VIAL, cls="pick", at=None):
    """clear(hand, shape, mm, xyz of the grip point, quaternion) -> bool; every look is counted in s.asked"""
    asked = []

    def openings(bs, hand, poses, tried=None, whole=False):
        assert whole                                      # the rest of the robot is asked too: a pose where the head or the trunk has no room is never named
        out = {}
        for k, (x, R) in poses.items():
            g = [a + sum(R[i][j] * c for j, c in enumerate(C.of_hand(MN.points(cls)[k], hand))) for i, a in enumerate(x)]
            asked.append((hand, k, tuple(tried[k]), tuple(round(v, 4) for v in g), tuple(round(v, 3) for v in HW.quat(R))))
            out[k] = [1e-3 * m for m in tried[k] if clear(hand, k, m, g, HW.quat(R))]
        return out
    H = {"left": dict(xyz=[0.2, 0.2, 1.1], quat_xyzw=[0, 0, 0, 1.0], shape="open", opening_m=0.177), "right": dict(xyz=[0.2, -0.2, 1.1], quat_xyzw=[0, 0, 0, 1.0], shape="open", opening_m=0.177)}
    ad = NS(hands=lambda bs=None: ("left", "right"), openings=openings, open_words=G1D().open_words, TRIED_MM=G1D.TRIED_MM, base_xy_yaw=lambda bs: s.base, observe=lambda bs: {"hands": H})
    s = NS(ad=ad, bs=None, reward_mem={}, log=[], step={"verb_class": cls}, base=[0.0, 0.0, 0.0], asked=asked, H=H, it=dict(it))
    monkeypatch.setattr(F, "closing", lambda _s: C)
    monkeypatch.setattr(F, "shape_points", lambda _s: MN.points(cls))
    monkeypatch.setattr(F, "at", lambda _s, p: [float(x) for x in p])
    monkeypatch.setattr(F, "item", lambda _s, _c: s.it)
    monkeypatch.setattr(F, "model_xyz", lambda _s, h: H[h]["xyz"])
    return s


def pick(**k):
    return dict({"kind": "pick", "name": "vial_2ml_1", "at": VIAL["base"], "mid": [0.5, 0.1, 0.92], "top": VIAL["top"], "tilt": 0.0, "hand": None, "held": False, "how": "standing", "on": "at bench_pad:P1"}, **k)


def test_clear_as_open_as_it_is(monkeypatch):
    """Palm down only the closed shapes have room; palm sideways the hand has it as it is too: that one is named."""
    from rua.host2 import hand_words as W
    down = W.quat(W.rot_ypr(0, 0, 0))
    s, d = sess(lambda h, k, mm, g, q: k in ("nip", "tip", "pinch") or k == "power" and abs(sum(a * b for a, b in zip(q, down))) < 0.99, monkeypatch), pick()
    PO.add(s, d)
    p = d["pose"]
    assert p["now"] == 177 and p["hand"] == "left" and p["words"] == "fingers forward, palm right" and p["p"] == [0.5, 0.1, 0.924]
    t = PO.text(d)
    assert t == "; a hand stands clear there now, as open as it is (177 mm): left, grip point [0.500, 0.100, 0.924], fingers forward, palm right" and len(t) <= 150
    s.H["left"].update(shape="tip", opening_m=0.05)                                                   # it set its opening: the same pose, asked once more with the hand as it is now
    n, e = len(s.asked), pick()
    PO.add(s, e)
    assert len(s.asked) > n and (e["pose"]["now"], e["pose"]["words"]) == (50, p["words"])


def test_only_with_another_opening(monkeypatch):
    s, d = sess(lambda h, k, mm, g, q: h == "left" and k == "nip", monkeypatch), pick()
    monkeypatch.setattr(PO, "FIRST_S", 60.0)
    PO.add(s, d)
    p = d["pose"]
    assert (p["hand"], p["now"], p["shape"], p["words"], p["p"]) == ("left", None, "nip", "fingers forward, palm down", [0.5, 0.1, 0.924])      # on its axis, 16 mm under its top
    t = PO.text(d)
    assert t == "; the left hand is clear there not as open as it is but nip open 46 mm (value 1.00): grip point [0.500, 0.100, 0.924], fingers forward, palm down" and len(t) <= 150
    s.H["left"].update(shape="nip", opening_m=0.046)
    e = pick()
    PO.add(s, e)
    assert e["pose"]["now"] == 46 and e["pose"]["words"] == p["words"]


def test_a_hand_that_holds_something_is_not_named(monkeypatch):
    s, d = sess(lambda *a: True, monkeypatch), pick()
    s.H["left"]["holding"] = "spatula_1"
    PO.add(s, d)
    assert d["pose"]["hand"] == "right"
    s.H["right"]["holding"] = "beaker_1"
    e = pick()
    PO.add(s, e)
    assert "pose" not in e


def test_nothing_is_asked_while_nothing_moves(monkeypatch):
    s, d = sess(lambda *a: True, monkeypatch), pick()
    PO.add(s, d)
    n = len(s.asked)
    e = pick()
    PO.add(s, e)
    assert len(s.asked) == n and e["pose"]["p"] == d["pose"]["p"]
    s.it = dict(VIAL, base=[0.52, 0.1, 0.9], top=[0.52, 0.1, 0.94])
    f = pick(at=[0.52, 0.1, 0.9])
    PO.add(s, f)
    assert len(s.asked) > n and f["pose"]["p"][0] == 0.52
    n = len(s.asked)
    s.base = [0.1, 0.0, 0.0]
    PO.add(s, pick())
    assert len(s.asked) > n


def test_the_other_hand_moved(monkeypatch):
    s, d = sess(lambda *a: True, monkeypatch), pick()
    PO.add(s, d)
    n, other = len(s.asked), "right" if d["pose"]["hand"] == "left" else "left"
    s.H[other]["xyz"] = [0.4, 0.0, 1.0]
    PO.add(s, pick())
    assert 1 <= len(s.asked) - n <= 2                                                                 # the pose named, once more


def test_none(monkeypatch):
    s, d = sess(lambda *a: False, monkeypatch), pick()
    monkeypatch.setattr(PO, "FIRST_S", 60.0)
    PO.add(s, d)
    n = d["pose"]["none"]
    assert n == len({(a[0], a[3], a[4]) for a in s.asked}) and d["pose"]["more"] == 0                 # counted: hand, point and turn
    assert PO.text(d) == f"; no hand pose that stands clear there now was found in {n} looked at"


def test_goes_on_where_it_stopped(monkeypatch):
    s, d = sess(lambda *a: False, monkeypatch), pick()
    monkeypatch.setattr(PO, "FIRST_S", 0.0)
    monkeypatch.setattr(PO, "TURN_S", 60.0)
    PO.add(s, d)
    assert "none" in d["pose"] and d["pose"]["more"] > 0 and PO.text(d) == "" and not s.asked             # no time: nothing looked at, nothing said
    e = pick()
    PO.add(s, e)
    twice = [a for a in set(s.asked) if s.asked.count(a) > 1]
    assert e["pose"]["more"] == 0 and all(a[1:3] == ("power", (177,)) for a in twice)                 # no pose twice, but for the open hand: as it is, and as power wide open


def sent(s, c, status="stopped", off=0.04, **o):
    q = HW.quat(HW.rot_ypr(0, 0, 0))
    k = c["pose"]
    x = HW.shift(k["p"], q, C.of_hand(MN.points("pick")[k["shape"]], k["hand"]), -1.0)
    s.log.append({"action": {"control": "move", "hand": k["hand"], "xyz": x, "fingers": "forward", "palm": "down"}, "outcome": dict({"status": status, "goal_off_m": off}, **o)})


def test_a_pose_the_hand_did_not_come_to_is_not_named_again(monkeypatch):
    s, d = sess(lambda *a: True, monkeypatch), pick()
    key = lambda x: (x["pose"]["hand"], x["pose"]["words"], tuple(x["pose"]["p"]))                    # noqa: E731
    PO.add(s, d)
    assert d["pose"]["now"] == 177
    sent(s, dict(d, pose=dict(d["pose"], shape="power")))                                             # sent there as open as it was, and stopped short
    e = pick()
    PO.add(s, e)
    assert key(e) != key(d)


def test_sent_there_with_another_opening(monkeypatch):
    s, d = sess(lambda h, k, mm, g, q: k != "power", monkeypatch), pick()
    monkeypatch.setattr(PO, "FIRST_S", 60.0)
    PO.add(s, d)
    k, q = d["pose"], HW.quat(HW.rot_ypr(0, 0, 0))
    assert k["now"] is None and k["words"] == "fingers forward, palm down"
    move = lambda why: s.log.append({"action": {"control": "move", "hand": k["hand"], "xyz": HW.shift(k["p"], q, C.of_hand(MN.points("pick")["power"], k["hand"]), -1.0), "fingers": "forward", "palm": "down"},
                                     "outcome": {"status": "stopped", "reason": why, "goal_off_m": 0.05}})      # noqa: E731
    move("goal_inside")
    e = pick()
    PO.add(s, e)
    assert (e["pose"]["hand"], e["pose"]["shape"], e["pose"]["words"]) == (k["hand"], k["shape"], k["words"])      # fully open it had no room; as named it has
    s.log.append({"action": {"control": "hand", "hand": k["hand"], "shape": k["shape"], "value": -1.0}, "outcome": {"status": "stopped", "reason": "not_there", "kept": {"place": k["p"]}}})
    f = pick()
    PO.add(s, f)
    assert (f["pose"]["hand"], f["pose"]["words"]) != (k["hand"], k["words"])


def test_a_wheel_only_after_something_moved(monkeypatch):
    """The facts list the ways to a wheel, knob or grip where it stood at the start: the line names a pose there once the part or the robot has moved."""
    s = sess(lambda *a: True, monkeypatch, cls="valve")
    d = lambda x=0.5: dict(kind="turn", at=[x, 0.1, 1.0], ok=False)                                   # noqa: E731
    e = d()
    PO.add(s, e)
    assert "pose" not in e and not s.asked
    s.base = [0.1, 0.0, 0.0]
    e = d(0.4)
    PO.add(s, e)
    assert e["pose"]["now"] == 177 and e["pose"]["p"] == [0.4, 0.1, 1.0]


def test_caps(monkeypatch):
    """uncap: only while the cap is on; recap: only while it is off; open side up: not named; on its side: the grip that also brings it on."""
    from rua.skills import _cap_over as CO, _levels as LV
    up = lambda z: dict(VIAL, cap=dict(c=[0.5, 0.1, 0.95], r=0.01, lo=[0.5, 0.1, 0.945], hi=[0.5, 0.1, 0.955], axis=z, on=False))      # noqa: E731
    d = lambda k, on: dict(kind=k, name="vial_2ml_1", on=on, hand=None)                              # noqa: E731
    monkeypatch.setattr(F, "way", lambda _s, v, n=2: [float(x) for x in v])
    monkeypatch.setattr(LV, "_scene_of", lambda _s, _d: dict(lo=0.945, hi=0.955, wide=0.02))
    monkeypatch.setattr(PO, "at_cap", lambda *a: [dict(hand="left", shape="nip", p=[0.5, 0.1, 0.95], ypr=(0.0, 0.0, 0.0))])
    monkeypatch.setattr(CO, "lying", lambda _s, _d: dict(hand="right", shape="tip", xyz=[0.51, 0.1, 0.95], ypr=[33, 27, -1]))
    for k, on, axis, said in (("uncap", True, [0, 0, 1.0], "left"), ("uncap", False, [0, 0, 1.0], None), ("recap", True, [0, 0, 1.0], None), ("recap", False, [0, 0, 1.0], "left"),
                              ("recap", False, [0, 0, -1.0], None), ("recap", False, [1.0, 0, 0], "right")):
        s, e = sess(lambda *a: True, monkeypatch, it=up(axis), cls=k), d(k, on)
        PO.add(s, e)
        assert (e.get("pose") or {}).get("hand") == said, (k, on, axis)
    assert e["pose"]["words"] == "yaw_deg 33, pitch_deg 27, roll_deg -1"


def test_not_for_a_thing_in_a_hand_or_in_place(monkeypatch):
    s = sess(lambda *a: True, monkeypatch)
    for d in (pick(hand="left"), pick(held=True), dict(pick(), kind="place", place=dict(side_mm=2.0, up_mm=1.0, tol_mm=[10, 10], lean_max=15))):
        PO.add(s, d)
        assert "pose" not in d
    assert not s.asked


def test_a_lying_thing_is_taken_across(monkeypatch):
    s = sess(lambda *a: True, monkeypatch, it=dict(VIAL, base=[0.5, 0.1, 0.906], top=[0.54, 0.1, 0.906], tilt=90.0))
    d = pick(tilt=90.0)
    PO.add(s, d)
    assert abs(abs(float(d["pose"]["words"].split(",")[0].split()[1])) - 90.0) < 1e-6 and d["pose"]["p"] == [0.52, 0.1, 0.906]


@pytest.mark.parametrize("wide", (0.008, 0.012, 0.028, 0.056, 0.09))
def test_only_shapes_that_close_on_it(wide):
    L = PO.upright(C, ("left", "right"), [0.5, 0, 0.9], [0.5, 0, 1.0], wide)
    assert L and all(C.low_table()[q["shape"]]["opens_mm"] >= 1e3 * wide + 3 for q in L) and all(0.95 - 1e-9 <= q["p"][2] <= 0.995 + 1e-9 for q in L)


def test_words_are_the_calls_own(monkeypatch):
    for y in ((0.0, 0.0, 0.0), (0.0, 0.0, -90.0), (0.0, 90.0, 0.0), (30.0, 0.0, 90.0), (0.0, 15.0, 0.0), (0.0, 45.0, 0.0)):
        w, q = PO.turn_words(y), HW.quat(HW.rot_ypr(*y))
        a = dict(zip(("yaw_deg", "pitch_deg", "roll_deg"), y)) if w.startswith("yaw") else {"fingers": w.split(",")[0].split()[1], "palm": w.split()[-1]}
        assert abs(sum(m * n for m, n in zip(HW.orientation(a, [0, 0, 0, 1.0]), q))) > math.cos(math.radians(1.0)), (y, w)


def test_the_line_and_the_switch(monkeypatch):
    s = sess(lambda *a: True, monkeypatch)
    s._in_body_frame = lambda go: go()
    monkeypatch.setitem(NW._MEASURE, "pick", lambda _s, _r, _t: {k: v for k, v in pick().items() if k != "kind"})
    monkeypatch.delenv(PO.ENV, raising=False)
    d = NW.measure(s, {}, {})
    assert "pose" not in d and not s.asked
    was = NW.text(d)
    monkeypatch.setenv(PO.ENV, "1")
    e = NW.measure(s, {}, {})
    assert NW.text(e) == was + PO.text(e) and PO.text(e)


def test_whole_robot_is_asked_and_without_it_nothing_changes():
    """openings(whole=True): every link that moves, not the hand and its wrist alone; the others' questions stay as they were."""
    import inspect

    import numpy as np
    from rua.host2.bodies import H2Plus, HandBody
    for B in (HandBody, G1D, H2Plus):
        assert inspect.signature(B.openings).parameters["whole"].default is False
    seen = {}
    lf, own_things, D = np.array([0, 1, 2, 9]), np.array([False, False, True]), np.array([[[0.1, 0.1, -1.0], [0.1, 0.1, -1.0], [0.1, 0.1, -1.0], [-0.02, 0.1, -1.0]]])      # link 9 = the head, 20 mm in the first thing
    sc = NS(pairs=lambda X: D, lf=lf, own=own_things)
    mv = NS(link={"left_hand_palm_link": (0,), "left_wrist_pitch_link": (1,), "left_wrist_roll_link": (2,)})
    f = NS(b={"palms": {"left": ("left_hand_palm_link",)}}, picture=lambda *a, **k: (mv, sc))
    ses = NS(torso=[], arm={"left": []}, M={"left": np.eye(3)}, grasp_local=np.zeros(3), tgt=None, qdict=lambda q=None: {}, _seeds=lambda s: [], _ik_model=lambda *a, **k: (True, {}, 0, 0), root_R=None, root_p=None)
    import rua.bodies.unitree_g1d_dex3.around as AW
    was = AW.finder, AW.on
    AW.finder, AW.on = lambda s: f, lambda: True
    try:
        for whole in (False, True):
            seen[whole] = G1D().openings(ses, "left", {"nip": ((0.4, 0.1, 1.0), np.eye(3))}, {"nip": (46,)}, **({"whole": True} if whole else {}))
    finally:
        AW.finder, AW.on = was
    assert seen == {False: {"nip": [0.046]}, True: {"nip": []}}


def test_the_hand_alone_first_at_every_place(monkeypatch):
    """stand_look: the hand alone has room at one pose only (all asked at one go): only that one is asked with the arm; none: said of all there are, without one question to the arm."""
    s, d = sess(lambda *a: True, monkeypatch), pick()
    monkeypatch.setattr(PO, "FIRST_S", 60.0)
    n, pictures, arm = len(PO.groups(PO.wanted(s, d)[2]())), [], []

    def stand_look(bs, hand, shape, open_m):
        pictures.append((hand, shape, round(open_m, 3)))
        return NS(hand=lambda xyz, Rs: [hand == "right" and i == 3 for i in range(len(xyz))], whole=lambda x, R: arm.append((hand, shape, round(open_m, 3), tuple(x))) or True)
    s.ad.stand_look = stand_look
    PO.add(s, d)
    assert d["pose"]["hand"] == "right" and d["pose"]["now"] == 177 and not s.asked and arm[0][:3] == ("right", "power", 0.177) and pictures[:2] == [("left", "power", 0.177), ("right", "power", 0.177)]
    assert len(pictures) == len(set(pictures)) <= 4                                                   # one picture for each hand, shape and opening
    s.ad.stand_look = lambda bs, hand, shape, open_m: NS(hand=lambda xyz, Rs: [False] * len(xyz), whole=lambda x, R: 1 / 0)
    s.reward_mem.clear()
    e = pick()
    PO.add(s, e)
    assert e["pose"]["none"] == n and e["pose"]["more"] == 0 and PO.text(e) == f"; no hand pose that stands clear there now was found in {n} looked at"
