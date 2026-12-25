"""12-22: what labs 2 and 5 (tubes in wire racks, an instrument's tube holders, keys pressed one after the other, a regulator) showed of the texts and the signals.  No simulator."""
import math
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rua.host2 import hand_words as HW
from rua.skills import _facts as F
from rua.skills import _now
from rua.skills.place import facts as PF
from rua.skills.press.judge import PressWatch
from rua.tests.test_rl_reward_1222 import MISS, Watch, bottle, boxes, claw, run  # noqa: F401  (boxes: the made-up items' own fixture)

UP, LYING = [0.0, 0.0, 0.0, 1.0], [0.0, math.sin(math.pi / 4), 0.0, math.cos(math.pi / 4)]          # xyzw: as it stands, turned 90 deg about y
TURNED = [0.0, 0.0, math.sin(0.4), math.cos(0.4)]                                                   # about the vertical: still upright


# ------------------------------------------------------------------------------------------------ a key still down from the step before
class Panel:
    """Two keys on a board, 20 mm apart; a key is pressed while the finger is within 6 mm of it."""
    dt, scene = 0.01, NS(lays={})

    def __init__(self, monkeypatch, tip):
        self.pts, self.tip = {"a": (0.5, 0.0, 1.0), "b": (0.5, 0.02, 1.0)}, tip
        G = NS(_press_targets=lambda iid: self.pts, plan=lambda kind, iid, key, **k: NS(meta={"point_w": self.pts[key]}))          # the scene's planner, without the simulator's modules
        for name, mod in (("matterix_tasks", NS()), ("matterix_tasks.chemlab_embodied", NS(gestures=G)), ("matterix_tasks.chemlab_embodied.gestures", G)):
            monkeypatch.setitem(sys.modules, name, mod)
        self.runner = NS(placement=lambda iid: None, key_travel_frac=lambda iid, j: None, _press_post=lambda gp, end: {"pressed": math.dist(end, gp.meta["point_w"]) < 0.006})

    def attach_gestures(self):
        return NS(runner=self.runner)

    def watch(self, key, tool=True):
        w = PressWatch(self, "i", key)
        w.end_fn = (lambda: self.tip) if tool else None
        return w


@pytest.mark.parametrize("asked", ("a", "b"))
def test_a_key_still_held_down_as_the_step_begins_is_no_press_of_this_step(asked, monkeypatch):
    p = Panel(monkeypatch, (0.5, 0.0, 1.0))                      # the finger rests on key a, pressed in the step before
    w = p.watch(asked)
    w.sample()
    r = w.readout()
    assert (r["success"], r["code"], r["other_keys_pressed"], r["keys_resting"]) == (False, "NO_PRESS", [], ["a"])       # was: WRONG_KEY at turn 0 / done already
    p.tip = (0.5, 0.0, 1.05)                                     # the finger comes off it ...
    w.sample()
    assert w.readout()["keys_resting"] == []
    p.tip = p.pts[asked]                                         # ... and presses the asked key
    w.sample()
    assert (w.readout()["success"], w.readout()["code"]) == (True, "OK")


def test_after_that_every_key_counts_as_before(monkeypatch):
    p = Panel(monkeypatch, (0.5, 0.0, 1.0))
    w = p.watch("b")
    w.sample()
    p.tip = (0.5, 0.0, 1.01)                                     # up by 10 mm (inside the gate, the key let go) and down on the same key again: a wrong press of this step
    w.sample()
    p.tip = (0.5, 0.0, 1.0)
    w.sample()
    assert w.readout()["code"] == "WRONG_KEY"
    p.tip = (0.5, 0.3, 1.2)                                      # begun away from the panel: nothing rests
    w = p.watch("a")
    w.sample()
    p.tip = (0.5, 0.02, 1.0)
    w.sample()
    assert w.readout()["code"] == "WRONG_KEY" and w.readout()["keys_resting"] == []
    p.tip = p.pts["a"]
    w = p.watch("a", tool=False)                                 # the other host: it begins every step with the hand away, its first sample is a press
    p.runner.fingertip_end = lambda: (p.tip, None)
    w.sample()
    assert w.readout()["code"] == "OK"


def test_no_credit_for_the_key_that_was_down_already_and_the_line_says_so():
    w, mem = Watch(("k", "z")), {}
    w.keys, w.travel = ["k"], 0.6
    f = lambda: run("press", NS(attach_gestures=lambda: None), [claw([0.5, 0.0, 0.8])], MISS, mem, press_watch=w)["phi"]          # noqa: E731
    counted = f()
    w.resting = {"k"}
    assert f() <= 0.6 < 0.9 < counted
    d = dict(kind="press", name="i", keys=["k"], down=[], wrong=[], hold_s={}, held_s={}, at=[0.5, 0.0, 0.8])
    s, t = _now.text(dict(d, resting=["z"])), _now.text(dict(d, resting=[]))
    assert "still held down from the step before (no press of this step; a press counts when the key goes down anew): z" in s and "held down" not in t and s.startswith(t)


# ------------------------------------------------------------------------------------------------ a place with an orientation of its own that is upright
@pytest.mark.parametrize("q, lies", [(None, False), (UP, False), (TURNED, False), (LYING, True)])
def test_a_place_with_an_orientation_of_its_own_can_be_upright(q, lies):
    assert PF.lies_at(NS(item_rot_w=q)) is lies


def test_askew_at_such_a_place_is_worth_less_than_upright():
    to = {"at": [0.0, 0.6, 0.9]}

    def phi(q, tilt, held=True, by=(-0.5, 0.6, 0.0)):
        b = bottle(by=by, tilt=tilt)
        b.scene.target = lambda loc, cid: NS(kind="rack", rest_w=tuple(loc["at"]), item_rot_w=q, grasp=None)
        return run("place", b, [claw([0.5 + by[0], by[1], 0.95 + by[2]], holding="bottle" if held else None)], MISS, {}, container="bottle", plan={"to": to})["phi"]
    assert phi(UP, 0.0) == phi(None, 0.0) == phi(TURNED, 0.0)
    assert phi(UP, 58.0) == phi(None, 58.0) < phi(UP, 0.0)                               # was: the same whatever it leaned
    side = [math.sin(math.pi / 4), 0.0, 0.0, math.cos(math.pi / 4)]                       # a place where it lies along y: lying so is the right way, standing is not
    assert phi(side, 90.0) == phi(UP, 0.0) > phi(side, 0.0)


# ------------------------------------------------------------------------------------------------ what a thing stands in
PITCH, WIRE, TOP = 0.025, 0.0035, 0.983


def grid(p, d, reach):
    """A rack of wire over a bench: rays straight down meet a wire at TOP, else the rack's floor at 0.903 (within its outline), else the bench at 0.900."""
    x, y, z = (float(c) for c in p)
    assert d[2] == -1.0
    inside = abs(x - 0.5) < 0.0625 and abs(y) < 0.0625
    on = inside and any(abs((c - PITCH / 2) - PITCH * round((c - PITCH / 2) / PITCH)) <= WIRE / 2 for c in (x - 0.5, y))
    zh, n = (TOP, "rack/wire") if on else (0.903, "rack/floor") if inside else (0.900, "GroundPlane/bench")
    return [(z - zh, n)] if 0.0 <= z - zh <= reach else []


@pytest.fixture
def rack(monkeypatch):
    from rua.isaac import clearance as CL
    from rua.isaac import observe as OB
    monkeypatch.setattr(OB, "env_origin", lambda inner: np.zeros(3))
    monkeypatch.setattr(CL, "_skip", lambda inner, names=(): set(names or ()))
    monkeypatch.setattr(CL, "_rays", grid)
    monkeypatch.setattr(CL, "first_other", lambda hits, skip: next(iter(hits), None))
    monkeypatch.setattr(OB, "T_world_base", lambda inner: np.eye(4), raising=False)
    monkeypatch.setattr(CL, "measure", lambda *a, **k: {"side": [(n, (1.2, "rack/wire")) for n in range(8)]})
    monkeypatch.setattr(F, "at", lambda s, p: [round(float(c), 3) for c in p])
    return NS(inner=None, bs=None)


def tube(**k):
    b = np.array([0.5, 0.0, 0.903])
    return dict(dict(n="t", base=b, top=b + [0, 0, 0.11], axis=np.array([0, 0, 1.0]), r=0.0085, h=0.11, tilt=0.0, held=False, cap=None), **k)


def test_a_rack_of_wire_is_seen_round_a_tube_and_nothing_else_is(rack):
    d = tube()
    rim = F.holder_top(rack, d["base"], d["top"], d["r"], ("t",))
    assert rim == {"name": "rack", "z": pytest.approx(TOP)}
    out = np.array([0.8, 0.3, 0.900])
    assert F.holder_top(rack, out, out + [0, 0, 0.11], 0.0085, ("t",)) is None            # on the open bench
    beside = np.array([0.575, 0.0, 0.900])
    assert F.holder_top(rack, beside, beside + [0, 0, 0.11], 0.0085, ("t",)) is None      # beside the rack: it stands on one side only


def test_the_place_in_a_rack_says_how_high_the_rack_is_and_where_the_hand_is_above_it(rack, monkeypatch):
    held = tube(base=np.array([0.2, -0.2, 1.0]), top=np.array([0.2, -0.2, 1.11]), held=True)
    monkeypatch.setattr(F, "hand_of", lambda s, d: "right")
    monkeypatch.setattr(F, "model_xyz", lambda s, h: [0.2, -0.2, 1.099])
    s = F.rack_line(rack, held, np.array([0.5, 0.0, 0.903]), 0.0085, ("t",))
    assert "The place is in rack, which reaches up to z 0.983 round it, 80 mm over the place" in s and "mm between it and t's wall" in s
    assert s.endswith("t's base is higher than that while the right hand's xyz, turned as now, has z over 1.082.")
    assert "turned as now" not in F.rack_line(rack, dict(held, tilt=9.0), np.array([0.5, 0.0, 0.903]), 0.0085, ("t",))
    assert F.rack_line(rack, held, np.array([0.8, 0.3, 0.900]), 0.0085, ("t",)) is None
    for w in ("should", "must", "try ", "best", "first"):
        assert w not in s


def test_lowest_heights_at_a_tube_in_a_rack_are_the_bodys_own(rack, monkeypatch):
    from rua.bodies.unitree_g1d_dex3 import closing as CL
    monkeypatch.setattr(F, "closing", lambda s: CL)
    monkeypatch.setattr(F, "ring_top", lambda *a, **k: 0.900)                             # what the eight rays saw: the bench between the wires
    pts = {k: [0.0, 0.0, -0.05] for k in ("power", "pinch", "tip", "nip")}
    monkeypatch.setattr(F, "shape_points", lambda s: pts)
    asked = {}

    def low_clear(bs, hand, xy, zs, rows, wide, skip=()):
        asked.update(hand=hand, xy=list(xy), zs=list(zs), n=len(rows), wide=wide, skip=skip)
        return [1.004 if r[0] == "tip" and i < 8 else None for i, r in enumerate(rows)]
    rack.ad = NS(low_clear=low_clear, hands=lambda bs: ("left", "right"))
    s = F.low_line(rack, "tube_1", tube())
    assert s.startswith("tube_1 stands in rack, which reaches up to z 0.983 round it: from z 0.983 to its top at 1.013 tube_1 is free") and "tip 1.004" in s and "Not below its top: " in s
    assert asked["hand"] == "left" and asked["skip"] == ("t", "t_cap") and max(asked["zs"]) > 1.03 and min(asked["zs"]) > 0.903 and all(a > b for a, b in zip(asked["zs"], asked["zs"][1:]))
    assert F.low_line(rack, "tube_1", tube(tilt=6.0)) is not None and F.low_line(rack, "tube_1", tube(tilt=20.0)) is None                      # leaning in its cell it stands there
    rack.ad = NS(hands=lambda bs: ("left", "right"))                                      # a body that does not say: the table's heights over the rack's top, not over the bench
    t = F.low_line(rack, "tube_1", tube())
    assert "stands in" not in t and float(t.split("tip ")[-1][:5]) > TOP
    for w in ("should", "must", "try ", "best"):
        assert w not in s


# ------------------------------------------------------------------------------------------------ a thing handed over leaning
@pytest.mark.parametrize("lean", (0.0, 14.0))
def test_the_hands_place_for_a_leaning_thing_is_the_one_where_it_stands_upright(lean, monkeypatch):
    monkeypatch.setattr(F, "at", lambda s, p: [float(c) for c in p])
    monkeypatch.setattr(F, "hand_of", lambda s, d: "right")
    R = np.array(HW.rot_ypr(5.0, 10.0, -3.0))                                             # the hand now
    L = np.array(HW.rot_ypr(0.0, lean, 0.0))                                              # the thing leans forward by so much
    base, hand = np.array([0.2, -0.2, 1.0]), np.array([0.2, -0.2, 1.0]) + L @ np.array([0.0, 0.0, 0.09])
    monkeypatch.setattr(F, "model_xyz", lambda s, h: list(hand))
    q = quat(R)
    s = NS(ad=NS(observe=lambda bs: {"hands": {"right": {"quat_xyzw": q}}}), bs=None)
    d = dict(n="t", base=base, top=base + L @ np.array([0, 0, 0.11]), tilt=lean)
    goal = np.array([0.6, 0.1, 0.9])
    x = F.hand_at(s, d, goal)
    if not lean:
        assert x == f"With the right hand turned as now it is there when that hand's xyz is {F.r3(hand + goal - base)}."
        return
    ypr = [float(x.split(k + " ")[1].split(",")[0].split(";")[0]) for k in ("yaw_deg", "pitch_deg", "roll_deg")]
    xyz = [float(c) for c in x.split("xyz is [")[1].split("]")[0].split(",")]
    turn = np.array(HW.rot_ypr(*ypr)) @ R.T                                               # what following the line does to the hand, and to the thing in it
    axis, foot = turn @ (d["top"] - base), np.array(xyz) - turn @ (hand - base)
    assert math.degrees(math.acos(axis[2] / np.linalg.norm(axis))) < 1.0 and np.linalg.norm(foot - goal) < 0.002


def quat(R):
    w = math.sqrt(max(0.0, 1.0 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    return [(R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w), w]


# ------------------------------------------------------------------------------------------------ the way of a held thing into its cell
@pytest.mark.parametrize("bx, by, mid, tall, top", [(0.36, 0.14, 0.858, 0.114, 0.879), (0.48, 0.14, 0.86, 0.11, 0.82), (0.42, 0.06, 0.86, 0.11, 0.82)])
def test_a_held_tube_goes_into_its_cell_and_not_through_the_racks_wires(bx, by, mid, tall, top):
    """12-22 live: "reached; went around holder_quant_r15 (+0.08 m)", the tube 47 deg askew.  A rack stands loose and the tube touches it at the goal, so the last centimetres might push it 12 mm
    aside: through a wire of 3.5 mm.  (Of 36 made-up racks 10 were crossed, now none; the cell is reached in all of them.)"""
    pytest.importorskip("warp")
    from rua.tests import test_around_1222 as T
    bars = [T.box(f"/r/rack/x{i}", 1, (bx + 0.025 * i - 0.0125, by, top), (0.0035, 0.20, 0.004)) for i in range(-3, 5)]
    bars += [T.box(f"/r/rack/y{i}", 1, (bx, by + 0.025 * i - 0.0125, top), (0.20, 0.0035, 0.004)) for i in range(-3, 5)]
    F_ = T.finder([T.BENCH, T.rod("/r/tube/glass", 0, (T.A[0], T.A[1], mid), 0.0085, tall)] + bars, ["/r/tube", "/r/rack"])
    q = T.with_hand_at(F_, "left", T.A)
    J = F_.b["arms"]["left"]
    m = T.mover(F_, q, J)
    p, R = m.at(m.fk(np.array([[q[n] for n in J]])), "left_hand_palm_link", (0.0, 0.0, 0.0))
    kw = dict(held={"left": ["/r/tube"]}, palm_w={"left": (R[0], p[0])})
    w, joints, _x, g = T.go(F_, q, "left", (bx, by, 1.00), **kw)
    assert w is not None and "rack" in w.info["in_the_way"] and w.Q is not None and not w.goals
    mv, sc = F_.picture(joints, q, T.ROOT, **kw)
    D = sc.pairs(np.concatenate([a + (b - a) * np.linspace(0, 1, 8)[:, None] for a, b in zip(w.Q, w.Q[1:])]))
    rack = [i for i in range(sc.n) if F_.thing(sc, i) == "rack"]
    assert float(D[:, sc.is_held][:, :, rack].min()) > -0.0055
    end = mv.at(mv.fk(w.Q[[-1]]), *F_.b["palms"]["left"])[0][0]
    assert np.linalg.norm(end - g) < 0.003


# ------------------------------------------------------------------------------------------------ words
def test_no_building_coordinates_among_the_action_frames():
    s = F.at_place((None, "elsewhere (16.322, 10.004, 0.939; tilt 93 deg)", {}))
    assert s == "at none of the lab's places" and "16.3" not in s


def test_a_place_right_beside_another_one_says_so(monkeypatch):
    monkeypatch.setattr(F, "at", lambda _s, p: np.asarray(p, float))
    row = lambda k, *p: NS(key=k, rest_w=p)
    here = row("fridge:S2-01", 0.61, 0.15, 0.55)
    sess = lambda *c: NS(inner=NS(_candidate_targets=lambda _n: [here, *c]))
    s = F.place_beside(sess(row("fridge:S2-06", 0.61, 0.165, 0.55), row("fridge:S2-02", 0.61, 0.03, 0.55)), here, {"n": "bottle"}, 0.05)
    assert "fridge:S2-06, is 15 mm from it" in s and "y 0.165" in s and "nearer" in s
    assert F.place_beside(sess(row("fridge:S2-02", 0.61, 0.03, 0.55)), here, {"n": "bottle"}, 0.05) is None          # 120 mm: the tolerance is true
    assert F.place_beside(sess(row("fridge:S1-01", 0.61, 0.16, 0.30), row("the same by another name", 0.61, 0.15, 0.55)), here, {"n": "bottle"}, 0.05) is None
