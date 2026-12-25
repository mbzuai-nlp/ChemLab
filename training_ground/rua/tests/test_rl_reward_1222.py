"""Offline tests of the training signal (rua/skills/*/reward.py) and of what it adds up to (rua/rl_lab/reward.py).  No simulator: made-up
scenes, a made-up body with hands of its own names; the code under test is the real one."""
import importlib
import json
import math
import random
import re
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rua.rl_lab import reward as RL
from rua.skills import _reward as RW

REPO = Path(__file__).resolve().parents[2]
CLASSES = ("pick", "place", "press", "door", "base", "uncap", "recap", "pour", "valve", "regulator", "part", "knob", "pipette", "scrape", "connect", "disconnect", "swirl")
phi_of = lambda c: importlib.import_module(f"rua.skills.{c}.reward").phi


# ------------------------------------------------------------------------------------------------ a made-up scene and body
def claw(p, name="claw", **kw):
    """A hand of a body nobody has: one finger called 'spike'."""
    return RW.Hand(name, p, {"spike": p}, **kw)


class Inner:
    """Items as boxes: {name: [position of the base centre, half sizes, tilt about x (deg)]}."""

    def __init__(self, items):
        self.items, self.station = items, "a"
        self.env = NS(scene=dict.fromkeys(items))
        self.scene = NS(assets={}, containers={}, cid_of={}, target=lambda loc, cid: NS(kind="pad", rest_w=tuple(loc["at"]), item_rot_w=None, grasp=None))

    def pose(self, n):
        p, _h, t = self.items[n]
        a = math.radians(t) / 2
        return list(p), [math.sin(a), 0.0, 0.0, math.cos(a)]

    def tilt_deg(self, q):
        return math.degrees(math.acos(max(-1.0, min(1.0, 1.0 - 2.0 * (q[0] ** 2 + q[1] ** 2)))))

    def held(self, n):
        return False


@pytest.fixture(autouse=True)
def boxes(monkeypatch):
    def corners(inner, n):
        h = inner.items[n][1]
        return [[sx * h[0], sy * h[1], z] for sx in (-1, 1) for sy in (-1, 1) for z in (0.0, 2 * h[2])]
    monkeypatch.setattr(RW.CH, "_local_corners", corners)
    monkeypatch.setattr(RW.CH, "scene_name", lambda inner, cid: cid)
    monkeypatch.setattr(RW.CH, "sync_part", lambda: None)


def run(cls, inner, hands, readout, mem, touches=(), **ctx):
    return phi_of(cls)(inner, dict(ctx, hands=list(hands), readout=dict(readout), mem=mem, touches=lambda: list(touches)))


BOTTLE = ("bottle", [[0.5, 0.0, 0.9], [0.03, 0.03, 0.05], 0.0])


def bottle(**moved):
    it = [list(BOTTLE[1][0]), list(BOTTLE[1][1]), 0.0]
    it[0] = [a + b for a, b in zip(it[0], moved.get("by", (0, 0, 0)))]
    it[2] = moved.get("tilt", 0.0)
    return Inner({"bottle": it})


MISS = {"success": False, "code": "X"}


# ------------------------------------------------------------------------------------------------ the shapes
def test_near_falls_strictly_and_never_flat():
    ds = [i * 0.02 for i in range(200)]
    v = [RW.near(d, 0.8) for d in ds]
    assert all(a > b for a, b in zip(v, v[1:])) and v[0] == 1.0 and abs(RW.near(0.8, 0.8) - RW.AT_START) < 1e-12 and v[-1] > 0.0


def test_every_pack_has_a_signal_and_none_names_a_robot():
    for c in CLASSES:
        assert callable(phi_of(c)), c
    robots = re.compile(r"\b(unitree|g1d?|dex3|h2plus|franka)\b|[\"'](left|right|thumb|index|middle|palm)[\"']", re.I)
    for f in [REPO / "rua/skills/_reward.py"] + [REPO / f"rua/skills/{c}/reward.py" for c in CLASSES]:
        assert not robots.findall(re.sub(r'"""[\s\S]*?"""|#.*', "", f.read_text())), f


@pytest.mark.parametrize("cls", CLASSES)
def test_one_exactly_when_the_judge_says_so(cls):
    """Whatever the class computes, the judge decides about 1."""
    deco = RW.judged(cls)
    f = deco(lambda inner, ctx, r: RW.out(r["raw"], "x"))
    assert f(None, {"readout": {"success": True, "raw": 0.2}})["phi"] == 1.0
    assert f(None, {"readout": {"success": False, "raw": 5.0}})["phi"] == RW.GOAL_MET < 1.0
    assert f(None, {"readout": {"success": False, "raw": -1.0}})["phi"] == 0.0


# ------------------------------------------------------------------------------------------------ pick / place
def test_pick_either_hand_from_the_first_centimetre():
    inner, mem = bottle(), {}
    a, b = [0.1, 0.4, 1.1], [0.1, -0.4, 1.1]
    p0 = run("pick", inner, [claw(a, "a"), claw(b, "b")], MISS, mem, container="bottle")["phi"]
    assert 0.0 < p0 < 0.05
    c = np.array([0.5, 0.0, 0.95])
    for who in ("a", "b"):
        last = p0
        for x in (0.02, 0.1, 0.3, 0.6, 0.9, 1.0):
            q = {"a": np.array(a), "b": np.array(b)}
            q[who] = q[who] + x * (c - q[who])
            p = run("pick", inner, [claw(q["a"], "a"), claw(q["b"], "b")], MISS, mem, container="bottle")["phi"]
            assert p > last, (who, x)
            last = p
        assert last <= 0.3


def test_pick_order_touch_grip_lift_and_fall():
    mem, at = {}, [0.5, 0.0, 0.95]
    run("pick", bottle(), [claw([0.1, 0.4, 1.1])], MISS, mem, container="bottle")
    near = run("pick", bottle(), [claw(at)], MISS, mem, container="bottle")["phi"]
    one = [{"hand": "claw", "item": "bottle", "n": 1.0, "at": [0.53, 0.0, 0.95]}]
    two = one + [{"hand": "claw", "item": "bottle", "n": 1.0, "at": [0.47, 0.0, 0.95]}]
    t1 = run("pick", bottle(), [claw(at)], MISS, mem, one, container="bottle")["phi"]
    t2 = run("pick", bottle(), [claw(at)], MISS, mem, two, container="bottle")["phi"]
    g = run("pick", bottle(), [claw(at, gripped="bottle")], MISS, mem, two, container="bottle")["phi"]
    up = [run("pick", bottle(by=(0, 0, z)), [claw(at, gripped="bottle")], MISS, mem, two, container="bottle")["phi"] for z in (0.005, 0.015, 0.03)]
    assert near == t1 < t2 < g < up[0] < up[1] < up[2] <= RW.GOAL_MET                     # 12-22: a touch from one side is no step of its own
    down = run("pick", bottle(tilt=90.0), [claw(at)], MISS, mem, container="bottle")["phi"]
    floor = run("pick", bottle(by=(0, 0, -0.9), tilt=90.0), [claw(at)], MISS, mem, container="bottle")["phi"]
    assert floor == 0.0 < down < near


def test_place_way_there_and_let_go():
    to, mem = {"at": [0.0, 0.6, 0.9]}, {}
    f = lambda by, held, r=MISS, **kw: run("place", bottle(by=by, **kw), [claw([0.5 + by[0], by[1], 0.95 + by[2]], holding="bottle" if held else None)], r, mem,
                                           container="bottle", plan={"to": to})["phi"]
    way = [f((-0.5 * x, 0.6 * x, 0.2 * (1 - x)), True) for x in (0.0, 0.1, 0.3, 0.6, 0.9)]
    assert all(a < b for a, b in zip(way, way[1:])) and way[0] <= 0.07
    there, let_go = f((-0.5, 0.6, 0.0), True), f((-0.5, 0.6, 0.0), False)
    assert way[-1] < there < let_go < 1.0 and f((-0.5, 0.6, 0.0), False, {"success": True}) == 1.0
    assert f((-0.5, 0.6, 0.0), False, tilt=32.0) < there                                                            # let go while it leans (seen live: it fell a moment later)
    half = f((-0.25, 0.3, 0.0), True)
    assert f((-0.25, 0.3, 0.0), False) < half and f((-0.25, 0.3, 0.0), False, tilt=90.0) < f((-0.25, 0.3, 0.0), False)
    assert f((-0.25, 0.3, -0.9), False, tilt=90.0) == 0.0


# ------------------------------------------------------------------------------------------------ joints, keys, caps
def joint(cls, monkeypatch, v, hand, mem, touch=0.0, ok=False, v0=0.0, goal=1.2):
    monkeypatch.setattr(RW, "grip_box", lambda *a: (np.array([0.5, 0.0, 1.0]), np.eye(3), np.array([0.01, 0.05, 0.01])))
    monkeypatch.setattr(RW, "touches_part", lambda *a: touch)
    r = {"success": ok, "code": "DOOR_SHORT", "instrument": "i", "joint": "j", "value": v, "start": v0, "goal": goal}
    return run(cls, None, [claw(hand)], r, mem)["phi"]


@pytest.mark.parametrize("cls", ("door", "part", "knob"))
@pytest.mark.parametrize("goal", (1.2, -1.2, 0.459))
def test_joint_travel_counts_whatever_the_hand_does(cls, goal, monkeypatch):
    mem, far, at = {}, [0.0, 0.4, 0.8], [0.5, 0.0, 1.0]
    p0 = joint(cls, monkeypatch, 0.0, far, mem, goal=goal)
    p1 = joint(cls, monkeypatch, 0.0, at, mem, goal=goal)
    p2 = joint(cls, monkeypatch, 0.0, at, mem, touch=3.0, goal=goal)
    assert 0.0 < p0 < 0.05 < p1 <= 0.25 < p2 <= 0.36
    trav = [joint(cls, monkeypatch, goal * x, far, mem, goal=goal) for x in (0.05, 0.2, 0.5, 0.8, 0.97)]      # let go, the hand far away
    assert p2 < trav[0] and all(a < b for a, b in zip(trav, trav[1:])) and trav[-1] < 1.0
    assert joint(cls, monkeypatch, goal * 1.4, far, mem, goal=goal) < trav[-1]                                  # past the goal: back down
    assert joint(cls, monkeypatch, -goal * 0.3, at, mem, touch=3.0, goal=goal) < p2                             # the wrong way
    assert joint(cls, monkeypatch, goal, far, mem, ok=True, goal=goal) == 1.0


def test_joint_signal_has_no_jump_when_the_part_starts_to_move(monkeypatch):
    mem, far = {}, [0.0, 0.4, 0.8]
    v = [joint("door", monkeypatch, 1.2 * x / 1000, far, mem) for x in range(0, 60)]
    assert max(b - a for a, b in zip(v, v[1:])) < 0.03 and all(b >= a for a, b in zip(v, v[1:]))


class Watch:
    GATE_M, HOLD_FRAC = 0.012, 0.9

    def __init__(self, keys=("k",)):
        self.keys, self.key, self.iid = list(keys), keys[0], "i"
        self.pts = {k: [0.5, 0.1 * i, 0.8] for i, k in enumerate(keys)}
        self.met, self.holds, self.dwell, self.best, self.travel = {}, {}, {}, {}, 0.0

    def plan(self, k):
        return NS(meta={"point_w": self.pts[k]})

    def _post(self, gp, tip):
        return {"touch_force_n": 2.0 if self.travel else 0.0, "key_travel_frac": self.travel}


def test_press_finger_to_key_then_the_key():
    w, mem = Watch(), {}
    f = lambda p, r=MISS, **kw: run("press", NS(attach_gestures=lambda: None), [claw(p), claw([0.0, -0.5, 0.8], "other")], r, mem, press_watch=w, **kw)["phi"]
    way = [f([0.5 - d, 0.0, 0.8 + d]) for d in (0.3, 0.29, 0.2, 0.1, 0.03, 0.0)]
    assert way[0] <= 0.07 and all(a < b for a, b in zip(way, way[1:])) and way[-1] <= 0.61
    down = []
    for x in (0.1, 0.3, 0.5):
        w.travel = x
        down.append(f([0.5, 0.0, 0.8]))
    assert way[-1] < down[0] < down[1] < down[2] < 1.0
    w.met["k"] = 0.1
    assert f([0.0, 0.0, 1.0]) == RW.GOAL_MET and f([0.0, 0.0, 1.0], {"success": True}) == 1.0                    # pressed once is pressed
    assert f([0.0, 0.0, 1.0], {"success": False, "other_keys_pressed": ["z"]}) == pytest.approx(RW.GOAL_MET / 2)


def test_uncap_turn_counts_and_a_dropped_cap_does_not():
    inner, mem = Inner({"bottle": BOTTLE[1], "bottle_cap": [[0.5, 0.0, 1.0], [0.015, 0.015, 0.01], 0.0]}), {}
    r = lambda **k: dict({"success": False, "code": "CAP_ON", "cap_on": True, "cap_body": "bottle_cap", "cap_xyz": [0.5, 0, 1.0], "cap_twist_deg": 0.0,
                          "thread_model": {"unscrew_deg": 360.0}, "container_tilt_deg": 0.0}, **k)
    f = lambda p, **k: run("uncap", inner, [claw(p, gripped=k.pop("grip", None))], r(**k), mem, container="bottle")["phi"]
    p0, p1 = f([0.1, 0.4, 1.1]), f([0.5, 0.0, 1.01])
    g = f([0.5, 0.0, 1.01], grip="bottle_cap")
    turns = [f([0.1, 0.4, 1.1], cap_twist_deg=x) for x in (30, 90, 180, 350)]                                    # let go to take a new grip: kept
    off = f([0.1, 0.4, 1.1], cap_on=False, cap_in_hand=True)
    assert p0 < 0.05 < p1 < g < turns[0] < turns[1] < turns[2] < turns[3] < off < 1.0
    assert f([0.1, 0.4, 1.1], cap_on=False, cap_on_floor=True) < off / 1.5


def test_recap_cap_to_the_mouth(monkeypatch):
    m = importlib.import_module("rua.skills.recap.reward")
    monkeypatch.setattr(m, "seat", lambda inner, n: ([0.5, 0.0, 1.0], NS(cfg=NS(screw_rad=math.pi, thread_start_m=0.005))))
    mem = {}

    def f(cap, on=False, tw=0.0, held=True, ok=False):
        inner = Inner({"bottle": BOTTLE[1], "bottle_cap": [cap, [0.015, 0.015, 0.01], 0.0]})
        r = {"success": ok, "cap_on": on, "cap_body": "bottle_cap", "cap_xyz": cap, "cap_twist_deg": tw, "container_tilt_deg": 0.0}
        return run("recap", inner, [claw(cap if held else [0.0, 0.5, 1.2], gripped="bottle_cap" if held else None)], r, mem, container="bottle")["phi"]
    start = f([0.7, 0.0, 0.9], held=False)
    v = [f([0.7, 0.0, 0.9])] + [f([0.5 + d, 0.0, 1.0 + d]) for d in (0.1, 0.05, 0.02)] + [f([0.5, 0.0, 1.002], tw=-x) for x in (0.0, 60.0, 170.0)] + [f([0.5, 0.0, 1.0], on=True)]
    assert start < 0.05 and all(a < b for a, b in zip([start] + v, v)) and v[-1] < 1.0 == f([0.5, 0.0, 1.0], on=True, ok=True)


def test_valve_and_regulator_turn(monkeypatch):
    monkeypatch.setattr(RW, "link_box", lambda inner, art, joint, ctx: (ctx["mem"].setdefault("turn_link", "wheel") and np.array([0.5, 0.0, 1.0]), np.eye(3), np.array([0.03, 0.03, 0.01])))
    inner = NS(env=NS(scene={"valvehead_c": NS(cfg=NS(prim_path="/World/envs/env_.*/Valve_c"))}))
    for cls, sense in (("valve", -1), ("regulator", 1)):
        mem = {}
        f = lambda p, deg=0.0, touches=(): run(cls, inner, [claw(p)], {"success": False, "cylinder": "c", "joint": "j", "need_deg": 72.0, "turned_deg": deg * sense, "sense": sense}, mem, touches)["phi"]
        p0, p1 = f([0.1, 0.3, 1.2]), f([0.5, 0.0, 1.0])
        p2 = f([0.5, 0.0, 1.0], touches=[{"hand": "claw", "prim": "Valve_c/wheel/mesh", "n": 4.0}])
        v = [f([0.1, 0.3, 1.2], d) for d in (5, 20, 50, 70)]
        assert p0 < 0.05 < p1 < p2 < v[0] < v[1] < v[2] < v[3] < 1.0 and f([0.5, 0.0, 1.0], -20) < p1


# ------------------------------------------------------------------------------------------------ tools, tubes, swirl, base
def test_pipette_strokes():
    mem, n = {}, 2
    ph = lambda W: NS(W=W, holder=NS(cid="none", base_w=(0, 0, 0), part=None))
    st = NS(error=None, name="tool", strokes=n, done_strokes=0, loaded=False, spilled=0, at=[0.0, 0.0, 1.0],
            phase=lambda k, a: ph([0.5, 0.0, 1.0] if a == "draw" else [0.5, 0.4, 1.0]))
    st.tool_now = lambda: (st.at, st.at, [0, 0, 1], None)

    def f(at, held, loaded=False, done=0, hand=None, spilled=0, ok=False):
        st.at, st.loaded, st.done_strokes, st.spilled = at, loaded, done, spilled
        return run("pipette", Inner({"tool": [[0, 0, 0.9], [0.01, 0.01, 0.1], 0]}), [claw(hand or at)], {"success": ok, "tool_held": held, "tool_off_dock_mm": 0.0}, mem, tooluse=st)["phi"]
    seq = [f([0, 0, 1], False, hand=[0.5, 0.5, 1.2]), f([0, 0, 1], False, hand=[0.1, 0.1, 1.0]), f([0, 0, 1], True)]
    for k in range(n):
        seq += [f([0.25, 0, 1], True, done=k), f([0.5, 0, 1], True, done=k), f([0.5, 0, 1], True, True, k), f([0.5, 0.2, 1], True, True, k), f([0.5, 0.4, 1], True, True, k)]
        if k + 1 < n:
            seq.append(f([0.5, 0.4, 1], True, done=k + 1))
    assert seq[0] <= 0.02 and all(a < b for a, b in zip(seq, seq[1:])), seq
    assert f([0.5, 0.2, 1], True, True, 0, spilled=1) < f([0.5, 0.2, 1], True, True, 0) and f([0.5, 0.4, 1], True, done=n, ok=True) == 1.0


def test_connect_and_disconnect():
    plug = NS(PAS=NS(SPEC=NS(STUB={"nut_len_m": 0.02, "tube_len_m": 0.1}), UNSEAT_M=0.02), port=lambda p: ([1.0, 0.0, 1.0], [0, 0, 1]))

    def con(at, held, hand, mem, seated=False, wrong=()):
        plug.stub_pose = lambda n: (at, [0.0, 1.0, 0.0])
        r = {"success": False, "ends": ["p"], "stubs": {"s": {"seated": "p" if seated else None, "held": held, "nut_face": at, "home_off_mm": 0}},
             "seated": {"p": ["s"] if seated else []}, "wrong_port": list(wrong)}
        return run("connect", None, [claw(hand)], r, mem, plug=plug)["phi"]
    mem = {}
    v = [con([0, 0, 1], False, [0.4, 0.6, 1.2], mem), con([0, 0, 1], False, [0.0, 0.06, 1.0], mem), con([0, 0, 1], True, [0.0, 0.06, 1.0], mem),
         con([0.5, 0, 1], True, [0.5, 0.06, 1.0], mem), con([0.98, 0, 1], True, [0.98, 0.06, 1.0], mem), con([1.0, 0, 1], False, [0, 0, 1], mem, seated=True)]
    assert v[0] <= 0.02 and all(a < b for a, b in zip(v, v[1:])) and con([0.5, 0, 1], True, [0.5, 0.06, 1.0], mem, wrong=["q"]) < v[3]

    def dis(at, held, out_mm, home_mm, mem, seated=True, hand=None):
        plug.stub_pose = lambda n: (at, [0.0, 1.0, 0.0])
        r = {"success": False, "unseated": {"s": {"port": "p", "seated_now": seated, "out_mm": out_mm, "held": held, "home_off_mm": home_mm}}}
        return run("disconnect", Inner({"s": [at, [0.01, 0.01, 0.01], 0]}), [claw(hand or at)], r, mem, plug=plug)["phi"]
    mem = {}
    v = [dis([1, 0, 1], False, 0, 1000, mem, hand=[0.5, 0.5, 1.3]), dis([1, 0, 1], False, 0, 1000, mem, hand=[1, 0.06, 1]), dis([1, 0, 1], True, 0, 1000, mem),
         dis([1, 0, 1], True, 12, 1000, mem), dis([1, 0, 1], True, 40, 960, mem, False), dis([0.5, 0, 1], True, 500, 500, mem, False), dis([0, 0, 1], False, 1000, 5, mem, False)]
    assert v[0] <= 0.02 and all(a < b for a, b in zip(v, v[1:])), v


def test_swirl_turns():
    w, inner, mem = NS(n="bottle", REVS_MIN=2.0, SPAN_MIN_MM=10.0, TILT_MAX_DEG=20.0), bottle(), {}
    f = lambda rev, span, tilt=0.0, held=True: run("swirl", inner, [claw([0.5, 0, 0.95])], {"success": False, "revolutions": rev, "span_mm": span, "max_tilt_deg": tilt, "held": held,
                                                                                      "held_at_start": True}, mem, swirl_watch=w)["phi"]
    v = [f(0, 0), f(0, 5), f(0.2, 12), f(1.0, 12), f(1.9, 12)]
    assert v[0] <= 0.1 and all(a < b for a, b in zip(v, v[1:])) and f(1.0, 12, 25) < f(1.0, 12) and f(1.0, 12, held=False) < f(1.0, 12)


def test_base_hands_in_then_nearer():
    f = lambda o, d, mem, still=True: run("base", None, [], {"success": False, "want": "b", "held_at_start": "x", "still_held": still}, mem, overhang_m=o, to_station_m=d)["phi"]
    mem = {}
    v = [f(0.3, 3.0, mem), f(0.1, 3.0, mem), f(0.0, 3.0, mem), f(0.0, 2.0, mem), f(0.0, 0.5, mem)]
    assert v[0] < 0.05 and all(a < b for a, b in zip(v, v[1:])) and f(0.0, 0.5, mem, False) < v[-1] / 2


def test_pour_over_then_in(monkeypatch):
    import sys
    PC = NS(DROP_ML=0.5, profile=lambda a: {"z_lip": 0.1, "r_lip": 0.0}, opening=lambda a: (0.1, 0.02), retained_m3=lambda pr, th: max(0.0, 100e-6 * (1 - th / math.pi)),
            lip_point=lambda pr, p, q, off: ([p[0], p[1], p[2] + 0.1], 2.0 * math.asin(q[0])))
    pkg = NS(pour_check=PC)
    monkeypatch.setitem(sys.modules, "matterix_tasks", NS(chemlab_embodied=pkg))
    monkeypatch.setitem(sys.modules, "matterix_tasks.chemlab_embodied", pkg)
    mem = {}

    def f(dx, tilt=0.0, into=0.0, spilled=0.0, held=True, dz=0.0):
        inner = Inner({"src": [[0.5 + dx, 0.0, 1.0 + dz], [0.03, 0.03, 0.05], tilt], "tgt": [[0.5, 0.0, 0.95], [0.05, 0.05, 0.05], 0.0]})
        inner.scene.assets = {"src": "a", "tgt": "b"}
        return run("pour", inner, [claw([0.5 + dx, 0, 1.05], holding="src" if held else None)], {"success": False, "want_ml": 50.0, "fill_ml": 50.0, "into_opening_ml": into, "spilled_ml": spilled,
                                                                                               "left_in_source_ml": 50.0 - into - spilled}, mem, pour_watch=NS(src="src", tgt="tgt"))["phi"]
    v = [f(0.5), f(0.3), f(0.1), f(0.0), f(0.0, 40), f(0.0, 80), f(0.0, 100, 10), f(0.0, 120, 30), f(0.0, 160, 50)]
    assert v[0] <= 0.05 and all(a < b for a, b in zip(v, v[1:])), v
    assert f(0.0, 120, 30, 10) < f(0.0, 120, 30) and f(0.1, held=False) < f(0.1)


# ------------------------------------------------------------------------------------------------ read only
def test_reading_leaves_the_judge_alone(monkeypatch):
    class W:
        def __init__(self):
            self.dwell, self.n, self.track = {"k": 0.1}, 3, [1]
    hook = lambda ex: None
    tr = NS(touched={"a": 1}, samples=4)
    sess = NS(inner=NS(step_hook=hook, _sync_collat=tr, handled=["a", "b"]), ctx={"collateral": {"a": {}, "b": {"loc": {"robot": "gripper"}}, "c": {}}},
              watch=W(), tooluse=None, boat=None, tongs=None, plug=None)
    seen = {}
    monkeypatch.setattr(RW.CH, "snapshot", lambda inner, skip=(), track=True: seen.update(skip=set(skip)) or {})
    with RW.untouched(sess):
        sess.watch.dwell["k"] = 9.0
        sess.watch.n += 1
        sess.watch.track.append(2)
        sess.inner.step_hook, sess.inner._sync_collat, sess.inner._sync_moved_other = None, None, ["x"]
        RW.CH.snapshot(NS(handled=["a", "b", "c"]), skip={"own"})
    assert sess.watch.dwell == {"k": 0.1} and sess.watch.n == 3 and sess.watch.track == [1]
    assert sess.inner.step_hook is hook and sess.inner._sync_collat is tr and not hasattr(sess.inner, "_sync_moved_other")
    assert seen["skip"] == {"own", "c"}                                                          # only what was touched or held is looked up


# ------------------------------------------------------------------------------------------------ what it adds up to
def row(phis, ok=False, cls="door", ep="e1", k=1, command=1, key=None, events=None, **kw):
    r = {"round": 0, "ep": ep, "k": k, "key": key or f"{command}|v{k}", "command": command, "verb_class": cls, "verdict": {"success": ok, "code": "OK" if ok else "NO"}, "turns": len(phis) - 1,
         "reward": [{"turn": i, "phi": p, "events": (events or {}).get(i, [])} for i, p in enumerate(phis)]}
    return dict(r, **kw)


def test_sums_telescope_and_to_and_fro_earns_nothing():
    rnd = random.Random(3)
    phis = [0.03] + [rnd.random() * 0.9 for _ in range(9)]
    v = RL.verb_of(row(phis))
    gain = sum(b - a for a, b in zip(v["phi"], v["phi"][1:]))
    assert gain == pytest.approx(phis[-1] - phis[0])
    v = RL.verb_of(row([0.1, 0.6, 0.1, 0.6, 0.1]))
    assert v["R"] == 0.0 and sum(b - a for a, b in zip(v["phi"], v["phi"][1:])) == pytest.approx(0.0)


def test_verb_and_call_returns_order():
    nothing, look = RL.verb_of(row([0.03, 0.03])), RL.verb_of(row([0.03, 0.03, 0.03, 0.03]))
    walk, near = RL.verb_of(row([0.03, 0.06, 0.05])), RL.verb_of(row([0.03, 0.1, 0.22]))
    part, done = RL.verb_of(row([0.03, 0.2, 0.6])), RL.verb_of(row([0.03, 0.2, 1.0], ok=True))
    R = [v["R"] for v in (nothing, look, walk, near, part, done)]
    assert R[0] == R[1] == 0.0 < R[2] < R[3] < R[4] < R[5] == 1.0 and R[2] < 0.05 and R[4] < 0.5
    first = [RL.call_returns(v, {})[0] for v in (nothing, look, walk, near, part, done)]
    assert first[0] == first[1] == 0.0 < first[2] < first[3] < first[4] < first[5]


def test_every_price_is_of_something_that_is_reported():
    """The table of prices and what the lab's read-outs can say are the same list: a price nobody can be charged says nothing (12-22: over_force; no judge has a limit on force)."""
    sess = NS(inner=None, reward_seen={}, reward_mem={}, ctx={})
    r = {"collateral": [{"container": "a", "dropped": True}, {"container": "b", "tilt_deg": 85.0}, {"container": "c", "tilt_deg": 0.0, "moved_mm": 40.0}],
         "code": "SPILLED", "other_keys_pressed": ["start"], "wrong_port": ["inlet"]}
    assert {e["kind"] for e in RW.events_of(sess, r)} == set(RL.EVENT)


def test_turns_that_ran_nothing_and_events_cost():
    v = RL.verb_of(row([0.03, 0.03, 0.3, 0.3], events={2: [{"kind": "knocked_over", "item": "x"}], 3: [{"kind": "knocked_over", "item": "x"}, {"kind": "wrong_key", "item": "z"}]}))
    c = RL.turn_costs(v, {1: {"code": False, "cut": True}, 2: {"code": True, "cut": False}, 3: {"code": False, "cut": False}})
    assert c == [RL.CUT, RL.EVENT["knocked_over"], pytest.approx(RL.NOTHING_RAN + RL.EVENT["wrong_key"])]        # an event is charged once
    many = RL.verb_of(row([0.0, 0.0], events={1: [{"kind": "dropped", "item": str(i)} for i in range(9)]}))
    assert RL.turn_costs(many, {}) == [RL.EVENT_MAX]
    # a cost is the call's own: the call before it does not pay
    late = RL.verb_of(row([0.0, 0.2, 0.2], events={2: [{"kind": "dropped", "item": "x"}]}))
    clean = RL.verb_of(row([0.0, 0.2, 0.2]))
    assert RL.call_returns(late, {})[0] == RL.call_returns(clean, {})[0] and RL.call_returns(late, {})[1] == RL.call_returns(clean, {})[1] - RL.EVENT["dropped"]
    # trying and knocking something over is not worse than not trying
    tried = RL.verb_of(row([0.03, 0.35], events={1: [{"kind": "knocked_over", "item": "x"}]}))
    assert RL.call_returns(tried, {})[0] > RL.call_returns(RL.verb_of(row([0.03, 0.03])), {})[0]


def test_giving_up_is_the_worst_first_call():
    """The 12-21 pilot learned to end hard verbs with done(): here that is worse than a try that brought nothing, a reply without code, or one that was cut."""
    quit_ = RL.verb_of(row([0.03, 0.03], end="done"))
    g = RL.call_returns(quit_, {1: {"code": True, "cut": False}})[0]
    long = RL.verb_of(row([0.03] * 7, end="turns"))
    for bad in ({}, {1: {"code": False, "cut": False}}, {1: {"code": False, "cut": True}}, {t: {"code": False, "cut": True} for t in range(1, 7)}):
        assert RL.call_returns(long, bad)[0] > g, bad
    clumsy = RL.verb_of(row([0.03, 0.08, 0.08], events={1: [{"kind": "knocked_over", "item": "x"}]}, end="turns"))
    assert RL.call_returns(clumsy, {})[0] > g
    # only looking until the turns are used up (what the pilot's last rounds did) is no way out, looking first is free
    look = RL.verb_of(row([0.03] * 5, end="turns_used", controls=[]))
    asked = {t: {"code": True, "cut": False, "try": False} for t in range(1, 5)}
    assert RL.call_returns(look, asked) == [pytest.approx(-RL.NO_TRY)] * 4
    act = RL.verb_of(row([0.03, 0.03, 0.03, 0.2, 0.2], end="turns_used", controls=["move:reached"]))
    assert RL.call_returns(act, asked)[0] > 0.0 and RL.turn_costs(act, asked) == [0.0] * 4
    stand = RL.verb_of(row([0.03, 0.08, 0.08], end="turns_used", controls=["base:reached", "tuck:reached"]))             # the body came nearer, no hand was used
    assert RL.call_returns(stand, {})[0] < 0.05 and RL.tried(stand) is False and RL.tried(RL.verb_of(row([0.0, 0.0]))) is None
    assert RL.turn_costs(RL.verb_of(row([0.03, 0.03], controls=["base:reached"])), {}) == [0.0]                          # still open (rl_lab/env.py): nothing is known yet
    # done() on a verb that is done costs nothing, and going on after it is done earns less
    good, slow = RL.verb_of(row([0.0, 1.0], ok=True, end="done")), RL.verb_of(row([0.0, 1.0, 1.0, 1.0], ok=True, end="turns"))
    assert RL.turn_costs(good, {}) == [0.0] and RL.call_returns(good, {})[0] > RL.call_returns(slow, {})[0]
    # nearly there and wrongly done costs less than not started and wrongly done
    assert RL.turn_costs(RL.verb_of(row([0.0, 0.9], end="done")), {})[0] < RL.turn_costs(RL.verb_of(row([0.0, 0.1], end="done")), {})[0]


def test_skipping_never_pays_and_walks_weigh_nothing():
    lst = [{"k": 1, "verb_class": "base"}] + [{"k": k, "verb_class": "door"} for k in range(2, 6)]
    full = [RL.verb_of(row([0.0, 1.0], ok=True, k=k)) for k in range(2, 6)]
    skip = [RL.verb_of(row([0.0, 0.0], k=2)), RL.verb_of(row([0.0, 1.0], ok=True, k=3))]                          # one left undone, two never reached
    helped = [RL.verb_of(row([], k=2, assisted=True, because=1))] + full[1:]
    walk = [RL.verb_of(row([0.0, 1.0], ok=True, cls="base", k=1, by="auto"))]
    S = lambda vs: RL.episode_return(vs, fixed=lst)["S"]
    assert S(full) == 1.0 and S(skip) == 0.25 and S(helped) == 0.75 and S(walk) == 0.0 and S(walk + full) == S(full)
    free = RL.verb_of(row([1.0, 1.0], ok=True, k=2))                                                              # was already so: not earned
    assert free["given"] and S([free] + full[1:]) == 0.75
    r = RL.episode_return(helped, fixed=lst, score=1.0)
    assert r["ret"] == pytest.approx(0.8 * 0.75 + 0.2 * 0.75)


def test_a_verb_the_scene_cannot_offer_is_nobodys_failure():
    m = run("pipette", None, [claw([0, 0, 1])], MISS, {}, tooluse=NS(error="no tool plan"))
    assert m["stage"] == "not_available" and m["phi"] == 0.0
    v = RL.verb_of(dict(row([0.0, 0.0], cls="pipette", k=2), reward=[dict(m, turn=0), dict(m, turn=1)]))
    assert v["infra"] and v["gone"]
    lst = [{"k": 1, "verb_class": "door"}, {"k": 2, "verb_class": "pipette"}]
    assert RL.episode_return([RL.verb_of(row([0.0, 1.0], ok=True)), v], fixed=lst)["S"] == 0.5
    st = RL.stats([v], {id(v): {}}, {}, {}, [])
    assert st["asked"] == 0 and st["not_available"] == {"1|v2": 1}


def test_next_verbs_of_the_command_count_only_after_own_success():
    pick, walk, pour = row([0.0, 1.0], ok=True, cls="pick", k=1), row([0.0, 1.0], ok=True, cls="base", k=2, by="auto"), row([0.0, 1.0], ok=True, cls="pour", k=3)
    a = [RL.verb_of(r) for r in (pick, walk, pour)]
    assert RL.next_share(a)[id(a[0])] == RL.NEXT_GAMMA                                                             # across the walk
    b = [RL.verb_of(r) for r in (dict(pick, verdict={"success": False}), walk, pour)]
    assert RL.next_share(b)[id(b[0])] == 0.0
    c = [RL.verb_of(r) for r in (pick, dict(pour, command=2))]
    assert RL.next_share(c)[id(c[0])] == 0.0                                                                      # another command: not its doing
    # a door the model opened, a pick it failed (the helper put the item into its hand), a place it did with it: nothing of the place reaches back
    door, bad, place = row([0.0, 1.0], ok=True, cls="door", k=1), row([0.0, 0.0], ok=False, cls="pick", k=2), row([0.2, 1.0], ok=True, cls="place", k=3)
    d = [RL.verb_of(r) for r in (door, bad, place)]
    assert RL.next_share(d) == {id(d[0]): 0.0, id(d[1]): 0.0, id(d[2]): 0.0} and d[2]["R"] == 1.0
    e = [RL.verb_of(r) for r in (door, dict(bad, verdict={"success": True, "code": "OK"}), place)]
    assert RL.next_share(e)[id(e[0])] == RL.NEXT_GAMMA + RL.NEXT_GAMMA ** 2 and RL.next_share(e)[id(e[1])] == RL.NEXT_GAMMA


def test_round_from_the_drivers_files(tmp_path):
    ok_code, no_code = "```python\nmove('left', [0, 0, 1])\ndone()\n```", "I would open the door."
    for i, (phis, ok, rep) in enumerate((([0.03, 0.3, 1.0], True, ok_code), ([0.03, 0.05, 0.05], False, no_code), ([0.03, 0.2, 0.2], False, ok_code))):
        d = tmp_path / "drivers" / f"p{i}"
        d.mkdir(parents=True)
        key = "4|Open the door."
        vs = [row([0.1, 1.0], ok=True, cls="base", ep=f"e{i}", k=3, command=4, by="auto"), row(phis, ok=ok, ep=f"e{i}", k=4, command=4, key=key),
              row([], ep=f"e{i}", k=5, command=4, assisted=True, because=4), dict(row([0.0, 1.0], ok=True, ep=f"e{i}", k=9, command=9), round=1)]
        vs.append({"kind": "episode", "ep": f"e{i}", "round": 0, "end": "gate_stop", "score": 0.1, "assisted": True})
        (d / "verbs.jsonl").write_text("".join(json.dumps(v) + "\n" for v in vs) + '{"half a li')
        calls = [{"messages": [], "reply": rep, "reply_ids": [1, 2], "reply_lp": [-0.1, -0.2],
                  "meta": {"round": 0, "ep": f"e{i}", "k": 4, "key": key, "turn": t, "verb_class": "door", "tokens_out": 2, "finish": "stop"}} for t in (1, 2)]
        calls.append({"messages": [], "reply": ok_code, "reply_ids": [1], "reply_lp": [0.0], "meta": {"ep": f"e{i}", "k": 77, "turn": 1}})
        (d / "samples_r0000.jsonl").write_text("".join(json.dumps(c) + "\n" for c in calls))
    st = RL.score_round(tmp_path, 0)
    rows = [json.loads(x) for x in (tmp_path / "round_0000/samples.jsonl").read_text().splitlines()]
    assert len(rows) == 6 == st["samples"] and st["left_out"] == {"verb not judged": 3} and st["asked"] == 3 and st["ok"] == 1
    first = {r["meta"]["ep"]: r for r in rows if r["meta"]["turn"] == 1}
    assert first["e0"]["adv"] > first["e2"]["adv"] > first["e1"]["adv"] and first["e0"]["adv"] > 0 > first["e1"]["adv"]
    assert first["e0"]["reply_ids"] == [1, 2] and first["e0"]["meta"]["phi_after"] == 0.3 and first["e0"]["ret"] > 1.0
    sc = st["shortcuts"]
    assert sc["hand_verbs_ended_without_a_try"] == pytest.approx(1 / 3, abs=1e-3) and sc["turns_without_code"] == pytest.approx(1 / 3, abs=1e-3) and sc["assisted_share"] == 0.5
    assert st["walks_automatic"] == {"n": 3, "needed_help": 0, "by_the_model": 0} and st["S"] == pytest.approx((1.0 + 0.5 * 0.02 + 0.5 * 0.17) / 6, abs=1e-4)
