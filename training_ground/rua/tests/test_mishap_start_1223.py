"""12-23: a try that begins after a mishap a person would put right (training only, off unless asked: rua/host2/labtask/mishapstart.py and its share, rua/rl_lab/nearstart.py mishap_word)."""
import contextlib
import inspect
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace as NSP

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT)]
from rua.host2 import step_session as SS  # noqa: E402
from rua.host2.labtask import assist as A, asidestart as AS, gate as GT, heldstart as HS, mishapstart as MI, nearstart as HN  # noqa: E402
from rua.isaac import checks as CH  # noqa: E402
from rua.rl_lab import curriculum as CU, loop as L, nearstart as NR  # noqa: E402
from rua.skills import _cap_over as CO, _facts as F, _reward as RW  # noqa: E402

BENCH = 0.90


# ------------------------------------------------------------------------------------------------ pure
def test_the_word():
    assert MI.parse("mishap:12+held") == (True, 12, "held") and MI.parse("mishap") == (True, 0, None) and MI.parse("mishap:7") == (True, 7, None)
    assert not MI.parse("held")[0] and not MI.parse(None)[0] and not MI.parse("mishap:x")[0]


def test_what_lies_there_is_as_far_away_as_in_the_records():
    for (cls, kind), marks in MI.AWAY_MM.items():
        d = [1e3 * MI.away_m(cls, kind, 7 * i) for i in range(1000)]
        assert min(d) >= marks[0] - 1e-6 and max(d) <= marks[-1] + 1e-6 and np.median(d) == pytest.approx(marks[2], abs=3.0)
    assert MI.candidates([(0.1, 0.0), (0.33, 0.0)], (0.0, 0.0, 0.9), 0.3, MI.most_m("uncap", "lies")) == [(0.1, 0.0)] and MI.most_m("place", "lies") == pytest.approx(0.408)      # lab 5, verb 39: 328 mm off
    assert {k for k in MI.AWAY_MM} == {(c, k) for c, ks in MI.KINDS.items() for k in ks if c != "recap"}


def test_no_such_start_where_a_person_could_not_put_it_right():
    """A pour's vessel is open and full; a door half open has a start of its own."""
    assert not {"pour", "door", "valve", "swirl"} & set(MI.CLASSES) and MI.pick_kind("pour", 3) is None


@pytest.mark.parametrize("yaw", [0.0, 0.7, -2.0])
def test_tipped_over_it_lies_along_psi(yaw):
    R0 = MI.rz(yaw)
    R = MI.tipped(R0, 0.4)
    assert np.allclose(R @ [0, 0, 1], [math.cos(0.4), math.sin(0.4), 0.0], atol=1e-9) and np.linalg.det(R) == pytest.approx(1.0) and np.allclose(R @ R.T, np.eye(3))
    lo, hi = MI.bounds(MI.tipped(R0, 0.0), np.zeros(3), R0, [(np.array([0.0, 0.0, 0.06]), R0, np.array([0.03, 0.03, 0.06]))])
    assert hi[0] - lo[0] == pytest.approx(0.12) and hi[2] - lo[2] >= 0.06 - 1e-9


@pytest.mark.parametrize("deg, first", [(0, 90.0), (90, 0.0), (45, -45.0), (-45, 45.0), (170, 80.0), (10, -80.0)])
def test_the_hand_is_asked_about_across_its_length(deg, first):
    b = (math.cos(math.radians(deg)), math.sin(math.radians(deg)))
    t, back = MI.across((0.0, 0.0), b), MI.across(b, (0.0, 0.0))
    assert t[0] == pytest.approx(first, abs=0.2) and all(abs(x) <= 91.0 for x in t) and sorted(t) == sorted(back)
    assert all(abs(((x - deg) % 180.0) - 90.0) <= 20.2 for x in t) and (deg != 0 or set(t) >= {90.0, -90.0})


def test_a_hand_that_does_not_get_there_does_not_count(monkeypatch):
    from rua.host2 import hand_words as HW

    asked = []
    monkeypatch.setattr(F, "closing", lambda sess: NSP(of_hand=lambda p, h: p))
    monkeypatch.setattr(F, "shape_points", lambda sess: {"nip": [0.1, 0.0, -0.03]})
    row = lambda yaw: (yaw, (yaw, 0.0, 0.0), "nip", 0.95, [0.04])  # noqa: E731
    sess = lambda free, why="in_the_way": NSP(bs=NSP(M={"left": np.eye(3)}), ad=NSP(would=lambda bs, h, xyz, R: asked.append((xyz, R)) or {"free": free(R), "why": why}))  # noqa: E731
    turned = lambda R: R[1, 0] > 0.5  # noqa: E731
    assert MI.way_there(sess(turned), "left", [0.5, 0.1, 0.9], [row(0.0), row(60.0)]) and not MI.way_there(sess(lambda R: False), "left", [0.5, 0.1, 0.9], [row(0.0)] * 9)
    assert len(asked) == 2 + MI.WAYS_ASKED and MI.way_there(NSP(ad=NSP(), bs=None), "left", None, [1])                    # a body that cannot say
    assert MI.way_there(sess(lambda R: False, "goal_inside"), "left", [0.5, 0.1, 0.9], [row(0.0)]) and not MI.way_there(sess(lambda R: False, "IK_UNREACHABLE"), "left", [0.5, 0.1, 0.9], [row(0.0)])
    x, R = asked[0]
    assert np.allclose(HW.shift(x, HW.quat(R), [0.1, 0.0, -0.03], 1.0), [0.5, 0.1, 0.95], atol=1e-6)                       # the grip point over the thing, not the palm


def test_free_round_a_lying_thing():
    seg = MI.segment(0.0, 0.0, 0.0, 0.20, 0.04)
    assert seg == ((-0.08, 0.0), (0.08, 0.0)) and MI.to_segment((0.0, 0.1), *seg) == pytest.approx(0.1)
    assert MI.free_of(seg, 0.04, [(0.0, 0.10, 0.05)]) and not MI.free_of(seg, 0.04, [(0.0, 0.08, 0.05)]) and not MI.free_of(seg, 0.04, [(0.13, 0.0, 0.02)])


def test_beside_its_place_and_not_in_it():
    pts = AS.grid((0.0, 0.0), 0.0)
    out = MI.beside_spots(pts, (0.3, 0.0, 0.9), 0.09, 0.05, 0.03, [(0.3, 0.12, 0.03)], lambda x, y, r: 0.9)
    assert out and all(math.dist(q[:2], (0.3, 0.0)) >= 0.05 for q in out) and abs(math.dist(out[0][:2], (0.3, 0.0)) - 0.09) < 0.01
    assert all(math.dist(q[:2], (0.3, 0.12)) >= 0.06 + MI.ROOM_M for q in out) and not MI.beside_spots(pts, (0.3, 0.0, 0.9), 0.09, 0.05, 0.03, [], lambda x, y, r: 0.4)


@pytest.mark.parametrize("on, plan, says", [(True, {}, ""), (False, {"holds": {"ml": 0.0}}, ""), (False, {"holds": {"ml": 5.0}}, "holds 5 mL"), (False, {}, "not known"), (None, {"holds": {}}, "not known"),
                                            (None, {"holds": {"capped": True}}, ""), (None, {"family": "syringe"}, "")])
def test_an_open_vessel_that_holds_something_is_never_laid_down(on, plan, says):
    r = MI.closed(NSP(cap_on=lambda n: on), "b", {"plan": plan})
    assert (r == "") == (says == "") and says in r


# ------------------------------------------------------------------------------------------------ the start itself, on a stand-in with the real geometry and the real pose write
def along(p, q, p0, q0, pr, qr):
    """What assist.goes_along says (it needs the simulator's package): as one piece."""
    from rua.host2.room.carry import R2q

    turn = RW.quat_mat(q) @ RW.quat_mat(q0).T
    return tuple(np.array(p) + turn @ (np.array(pr) - np.array(p0))), tuple(float(c) for c in R2q(turn @ RW.quat_mat(qr)))


class World:
    """A capped bottle (60 mm across, 120 mm high, its point at its foot) and its cap, a pipette in its stand; what is done is written down."""
    SIZE = {"bottle": (0.03, 0.03, 0.12), "bottle_cap": (0.015, 0.015, 0.02), "pipette": (0.015, 0.015, 0.24)}

    def __init__(self, mp, cls, cap=True, hand=None, holds=None, settles=True, moved=(), clear=("left",), gets=("left", "right"), takes=(True,), grips=(1,), bench="bench", clamp=None, rides=(), rights=("left", "right"), from_m=0.03):
        self.did, self.turns, w = [], [], self
        self.at = {"bottle": ([0.35, 0.0, BENCH], (0.0, 0.0, 0.0, 1.0)), "bottle_cap": ([0.35, 0.0, BENCH + 0.12] if cap else [0.30, -0.20, BENCH], (0.0, 0.0, 0.0, 1.0)), "pipette": ([0.30, 0.25, BENCH], (0.0, 0.0, 0.0, 1.0))}
        self.held = {hand: "bottle"} if hand else {}

        class Scene(dict):
            rigid_objects, articulations = {k: 1 for k in w.at}, {}
        up = lambda q: math.degrees(math.acos(max(-1.0, min(1.0, float(RW.quat_mat(q)[2, 2])))))  # noqa: E731
        t = NSP(rest_w=[0.40, 0.10, BENCH], kind="pad")
        self.inner = inner = NSP(env=NSP(scene=Scene(w.at)), scene=NSP(containers={"b1": "bottle"}, target=lambda to, cid: t), env_index=0, dt=0.005, hold=lambda s: None, pose=lambda n: w.at[n], tilt_deg=up,
                                 cap_on=lambda n: cap, docked={"pipette": True}, _dock_joint_off=lambda n: w.did.append(("undocked", n)))
        ad = NSP(name="x", hands=lambda bs: ("left", "right"), holding=lambda bs, h: w.held.get(h), gripped=lambda bs, h: None)
        self.port = NSP(_inner=lambda: inner, body=("bs", None, "S1"), SC=NSP(STATE={"adapter": ad}, env_origin=lambda i: [0.0, 0.0, 0.0], stations=lambda i: {"S1": {"origin_xy": [0.0, 0.0], "facing_yaw": 0.0}}))
        self.sess = NSP(ctx={"container": "b1", "plan": {"to": {"place": "pad"}, **({"holds": holds} if holds else {})}, "pre_pos": {"bottle": [0.35, 0.0, BENCH]}, "place_d0": 0.5, "where0": {"place": "pad"},
                             **({"clamp": clamp} if clamp else {})}, inner=inner, ad=ad, bs="bs", tooluse=NSP(name="pipette", docked0=True), _reward_at=lambda what: w.did.append(what), _turned_in={"old": 1})
        mp.setattr(CH, "_local_corners", lambda i, n: [(sx * a, sy * b, z) for a, b, h in [w.SIZE[n]] for sx in (-1, 1) for sy in (-1, 1) for z in (0.0, h)])
        mp.setattr(CH, "_target_xyz", lambda *a: [0.40, 0.10, BENCH])
        mp.setattr(A, "_god", lambda: (NSP(LIFTS_M=(0.0, 0.004), KICK_V_M_S=0.3, KICK_W_RAD_S=3.0, _write_pose=lambda i, n, p, q: w.at.__setitem__(n, ([float(c) for c in p], tuple(float(c) for c in q)))),
                                       NSP(_holds_off=lambda i, n: []), NSP(_detach=lambda i, n: [], _riders=lambda i, n, p: [("bottle_cap", 0)] * bool(cap) + [(r, 0) for r in rides])))
        mp.setattr(A, "goes_along", along)
        mp.setattr(MI, "speed", lambda i, n: (0.0, 0.0) if settles else (0.2, 1.0))
        mp.setattr(A, "_Hold", lambda port: contextlib.nullcontext())
        mp.setattr(A, "_walk_pose", lambda port: w.did.append("arms in"))
        mp.setattr(A, "ready_pose", lambda port: w.did.append("arms up") or {"arrival": "ready"})
        mp.setattr(A, "hands_hold", lambda port: list(w.held.values()))
        mp.setattr(A, "disturbed", lambda port, snap, held=(): [m for m in moved if m not in held])
        mp.setattr(MI, "_look", lambda x, y, z0, depth: (BENCH, bench) if bench else None)
        mp.setattr(A, "_flat", lambda x, y, z, r, depth: BENCH)
        frame = []

        def in_frame(ask):
            frame.append(1)
            try:
                return ask()
            finally:
                frame.pop()
        self.sess._in_body_frame = in_frame
        mp.setattr(MI, "reached", lambda sess, at: ["left", "right"] if frame else [])                       # as in the simulator: outside the robot's frame nothing is within reach
        mp.setattr(MI, "ways", lambda sess, h, mid, wide, skip, turns=None: w.turns.append(turns) or ([(0.0, (-12.4, 15.0, -0.0), "nip", 0.95, [0.04])] if h in clear else []))
        mp.setattr(MI, "rights", lambda sess, h, rows, base, top, goal, wide, skip: w.asked.append((h, base, top, goal)) or ({"from_m": from_m, "way": rows[0], "tall_m": 0.14} if h in rights and frame else None))
        self.asked = []
        self.port.body = (NSP(to_action=lambda p: [float(c) for c in p]), None, "S1")
        said = iter(takes)
        mp.setattr(MI, "way_there", lambda sess, h, mid, rows: h in gets)
        mp.setattr(CO, "body", lambda sess: NSP(take=1, grips_for=lambda wide, high: grips))
        mp.setattr(CO, "lying", lambda sess, d: None if not frame else w.did.append("asked") or ({"hand": "left"} if (r := next(said, False)) else None if r is None else {"none": ["left"], "room": []}))
        mp.setattr(F, "item", lambda sess, cid: {"tilt": up(w.at["bottle"][1]), "base": w.at["bottle"][0], "top": [float(c) for c in np.asarray(w.at["bottle"][0]) + 0.14 * RW.quat_mat(w.at["bottle"][1])[:, 2]], "where": ("on", "pad:P1", {}), "r": 0.03, "h": 0.12, "cap": {"r": 0.015, "h": 0.02}, "spec": {"base_offset_m": 0.0}})
        mp.setattr(F, "at", lambda sess, p: [float(c) + (0.0 if frame else 80.0) for c in p])

        def set_down(i, n, foot, base):
            w.at[n] = ([foot[0], foot[1], foot[2] + base], (0.0, 0.0, 0.0, 1.0))
            return w.at[n][0], []
        mp.setattr(AS, "set_down", set_down)

        class Go:
            def __init__(self, *a):
                pass

            def act(self, control, **kw):
                w.did.append((control, kw["hand"], kw["shape"]))
                w.held.clear()
        mp.setattr(HS, "Go", Go)
        first, had = dict(self.at), dict(self.held)

        class Before:
            lost = []

            def __init__(self, port, sess):
                self.snap = {}

            def back(self):
                w.did.append("back")
                w.at.update(first)
                w.held.update(had)
                inner.docked["pipette"] = True
        mp.setattr(HS, "Before", Before)
        self.cls = cls

    def begin(self, seed=0):
        return MI.begin(self.port, {"verb_class": self.cls}, f"mishap:{seed}", self.sess)

    def tilt(self, n):
        return self.inner.tilt_deg(self.at[n][1])


def test_a_pick_whose_thing_lies(monkeypatch):
    w = World(monkeypatch, "pick")
    r = w.begin()
    assert r["start"] == "mishap" and r["kind"] == "lies" and r["item"] == "bottle" and r["hands"] == ["left"] and "says" not in r
    assert w.tilt("bottle") == pytest.approx(90.0) and w.held == {} and w.did == ["start"]
    b = RW.item_box(w.inner, "bottle")
    assert float((b[0] - np.abs(b[1]) @ b[2])[2]) == pytest.approx(BENCH, abs=0.002)                          # on the bench, not in it and not over it
    ax = RW.quat_mat(w.at["bottle"][1])[:, 2]                                                                  # the way it lies
    assert w.turns and all(abs(((t[0] - math.degrees(math.atan2(ax[1], ax[0]))) % 180.0) - 90.0) < 0.2 for t in w.turns)
    assert w.sess.ctx["pre_pos"]["bottle"] == w.at["bottle"][0] and w.sess._turned_in == {}                   # what the judge calls lifted is measured from here


def test_its_cap_lies_down_with_it(monkeypatch):
    w = World(monkeypatch, "pick")
    w.begin()
    (p, q), (pc, qc) = w.at["bottle"], w.at["bottle_cap"]
    assert np.allclose(RW.quat_mat(q).T @ (np.array(pc) - p), [0.0, 0.0, 0.12], atol=1e-6) and np.allclose(q, qc)


def test_an_uncap_says_which_place_is_meant_and_the_judge_keeps_it(monkeypatch):
    w = World(monkeypatch, "uncap")
    r = w.begin()
    assert r["start"] == "mishap" and "Before this step b1 stood at pad:P1, upright, the centre of its base at [0.350, 0.000, 0.900]" in r["says"]
    assert w.sess.ctx["where0"] == {"place": "pad"} and w.sess.ctx["pre_pos"]["bottle"] == [0.35, 0.0, BENCH]
    from rua.skills import uncap as U

    assert "where it stood" in " ".join(inspect.getsource(U).split()) and '"where it stood"' in r["says"]


def test_a_place_lies_or_stands_beside_in_no_hand(monkeypatch):
    for seed, kind in ((0, "lies"), (1, "beside")):
        w = World(monkeypatch, "place", hand="right")
        r = w.begin(seed)
        assert r["start"] == "mishap" and r["kind"] == kind and w.held == {} and w.did == ["arms in", ("hand", "right", "open"), "arms up", "start"]
        assert (w.tilt("bottle") < 1.0) == (kind == "beside")
        assert math.dist(w.at["bottle"][0][:2], (0.40, 0.10)) > MI.OFF_M and w.sess.ctx["pre_pos"] == {"bottle": w.at["bottle"][0]}


def test_a_place_only_for_a_hand_that_can_have_it_upright_there(monkeypatch):
    """12-23, lab 5: a vial 32 mm tall, taken as it lay, stood at its place at no turn of the hand: nobody could do such a step with one hand."""
    w = World(monkeypatch, "place", hand="right", clear=("left", "right"), rights=("right",))
    r = w.begin(0)
    assert r["start"] == "mishap" and r["hands"] == ["right"] and [a[0] for a in w.asked] == ["left", "right"] and w.asked[0][3] == [0.40, 0.10, BENCH]
    assert "at its place (140 mm tall with what is on it): the left hand does not stand clear at any height; the right hand stands clear when it holds it 30 mm or more above its base." in r["says"]
    w = World(monkeypatch, "place", hand="right", rights=())
    r = w.begin(0)
    assert r["start"] == "far" and "stands clear with it upright at its place" in r["why_not"] and w.held == {"right": "bottle"}
    w = World(monkeypatch, "place", hand="right", from_m=0.11)                                  # held so high: the hand is asked there too, over the lying thing
    assert w.begin(0)["start"] == "mishap" and len(w.turns) == 3          # left, left up there, right
    w = World(monkeypatch, "place", hand="right", rights=())
    assert w.begin(1)["start"] == "mishap" and not w.asked and "says" not in w.begin(1)          # beside its place: it stands
    w = World(monkeypatch, "pick", rights=())
    assert w.begin(0)["start"] == "mishap" and not w.asked                                        # a pick is done with it in the hand


def test_with_the_line_after_a_fall_the_start_leaves_it_to_the_target_line(monkeypatch):
    """HOST2_FALLEN_SAYS=1: the [target] line of the start has it (skills/_fallen.py), the start adds no sentence of its own."""
    from rua.skills import _fallen as FL

    monkeypatch.setenv(FL.ENV, "1")
    w = World(monkeypatch, "place", hand="right")
    r = w.begin(0)
    assert r["start"] == "mishap" and "says" not in r and "stood_at" not in w.sess.ctx
    w = World(monkeypatch, "uncap")
    assert "stood" in w.begin(0)["says"] and w.sess.ctx["stood_at"][:2] == [0.35, 0.0]
    monkeypatch.setenv(FL.ENV, "0")
    w = World(monkeypatch, "place", hand="right")
    assert "or more above its base." in w.begin(0)["says"]


def test_no_further_spot_when_the_time_is_gone(monkeypatch):
    w = World(monkeypatch, "place", hand="right", clear=())
    assert len(w.begin(0)["tried"]) > 1
    monkeypatch.setattr(MI, "LOOKS_S", 0.0)
    w = World(monkeypatch, "place", hand="right", clear=())
    r = w.begin(0)
    assert r["start"] == "far" and len(r["tried"]) == 1 and "no further spot" in r["why_not"] and w.held == {"right": "bottle"}
    assert World(monkeypatch, "place", hand="right").begin(0)["start"] == "mishap"                 # the first spot is always tried


def test_a_hand_on_its_side_needs_room_under_it(monkeypatch):
    """rights(): the lying thing's own axis brought upright, the hand with it; the lowest grip at which the quick look finds it clear and the whole robot has room."""
    from rua.host2 import hand_words as HW

    monkeypatch.setattr(F, "closing", lambda sess: NSP(of_hand=lambda p, h: p))
    monkeypatch.setattr(F, "shape_points", lambda sess: {"nip": [0.1, 0.0, 0.0]})
    seen = {"low": [], "so": []}

    def low_clear(bs, hand, xy, zs, rows, wide, skip, opens=None):
        seen["low"].append((hand, xy, zs, rows, opens))
        need = lambda R: 0.054 if R[2, 1] > 0 else 0.024                                        # noqa: E731 - the hand's wide side below or above
        return [next((z for z in reversed(zs) if z - 0.9 >= need(R)), None) for _s, _of, R in rows]
    ad = NSP(low_clear=low_clear, stands_so=lambda bs, hand, xyz, R, shape, wide: seen["so"].append(xyz) or {"room": True})
    sess, row = NSP(bs="bs", ad=ad), (0.0, (0.0, 0.0, 0.0), "nip", 0.91, [0.04])
    ask = lambda y, tall: MI.rights(sess, "left", [row], [0.5, 0.0, 0.91], [0.5, y * tall, 0.91], [0.6, 0.2, 0.9], 0.023, ("jar",))  # noqa: E731
    a, b = ask(1.0, 0.078), ask(-1.0, 0.078)
    assert sorted((a["from_m"], b["from_m"])) == [pytest.approx(0.026, abs=0.003), pytest.approx(0.056, abs=0.003)] and a["tall_m"] == 0.078
    assert sorted(ask(y, 0.032) is None for y in (1.0, -1.0)) == [True, True] or not ask(1.0, 0.032) or not ask(-1.0, 0.032)
    hand, xy, zs, rows, opens = seen["low"][0]
    assert xy == [0.6, 0.2] and max(zs) <= 0.9 + 0.078 - MI.END_M + 1e-9 and opens == {"nip": 0.023}
    for _s, _of, R in rows:                                                                       # the way its axis ran in the hand's frame is up now
        assert np.allclose(R @ np.array([0.0, 1.0, 0.0]), [0.0, 0.0, 1.0], atol=1e-6)
    ad.stands_so = lambda *a: {"room": False}
    assert ask(1.0, 0.078) is None and MI.rights(sess, "left", [], [0.5, 0, 0.91], [0.5, 0.1, 0.91], [0.6, 0.2, 0.9], 0.02, ()) is None


def test_a_cap_on_its_side_turned_until_a_hand_has_it(monkeypatch):
    for takes in ((True,), (False, False, True)):
        w = World(monkeypatch, "recap", cap=False, takes=takes)
        r = w.begin(1)
        assert r["start"] == "mishap" and r["item"] == "bottle_cap" and w.tilt("bottle_cap") == pytest.approx(90.0, abs=0.1) and w.at["bottle"][0] == [0.35, 0.0, BENCH] and "says" not in r
        assert w.did.count("asked") == len(takes) and len(r.get("tried", ())) == len(takes) - 1


def test_a_tool_out_of_its_stand(monkeypatch):
    w = World(monkeypatch, "pipette")
    r = w.begin()
    assert r["start"] == "mishap" and r["item"] == "pipette" and w.did[0] == ("undocked", "pipette") and not w.inner.docked["pipette"] and w.sess.tooluse.docked0 is False and w.tilt("pipette") == pytest.approx(90.0)


@pytest.mark.parametrize("cls, kw, why", [
    ("pick", dict(cap=False, holds={"ml": 5.0}), "holds 5 mL"), ("pick", dict(cap=False), "not known"), ("pick", dict(hand="left"), "in 1 hands"), ("place", dict(), "in 0 hands"), ("uncap", dict(clamp={"clamp": "c"}), "clamp"),
    ("pick", dict(rides=("stir_bar",)), "carries"), ("pick", dict(bench=None), "no free spot"), ("recap", dict(), "not off"), ("recap", dict(cap=False, grips=()), "no grip of this body"), ("uncap", dict(cap=False, holds={"ml": 0.0}), "not closed"), ("pour", dict(), "no such start")])
def test_refused_with_nothing_touched(monkeypatch, cls, kw, why):
    w = World(monkeypatch, cls, **kw)
    at = {k: (list(p), q) for k, (p, q) in w.at.items()}
    r = w.begin()
    assert r["start"] == "far" and why in r["why_not"] and w.did == [] and {k: (list(p), q) for k, (p, q) in w.at.items()} == at


@pytest.mark.parametrize("cls, kw, why", [
    ("pick", dict(settles=False), "come to rest"), ("pick", dict(moved=("flask",)), "moved"), ("pick", dict(clear=()), "no empty hand stands clear"), ("pick", dict(gets=("right",)), "and gets there"), ("pipette", dict(clear=()), "no empty hand"),
    ("recap", dict(cap=False, takes=(False,) * 6), "no hand takes it from its side")])
def test_what_no_hand_could_put_right_goes_back(monkeypatch, cls, kw, why):
    w = World(monkeypatch, cls, **kw)
    r = w.begin()
    assert r["start"] == "far" and why in r["why_not"] and w.did[-1] == "start" and "back" in w.did
    assert w.at["bottle"][0] == [0.35, 0.0, BENCH] and w.tilt("bottle_cap") == 0.0 and w.inner.docked["pipette"] and w.sess.tooluse.docked0 is True


def test_a_failure_inside_costs_no_verb(monkeypatch):
    w = World(monkeypatch, "pick")
    monkeypatch.setattr(MI, "lies_there", lambda *a: 1 / 0)
    r = w.begin()
    assert r["start"] == "far" and "ZeroDivisionError" in r["why_not"] and w.did[-2:] == ["back", "start"]


def test_never_put_into_a_hand():
    """The hands are only ever opened; no grip, no joint of a hand."""
    src = inspect.getsource(MI)
    assert src.count("HS.Go(") == 1 and 'shape="open"' in src and not any(x in src for x in ("_joint_on", "grip_on", "_attach", '"close"'))


def test_what_cannot_be_made_begins_as_it_would_have(monkeypatch):
    monkeypatch.setattr(MI, "begin", lambda port, row, level, sess: {"start": "far", "kind": "lies", "why_not": "no spot", "s": 0.1})
    monkeypatch.setattr(HS, "begin", lambda port, row, sess: {"start": "held"})
    assert HN.begin(None, {"verb_class": "recap"}, "mishap:3+held", None) == {"start": "held", "mishap": {"kind": "lies", "why_not": "no spot", "s": 0.1}}
    assert HN.begin(None, {"verb_class": "recap"}, "mishap:3", None)["start"] == "far"
    monkeypatch.setattr(MI, "begin", lambda port, row, level, sess: {"start": "mishap"})
    assert HN.begin(None, {"verb_class": "recap"}, "mishap:3+held", None) == {"start": "mishap"}


# ------------------------------------------------------------------------------------------------ driver and learner
def gate(tmp, shares):
    (tmp / "gate").mkdir(exist_ok=True)
    G = GT.Gate(tmp / "gate", tmp / "a")
    G.save(round=3)
    (tmp / "gate" / "near.json").write_text(json.dumps({"rounds": {"3": shares}}))
    return lambda c, t="T": [G.near(t)({"k": k, "verb_class": c, "instruction": "x"}) for k in range(400)]


def test_the_draw_beside_the_stages(tmp_path):
    old = gate(tmp_path, {"recap": {"held": 0.4}, "pick": {"near2": 0.3}})
    was = {c: old(c) for c in ("recap", "pick", "place")}
    ask = gate(tmp_path, {"recap": {"held": 0.4, "mishap": 0.25}, "pick": {"near2": 0.3}, "place": {"mishap": 0.25}})
    now = {c: ask(c) for c in was}
    assert now["pick"] == was["pick"]                                                                         # another class: the same draw as before
    hit = [str(x).startswith("mishap") for x in now["recap"]]
    assert 0.17 < sum(hit) / 400 < 0.33 and all(n == o for n, o, h in zip(now["recap"], was["recap"], hit) if not h)      # what is not drawn for it begins as it did
    assert all(MI.parse(n) and MI.parse(n)[0] and MI.parse(n)[2] == o for n, o, h in zip(now["recap"], was["recap"], hit) if h)      # ... and carries the stage it falls back to
    assert {MI.parse(x)[2] for x in now["place"] if x} == {None} and len({MI.parse(x)[1] for x in now["place"] if x}) > 50 and ask("place") == now["place"]


def test_the_share_and_who_may_have_it():
    assert set(NR.MISHAPS) == set(MI.CLASSES) and "mishapstart import" not in inspect.getsource(NR)      # the driver's side has no numpy
    assert NR.mishap_word("pick=0.1,place=0.2") == {"pick": 0.1, "place": 0.2} and NR.mishap_word(None) == {} and NR.mishap_word("pick=0") == {} and set(NR.mishap_word(0.1)) == set(MI.CLASSES)
    for bad in ("pour=0.1", "door=0.1", "pick=2"):
        with pytest.raises(ValueError):
            NR.mishap_word(bad)


def test_without_it_the_plan_has_the_same_bytes(tmp_path):
    for d, kw in (("a", {}), ("b", {"mishap": None}), ("c", {"mishap": {}})):
        (tmp_path / d).mkdir()
        NR.plan(tmp_path / d, 0, "recap=1.0,pick=0.2", "held", None, **kw)
    a, b, c = ((tmp_path / d / "gate" / "near.json").read_bytes() for d in "abc")
    assert a == b == c and b"mishap" not in a


def test_with_it_the_stages_stay_and_no_rule_moves_it(tmp_path):
    a = NR.plan(tmp_path / "a", 0, "recap=1.0", "held") if (tmp_path / "a").mkdir() is None else None
    b = NR.plan(tmp_path / "b", 0, "recap=1.0", "held", None, {"recap": 0.05, "pick": 0.1}) if (tmp_path / "b").mkdir() is None else None
    assert {c: {k: x for k, x in v.items() if k != "mishap"} for c, v in b["rounds"]["0"].items() if set(v) - {"mishap"}} == a["rounds"]["0"]
    assert b["rounds"]["0"]["recap"]["mishap"] == 0.05 and b["rounds"]["0"]["pick"] == {"mishap": 0.1} and "after a mishap" in NR.line(b, 0) and "mishap" not in NR.line(a, 0)
    assert NR.plan(tmp_path / "b", 1, "recap=1.0", "held", None, {"recap": 0.05})["rounds"]["1"]["recap"]["mishap"] == 0.05


def test_the_loop_passes_it_on_and_off_means_off(tmp_path):
    cls = next(c for c in vars(L).values() if isinstance(c, type) and hasattr(c, "near") and c.__module__ == L.__name__)
    me = NSP(run=tmp_path, a=NSP(near_share=None, near_stage=None, near_classes=None, mishap_share=None), s={"rows": {}}, log=lambda *_: None)
    cls.near(me, 0)
    assert not (tmp_path / "gate").exists()
    me.a.mishap_share = {"pick": 0.1}
    cls.near(me, 0)
    assert me.s["rows"]["0"]["near"] == {"pick": {"mishap": 0.1}} and "mishap_share" in L.CONTROL


def test_no_more_of_the_class_is_asked_for_it(tmp_path):
    (tmp_path / "gate").mkdir()
    (tmp_path / "gate" / "near.json").write_text(json.dumps({"rounds": {"3": {"pick": {"mishap": 0.5}, "pour": {"held": 1.0}}}}))
    assert CU.near_floors(tmp_path, 3) == {"pour": CU.NEAR_FLOOR}


def test_a_place_that_begins_so_is_asked_though_no_hand_has_its_thing():
    src = inspect.getsource(SS.StepSession)
    assert src.count('self.start.get("start") != "mishap" and self.start.get("start") != "aside" and begins_lost(') == 1


def test_the_thing_itself_is_no_obstacle_to_the_hand_that_holds_it(monkeypatch):
    """12-24, lab 1: a lying bottle beside its place was what the hand "had no room for" upright at it."""
    from rua.skills import _fallen as FL

    names = ["bottle", "bottle_cap", "vial", "bench"]
    room = NSP(near=lambda *a: np.arange(4), name=lambda k: "/World/" + names[int(k)])
    ses = NSP(_finder=NSP(_room=lambda: room, name=lambda path: path.split("/")[-1]))
    with MI.without(ses, ("bottle", "bottle_cap")):
        assert list(room.near()) == [2, 3]
        with pytest.raises(ZeroDivisionError):                                                             # whatever happens, the room is whole again
            with MI.without(ses, ("vial",)):
                assert list(room.near()) == [3]
                1 / 0
        assert list(room.near()) == [2, 3]
    assert list(room.near()) == [0, 1, 2, 3]
    with MI.without(NSP(), ("bottle",)):                                                                   # a body without that look
        pass
    asked = []
    ad = NSP(stands_so=lambda *a: asked.append([int(k) for k in room.near()]) or {"room": True})
    sess = NSP(ad=ad, bs=ses)
    for on in ("0", "1"):
        monkeypatch.setenv(FL.ENV, on)
        assert MI._has_room(sess, "left", [0, 0, 0], np.eye(3), "nip", 0.03, ("bottle", "bottle_cap"))
    assert asked == [[0, 1, 2, 3], [2, 3]]


def test_a_turn_further_round_is_asked_when_the_lowest_ones_have_no_room(monkeypatch):
    from rua.skills import _fallen as FL

    monkeypatch.setattr(F, "closing", lambda sess: NSP(of_hand=lambda p, h: p))
    monkeypatch.setattr(F, "shape_points", lambda sess: {"nip": [0.1, 0.0, 0.0]})
    yaw = lambda R: math.degrees(math.atan2(np.asarray(R)[1, 0], np.asarray(R)[0, 0]))                     # noqa: E731
    low_clear = lambda bs, hand, xy, zs, rows, wide, skip, opens=None: [0.95 if abs(yaw(R)) < 45 else 0.98 for _s, _of, R in rows]   # noqa: E731
    n = []
    ad = NSP(low_clear=low_clear, stands_so=lambda bs, hand, xyz, R, shape, wide: n.append(yaw(R)) or {"room": abs(yaw(R)) > 60})
    sess, row = NSP(bs=NSP(), ad=ad), (0.0, (0.0, 0.0, 0.0), "nip", 0.91, [0.04])
    ask = lambda: MI.rights(sess, "left", [row], [0.5, 0.0, 0.91], [0.5, 0.1, 0.91], [0.6, 0.2, 0.9], 0.023, ("jar",))   # noqa: E731
    monkeypatch.setenv(FL.ENV, "0")
    assert ask() is None and len(n) == MI.ENDS_ASKED
    monkeypatch.setenv(FL.ENV, "1")
    n.clear()
    x = ask()
    assert x and x["from_m"] == pytest.approx(0.08, abs=1e-3) and len(n) <= MI.MORE_ASKED + 1
