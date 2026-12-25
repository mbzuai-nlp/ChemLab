"""HOST2_CAP_PAIR: the recap of a small vial may begin with the other hand already on its glass (rua/host2/labtask/heldpair.py), and has 120 robot calls (rua/api.py);
0 = as before, and an exam never begins so.  No simulator: the hands of a made-up room carry what they closed on."""
import json
import math
import types

import numpy as np
import pytest

from rua import api
from rua.bodies.unitree_g1d_dex3 import kin as KM
from rua.bodies.unitree_g1d_dex3 import nearstart as BODY
from rua.bodies.unitree_g1d_dex3 import spec as S
from rua.host2.labtask import gate as GT
from rua.host2.labtask import heldpair as HQ
from rua.host2.labtask import heldstart as HS
from rua.skills import _facts as F

NS = types.SimpleNamespace
K = KM.Kin()
TURN = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])         # the robot faces the building's y


def ses(origin=(7.6, 12.7, 0.1)):
    return NS(K=K, qdict=lambda q=None: {n: 0.0 for n in K.joints}, palm={s: f"{s}_hand_palm_link" for s in ("left", "right")}, M={s: np.array(S.PALM_IN_HAND[s]) for s in ("left", "right")},
              grasp_local=np.array([S.GRASP_X_M, 0.0, 0.0]), RA=TURN, oA=np.array(origin), root_R=np.eye(3), root_p=np.array(origin), q=np.zeros(2), tgt=np.zeros(2), shape={})


# ------------------------------------------------------------------------------------------------ the calls a recap has
@pytest.mark.parametrize("on,strokes,cap,calls", [
    ("0", 6, 0.0205, 108), ("1", 6, 0.0205, 120), ("2", 6, 0.0118, 120), ("1", 6, 0.0118, 120),      # 360 deg of thread: the vials
    ("1", 9, 0.0205, 132),                                  # a 15 ml tube's 540 deg have more already: never less than before
    ("1", 8, 0.058, 124), ("1", 6, None, 108), ("1", None, None, 60), ("0", None, None, 60), ("1", 6, 0.025, 108)])
def test_only_a_recap_of_a_small_cap_has_120_calls(monkeypatch, on, strokes, cap, calls):
    monkeypatch.setenv("HOST2_CAP_PAIR", on)
    assert api.episode_caps(strokes, cap) == (calls, 900.0 + 20.0 * (strokes or 0))


@pytest.mark.parametrize("cls,on,calls", [("recap", "1", 120), ("recap", "0", 108), ("uncap", "1", 108)])
def test_the_session_and_the_text_have_the_same_number(monkeypatch, cls, on, calls):
    """One place: the session's cap is what episode_caps gave; "in the step" and "robot calls left" are read from the session's state."""
    from rua.host2 import step_session as SS
    from rua.skills import _in_hand
    from rua.skills.uncap import scene as SC

    monkeypatch.setenv("HOST2_CAP_PAIR", on)
    monkeypatch.setattr(SC, "outcome_count", lambda *a: {"cap_needed_deg": 360.0})
    monkeypatch.setattr(SC, "thread_count", lambda *a: 0)
    monkeypatch.setattr(SC, "cap_width_m", lambda *a: 0.0205)
    monkeypatch.setattr(SC.CH, "scene_name", lambda inner, c: c)
    monkeypatch.setattr(SC.CH, "snapshot", lambda *a, **k: {})
    monkeypatch.setattr(_in_hand, "watch", lambda *a: None)
    monkeypatch.setattr(_in_hand, "where_now", lambda *a: ("p", "p", None))
    sess, ctx = NS(inner=NS(P=lambda k: None), max_prims=60, wall_s=900.0, _clamp_auto=lambda *a: None), {}
    SC._begin(cls, sess, ctx, "v", None, None, ["v"])
    assert ctx.get("turns_as") == ("recap_small" if cls == "recap" else None)
    assert sess.max_prims == calls and sess.wall_s == 1020.0
    s = SS.StepSession.__new__(SS.StepSession)
    s.info, s.model, s.manual, s.turns, s.prims_per_snippet, s.short, s.eyes, s.tells = {"caps": {"max_primitives": 60}}, NS(), "m", 20, 12, False, None, False
    s.box, s.start = NS(table={}), {"state": {"remaining_steps": sess.max_prims}}
    assert f", {calls} in the step" in s.system() and "60 in the step" not in s.system()
    assert f"{calls} robot calls left" in SS.state_line({"hands": {}, "remaining_steps": sess.max_prims})


@pytest.mark.parametrize("cls,own,on,calls", [("pipette", 68, "1", 98), ("scrape", 92, "1", 122), ("place", 60, "1", 80), ("pick", 60, "1", 60), ("recap", 120, "1", 120), ("pipette", 68, "0", 68)])
def test_the_long_kinds_have_more_calls_behind_a_switch_of_their_own(monkeypatch, cls, own, on, calls):
    from rua import skills as SK

    monkeypatch.setenv("HOST2_VERB_CALLS", on)
    pack = NS(begin=lambda sess, *a: setattr(sess, "max_prims", own))               # (what the pack gave: its strokes, its thread)
    for m in (pack, None):                                                          # a pack without a set-up of its own too
        monkeypatch.setattr(SK, "load", lambda name, what: m)
        sess = NS(max_prims=60)
        SK.begin(cls, sess, {}, None, None, None, [])
        assert sess.max_prims == (calls if m else 60 + calls - own)


def test_small_caps_may_have_turns_of_their_own(monkeypatch):
    from rua.host2 import step_session as SS

    monkeypatch.setenv("RUA_TURNS", "12,recap=20,recap_small=30")
    assert [SS.turn_budget(None, NS(), "recap", k) for k in ("recap_small", None)] == [30, 20] and SS.turn_budget(None, NS(), "pick", None) == 12
    monkeypatch.setenv("RUA_TURNS", "12,recap=20")                                  # not named: as every recap
    assert SS.turn_budget(None, NS(), "recap", "recap_small") == 20


# ------------------------------------------------------------------------------------------------ where the hands go
def level_of(side, d):                                      # the fingertips' own table, measured on the meshes: opening -> their middle in the hand's axes, pitch
    c, p = {0.0118: ((0.0840, -0.0275, -0.0751), 20.2), 0.0209: ((0.0853, -0.0274, -0.0727), 21.8)}[d]
    return np.array([c[0], c[1] if side == "left" else -c[1], c[2]]), p


@pytest.mark.parametrize("side,yaw,al,d,back", [("right", 51.0, 0.0, 0.0118, 0.0), ("right", -20.0, 0.0, 0.0118, 0.0), ("left", -90.0, -165.0, 0.0209, 0.09)])
def test_the_hands_stand_where_they_stood_by_hand(side, yaw, al, d, back):
    b, at = ses(), np.array([0.45, -0.14, 1.19])
    R, p = BODY.nip_at(b, side, TURN @ at + b.oA, yaw, al, d, back)
    r = lambda v: np.radians(v)
    Rx = lambda a: np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    Ry = lambda a: np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    c, pitch = level_of(side, d)
    Rh = BODY.rz(r(yaw)) @ Rx(r(al)) @ Ry(r(pitch))
    want = at - Rh @ c - Rh[:, 0] * back + Rh @ np.array(S.PALM_IN_HAND[side]) @ b.grasp_local
    assert np.linalg.norm(TURN.T @ (p - b.oA) - want) < 0.0006
    assert math.degrees(math.acos(min(1.0, (np.trace(Rh.T @ TURN.T @ R) - 1) / 2))) < 0.5
    assert [BODY.nip_open(w) for w in (0.0395, -0.002, 0.2)] == [0.6989, -1.0, 1.0]


# ------------------------------------------------------------------------------------------------ a made-up room
class Room:
    """Hands that go where they are sent; a closed hand carries the vial or the cap it closed on.  fail(control, args) -> an outcome instead."""

    def __init__(self, vial=(0.62, 0.05, 0.945), fail=None):
        self.b, self.fail, self.asked = ses(), fail or (lambda c, a: None), []
        w = lambda p: TURN @ np.array(p, float) + self.b.oA
        self.p = {"v": w(vial), "v_cap": w(np.array(vial) + [0.0, -0.05, 0.0])}
        self.R = {"v": np.eye(3), "v_cap": np.eye(3)}
        self.hand = {s: (TURN, w([0.3, y, 1.1])) for s, y in (("left", 0.2), ("right", -0.2))}
        self.wide, self.has = {"left": 0.04, "right": 0.04}, {"left": None, "right": None}
        self.count, self.room_deg = 0.0, 80.0

    def tip(self, s, d=0.0118):
        R, p = self.hand[s]
        c, _p = level_of(s, d)
        return p - R @ np.array(S.PALM_IN_HAND[s]) @ self.b.grasp_local + R @ c

    def carry(self, s, R1, p1):
        R0, p0 = self.hand[s]
        n = self.has[s]
        for k in ((n, "v_cap") if n == "v" and self.on() else (n,)) if n else ():
            self.p[k], self.R[k] = R1 @ R0.T @ (self.p[k] - p0) + p1, R1 @ R0.T @ self.R[k]
        self.hand[s] = (R1, p1)

    def on(self):
        return False

    def act(self, a):
        self.asked.append(a)
        c, bad = a["control"], self.fail(a["control"], a)
        if bad is not None:
            return bad
        if c == "move":
            s = a["hand"]
            R1 = TURN @ KM.quat_to_mat(np.array(a["quat_xyzw"])) if a.get("quat_xyzw") else self.hand[s][0]
            self.carry(s, R1, TURN @ np.array(a["xyz"]) + self.b.oA)
        elif c == "turn":
            s, c0 = a["hand"], TURN @ np.array(a["center"]) + self.b.oA
            D = BODY.KM.rot_axis(TURN @ np.array(a["axis"], float), math.radians(a["angle_deg"]))
            R0, p0 = self.hand[s]
            self.carry(s, D @ R0, D @ (p0 - c0) + c0)
        elif c == "hand":
            s = a["hand"]
            wide = 0.0465 * (a["value"] + 1) / 2
            t = min((np.linalg.norm(self.tip(s) - (self.p[k] + self.R[k][:, 2] * h)), k) for k, h in (("v_cap", 0.005), ("v", 0.052), ("v", 0.030)))
            thick = {"v": 0.0228, "v_cap": 0.0205}[t[1]]
            self.has[s] = t[1] if t[0] < 0.015 and wide < thick else None
            self.wide[s] = max(wide, thick - 0.001) if self.has[s] else wide
            return {"status": "stopped" if self.has[s] else "reached", "measured_opening_m": self.wide[s]}
        return {"status": "reached"}


def staged(monkeypatch, room, on="1", kind="vial", cap_r=0.01025, held=(None, None), body=None):
    """heldstart.begin on that room."""
    from rua.host2 import cap_thread as CT

    monkeypatch.setattr(HQ, "ON", on)
    b = room.b
    env = lambda p: np.array(p, float)
    quat = lambda R: KM.mat_to_quat(R)
    seat = lambda: ([room.p["v"] + room.R["v"][:, 2] * 0.067], [quat(room.R["v"])])
    thread = NS(twist=NS(clone=lambda: 0.0), on=NS(clone=lambda: 0.0), seat_pose_w=seat, cfg=NS(thread_start_m=0.005))
    inner = NS(P=lambda k: thread if k == "v/ScrewCap" else None, pose=lambda n: (env(room.p[n]), quat(room.R[n])), env_index=0, tilt_deg=lambda q: 0.0,
               scene=NS(containers={"vial_x": "v"}, assets={"v": "a"}))
    adapter = NS(name="unitree_g1d_dex3", v_default=0.06, spec=NS(base_v_range_m=(0.02, 1.0)), holding=lambda bs, s: held[0] or room.has[s], gripped=lambda bs, s: room.has[s],
                 frame_from_front=lambda ox, oy, u, v, yaw, d: (ox + u, oy - v - 0.4), validate_action=lambda a: a, observe=lambda bs: {"hands": {s: {"opening_m": room.wide[s], "xyz": TURN.T @ (room.hand[s][1] - b.oA), "quat_xyzw": quat(TURN.T @ room.hand[s][0])} for s in room.wide}})
    b.K_ = K
    port = NS(body=(b, None, "pads"), _inner=lambda: inner, SC=NS(STATE={"adapter": adapter}, env_origin=lambda i: (0.0, 0.0, 0.0), stations=lambda i: {"pads": {"origin_xy": [7.6, 13.05], "facing_yaw": math.pi / 2, "direction_xy": [1.0, 0.0]}}))
    sess = NS(_act_main=room.act, ctx={}, _cap_count=lambda: {"cap_gripped": True, "cap_count_deg": room.count})
    d = lambda *_a: {"n": "v", "cap": {"on": False, "r": cap_r, "axis": np.array([0, 0, 1.0])}, "spec": {"kind": kind, "cap_seat_m": [0, 0, 0.067]}, "r": 0.0114, "tilt": 0.0, "where": ("hood", "hood_pad:P1", {}), "base": room.p["v"].copy()}
    monkeypatch.setattr(F, "item", d)
    keep = {}

    class Was:
        snap = None

        def __init__(self, *_a):
            keep.update(p={k: v.copy() for k, v in room.p.items()}, hand=dict(room.hand))

        def back(self):
            room.p, room.hand, room.has = {k: v.copy() for k, v in keep["p"].items()}, dict(keep["hand"]), {"left": None, "right": None}
            room.R = {"v": np.eye(3), "v_cap": np.eye(3)}
            keep["back"] = keep.get("back", 0) + 1
    monkeypatch.setattr(HS, "Before", Was)
    monkeypatch.setattr(HQ.A, "disturbed", lambda *a: keep.get("gone", []))
    monkeypatch.setattr(HQ.NS, "_pose", lambda inner, n: [*room.p[n], *quat(room.R[n])])
    side = body or NS(KM=KM, CAP_PAIR=BODY.CAP_PAIR, nip_open=BODY.nip_open, nip_at=BODY.nip_at, level_dir=BODY.level_dir, nip_clear=lambda *a, **k: "", wound=lambda *a: room.room_deg, frame_of=BODY.frame_of)
    monkeypatch.setattr(HQ.NS, "body_side", lambda name: side)
    from rua.host2.labtask import heldpour as HP

    def wheels(go, root):
        room.b.oA = room.b.oA + (root[2] - room.b.root_p)
        room.b.root_p = root[2]
        keep["wheels"] = root[0]
        return keep.get("hit", [])
    monkeypatch.setattr(HP, "wheels", wheels)
    monkeypatch.setattr(CT, "limit_m", lambda *a: 0.007)
    b.J, b.SM = {}, None
    return (lambda: HS.begin(port, {"verb_class": "recap", "item": "vial_x"}, sess)), sess, keep


@pytest.mark.parametrize("where", [(0.62, 0.05, 0.945), (0.55, -0.30, 0.90)])
def test_the_vial_in_one_hand_the_cap_of_the_other_on_the_start_of_its_thread(monkeypatch, where):
    room = Room(where)
    start, sess, keep = staged(monkeypatch, room)
    stood = room.p["v"].copy()
    r = start()
    assert r["start"] == "held" and r["hands"] == ["left", "right"], r.get("why_not")
    assert room.has == {"left": "v", "right": "v_cap"}
    foot = TURN.T @ (room.p["v"] - room.b.oA)
    assert np.linalg.norm(foot - [0.45, -0.14, 1.112]) < 0.004                      # before the chest, wherever it stood
    d = room.p["v_cap"] - room.p["v"]
    assert abs(d[2] - 0.0715) < 0.0013 and np.linalg.norm(d[:2]) < 0.0008 and 3.5 <= r["over_mm"] <= 6.5 and r["beside_mm"] <= 1.0
    yaw = [a for a in room.asked if a["control"] == "turn"][-1]
    assert yaw["angle_deg"] == 66.0 and r["turn_room_deg"] == 80
    assert sess.ctx["stood"]["where"][1] == "hood_pad:P1" and np.allclose(sess.ctx["stood"]["base"], stood) and "back" not in keep
    assert len(room.asked) < 40


def test_a_cap_on_the_bench_under_the_vials_pad_is_taken_along_the_step(monkeypatch):
    """a second live start: the cap 45 mm lower and 120 mm nearer than the vial's pad: with the fingers toward the pad they met it."""
    room = Room()
    start, _s, _k = staged(monkeypatch, room)
    room.p["v_cap"] = room.p["v"] + TURN @ np.array([-0.12, 0.0, -0.045])
    asked, to = [], HQ.Pair.to
    monkeypatch.setattr(HQ.Pair, "to", lambda self, side, point, yaw, *a, **k: (asked.append((side, yaw, float(np.linalg.norm(point - self.cap()[0])))), to(self, side, point, yaw, *a, **k))[1])
    r = start()
    assert r["start"] == "held", r.get("why_not")
    down = [y for s, y, d in asked if s == "right" and abs(d - 0.0074) < 0.0005]
    assert down and abs(down[0]) >= 60.0


def test_a_cap_between_two_pads_is_seen_before_anything_moves(monkeypatch):
    """06:58 live: every turn of the hand at that cap met a pad, 93 s for a start that could not be made."""
    room = Room()
    body = NS(KM=KM, CAP_PAIR=BODY.CAP_PAIR, nip_open=BODY.nip_open, nip_at=BODY.nip_at, level_dir=BODY.level_dir, frame_of=BODY.frame_of, wound=lambda *a: 80.0,
              nip_clear=lambda b, s, R, p, w, at=(), root=None: "a finger 10 mm inside pad_hood_pad_P1" if at == ("v_cap",) else "")
    start, _s, _k = staged(monkeypatch, room, body=body)
    r = start()
    assert r["start"] == "far" and "at the cap a finger 10 mm inside pad_hood_pad_P1" in r["why_not"] and not room.asked


@pytest.mark.parametrize("what", ["cap stays", "glass slips", "no wind", "knocked", "counted", "arm at its end", "leans"])
def test_what_does_not_hold_is_put_back_and_begins_far(monkeypatch, what):
    n = {"k": 0}

    def fail(c, a):
        if what == "no wind" and c == "turn" and a["angle_deg"] == 66.0:
            return {"status": "refused", "reason": "IK_UNREACHABLE"}
        if what == "glass slips" and c == "hand" and a["hand"] == "left" and a["value"] < 0:
            return {"status": "stopped", "measured_opening_m": 0.004}
        if what == "cap stays" and c == "hand" and a["hand"] == "right" and abs(a["value"] + 0.2688) < 0.01:
            return {"status": "reached", "measured_opening_m": 0.017}
        return None
    room = Room(fail=fail)
    start, sess, keep = staged(monkeypatch, room)
    p = {k: v.copy() for k, v in room.p.items()}
    if what == "knocked":
        keep["gone"] = ["bottle"]
    if what == "counted":
        room.count = 12.0
    if what == "arm at its end":
        room.room_deg = 20.0
    if what == "leans":
        level = HQ.Pair.level
        monkeypatch.setattr(HQ.Pair, "level", lambda self, side, up, tol=2.0: (level(self, side, up, tol), room.R.update(v=KM.rot_axis(np.array([1.0, 0, 0]), math.radians(8.0))))[0])
    r = start()
    assert r["start"] == "far" and r["asked"] == "held" and r["why_not"], r
    assert keep["back"] >= 1 and "stood" not in sess.ctx and all(np.allclose(room.p[k], p[k]) for k in p) and n["k"] == 0


def test_off_and_for_every_other_cap_nothing_changes(monkeypatch):
    went = []
    monkeypatch.setattr(HS, "_wanted", lambda *a: went.append(1) or {"why_not": "the way it was"})
    for kw in ({"on": "0"}, {"kind": "tube"}, {"kind": "bottle", "cap_r": 0.029}, {"cap_r": 0.0125}, {"body": NS(KM=KM)}, {"cap_r": 0.0059}):          # (a 2 ml vial: not in the table)
        room = Room()
        start, _s, keep = staged(monkeypatch, room, **kw)
        room.b.K = K
        assert start()["why_not"] == "the way it was" and not room.asked and not keep, kw
    assert len(went) == 6


def test_a_hand_that_is_not_empty_begins_far(monkeypatch):
    room = Room()
    start, _s, _k = staged(monkeypatch, room, held=("bottle", None))
    assert start()["why_not"] == "the hands are not empty" and not room.asked


def test_a_row_not_shown_by_hand_is_for_trials_only():
    b = NS(CAP_PAIR=({"id": "a", "width": (0.008, 0.014)}, {"id": "b", "width": (0.015, 0.025), "shown": True}))
    got = lambda w, on: (HQ.row_for(b, w, on) or {}).get("id")
    assert [got(0.0118, "1"), got(0.0118, "2"), got(0.0205, "1"), got(0.0205, "0"), got(0.058, "2")] == [None, "a", "b", None, None]


def test_the_other_robot_has_no_such_start():
    from rua.bodies.unitree_h2plus import nearstart as H2
    assert HQ.row_for(H2, 0.0205, "2") is None


# ------------------------------------------------------------------------------------------------ the facts, and exams
def test_the_facts_name_the_place_only_for_such_a_start(monkeypatch):
    d = {"n": "v", "p": np.zeros(3), "axis": np.array([0, 0, 1.0]), "top": np.zeros(3), "base": np.zeros(3), "where": ("x", "in the hand", {}), "tilt": 0.0,
         "cap": {"on": False, "lo": np.zeros(3), "hi": np.zeros(3), "c": np.zeros(3), "p": np.zeros(3), "axis": np.array([0, 0, 1.0]), "r": 0.01, "h": 0.01}}
    monkeypatch.setattr(F, "_of_step", lambda *a: "vial_x")
    monkeypatch.setattr(F, "item", lambda *a: d)
    monkeypatch.setattr(F, "at", lambda s, p: [round(float(x), 3) for x in p])
    for f in ("item_line", "cap_line", "_cap_where"):
        monkeypatch.setattr(F, f, lambda *a: "")
    monkeypatch.setattr(F, "safe", lambda *a, **k: None)
    monkeypatch.setattr(F, "once", lambda *a, **k: None)
    sess = NS(inner=NS(P=lambda k: None))
    plain = F.cap(sess, {}, "recap")
    said = F.cap(sess, {"stood": {"where": ("hood", "hood_pad:P1", {}), "base": [0.58, -0.16, 0.945]}}, "recap")
    assert [x for x in said if x not in plain] == ["vial_x stood at hood_pad:P1 before it was taken up, the centre of its base at [0.58, -0.16, 0.945]: 'where it stood' means this place."]


def test_an_exam_begins_every_verb_far(tmp_path, monkeypatch):
    """A held start is made only when the driver asks the host for it; the driver reads that from near.json beside its own gate.json; only the training's loop writes that file, into
    the training's folder.  An exam makes a folder of its own (evaluate.run): there is none in it, whatever the training's says."""
    from rua.rl_lab import evaluate as EV

    train = tmp_path / "run"
    (train / "gate").mkdir(parents=True)
    (train / "gate" / "near.json").write_text(json.dumps({"rounds": {str(k): {"recap": {"held": 1.0}} for k in range(50)}}))
    spec = {"k": 156, "verb_class": "recap", "instruction": "Recap hs_vial_20ml_1."}
    G = GT.Gate(train / "gate", train / "a")
    G.save(round=0)
    assert G.near("t")(spec) == "held"                                               # the training: asked for
    seen = {}

    def ensure(argv):                                                               # what the exam starts its drivers with
        R = tmp_path / "exams" / "e1"
        g = GT.Gate(R / "gate", R / "drivers" / "slot60")
        g.save(round=0)
        seen.update(files=sorted(p.name for p in (R / "gate").iterdir()), asks={g.near("t")(dict(spec, k=k)) for k in range(1, 400)})
        (R / "drivers" / "slot60" / "progress.json").write_text(json.dumps({"state": "done"}))
    monkeypatch.setattr(EV.FL, "main", ensure)
    monkeypatch.setattr(EV.FL, "health", lambda *a: None)
    monkeypatch.setattr(EV.FL, "verbs_file", lambda *a: "x")
    monkeypatch.setattr(EV, "verb_list", lambda *a: [])
    monkeypatch.setattr(EV, "jobs", lambda mine, slots, *a: {s: {} for s in slots})
    monkeypatch.setattr(EV, "full", lambda *a: {"name": "e1", "hand_verbs": 0})
    monkeypatch.setattr(EV, "table", lambda r: "")
    monkeypatch.setattr(EV, "OVER", ("done",), raising=False)
    a = NS(run=str(tmp_path / "exams"), name="e1", slots="60", cards="4", host_env=[], task="t", verbs_file="x", strict=0, tries=1, verbs_each=None, model="m", hand_over="on", verb_calls=None,
           policy="", vision="", ensure_s=0.0, per_card=1, hard_s=None, poll_s=0.0)
    assert EV.run(a) == 0
    assert seen["asks"] == {None} and "near.json" not in seen["files"]


def test_the_host_makes_no_start_that_was_not_asked_for():
    import inspect

    from rua.host2.labtask import host_side, run
    assert 'self._near(row, req.get("near"), sess) if req.get("near") else None' in inspect.getsource(host_side)      # the only call
    assert '**({"near": near} if near else {})' in inspect.getsource(run)                                             # and the only sender: no word when the gate says None
