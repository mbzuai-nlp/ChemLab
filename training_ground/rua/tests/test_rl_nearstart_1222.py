"""12-22 near starts (reverse curriculum of the training): who begins near, what is recorded, what S speaks of, how the share is taken back, where the hand is."""
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace as NSP

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT)]
from rua.bodies.unitree_g1d_dex3 import kin as KM, nearstart as NB, spec as S  # noqa: E402
from rua.host2.labtask import gate as GT, heldpour as HP, heldstart as HS, nearstart as HN, run as LR  # noqa: E402
from rua.skills import _levels as LV  # noqa: E402
from rua.rl_lab import nearstart as NR, reward as RW  # noqa: E402

T0 = "l6_lab1_gc_monitored_ester"


def gate_at(root, name="a", rnd=3):
    (root / "gate").mkdir(exist_ok=True)
    G = GT.Gate(root / "gate", root / name)
    G.save(round=rnd)
    return G


def specs(n=400, cls="pick"):
    return [{"k": k, "verb_class": cls, "instruction": f"Pick up thing_{k}."} for k in range(1, n + 1)]


# ------------------------------------------------------------------------------------------------ the driver
def test_every_driver_begins_a_verb_the_same_way_in_a_round(tmp_path):
    a, b = gate_at(tmp_path, "a"), gate_at(tmp_path, "b")
    fa, fb = a.near(T0), b.near(T0)
    assert {fa(s) for s in specs()} == {None}                                    # no file: every verb begins far
    (tmp_path / "gate" / "near.json").write_text(json.dumps({"rounds": {"3": {"pick": {"near2": 0.5, "near1": 0.25}}}}))
    x = [fa(s) for s in specs()]
    assert x == [fb(s) for s in specs()]
    n = {w: x.count(w) / len(x) for w in ("near2", "near1", None)}
    assert abs(n["near2"] - 0.5) < 0.08 and abs(n["near1"] - 0.25) < 0.08
    assert {fa(s) for s in specs(cls="place")} == {None}                         # a class without a share
    b.save(round=4)
    assert {fb(s) for s in specs()} == {None}                                    # a round nobody decided about begins far
    (tmp_path / "gate" / "near.json").write_text(json.dumps({"rounds": {"3": {"pick": {"near2": 0.5}}, "4": {"pick": {"near2": 0.5}}}}))
    y = [fb(s) for s in specs()]
    assert 0.3 < sum(p == q for p, q in zip([fa(s) for s in specs()], y)) / 400 < 0.7       # drawn anew in the next round


def test_the_runner_asks_the_host_for_it_and_the_row_says_how_it_began(tmp_path):
    sent = []

    class C:
        def post(self, route, body):
            sent.append((route, body))
            from rua.host2.client import HostError
            raise HostError(409, {"error": "X", "message": "stop here"})
    r = LR.HostRunner(C(), lambda s: None, near=lambda spec, ctx: "near1" if spec["k"] == 1 else None)
    r.ep = "E"
    for k in (1, 2):
        r.run({"k": k, "verb_class": "pick"}, NSP(step=0))
    assert [b.get("near") for _r, b in sent] == ["near1", None] and "near" not in sent[1][1]
    G = gate_at(tmp_path)
    e = {"step": 0, "instruction": "Pick up x.", "verb_class": "pick", "n": 1, "k": 1, "verdict": {"success": False}, "turns": 2}
    G.verb(dict(e, start="near1", near={"start": "near1", "asked": "near1"}))
    G.verb(dict(e, start="far", near={"start": "far", "asked": "near2", "why_not": "no free posture"}))
    G.verb(e)
    G.verb(dict(e, by="auto"))
    rows = [json.loads(x) for x in open(tmp_path / "a" / "verbs.jsonl")]
    assert [x.get("start") for x in rows] == ["near1", "far", "far", None] and rows[1]["near"]["why_not"] == "no free posture"


# ------------------------------------------------------------------------------------------------ what S speaks of
def row(k, slot, phi, ok=False, start=None, rnd=0):
    return {"round": rnd, "key": f"0|do {k}", "ep": f"E{slot}", "n": k, "k": k, "command": 0, "verb_class": "pick", "instruction": f"do {k}", "verdict": {"success": ok, "code": "OK" if ok else "X"},
            "reward": [{"turn": t, "phi": p} for t, p in enumerate(phi)], "turns": len(phi) - 1, **({"start": start} if start else {}), "controls": ["move:reached"], "end": "done"}


def run_of(root, rows):
    for slot, rs in rows.items():
        d = root / "drivers" / f"slot{slot}"
        d.mkdir(parents=True)
        (d / "verbs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rs))
        (d / "samples_r0000.jsonl").write_text("".join(json.dumps({"meta": {"ep": r["ep"], "k": r["k"], "turn": t, "round": 0, "policy": "base", "call_id": f"{slot}-{r['k']}-{t}"},
                                                                   "messages": [], "reply": "```python\nmove()\n```", "output_ids": [1, 2, 3], "logprobs": [-0.1] * 3}) + "\n" for r in rs for t in range(1, r["turns"] + 1)))
    return root


def test_S_and_the_rates_speak_only_of_tries_that_began_far(tmp_path):
    far = {1: [row(1, 1, [0.0, 0.1, 0.2]), row(2, 1, [0.0, 0.3])], 2: [row(1, 2, [0.0, 0.0, 0.1]), row(2, 2, [0.0, 0.5], ok=True)]}
    near = {s: rs + [row(3, s, [0.45, 0.6, 1.0], ok=True, start="near2"), row(4, s, [0.2, 0.2], start="near1")] for s, rs in far.items()}
    a, b = RW.score_round(run_of(tmp_path / "a", far), 0), RW.score_round(run_of(tmp_path / "b", near), 0)
    for k in ("S", "asked", "ok", "own_share", "mean_R_asked", "mean_phi_gain", "by_class"):
        assert a[k] == b[k], k
    assert "by_start" not in a and b["by_start"]["near2"]["pick"]["ok"] == 2 and b["by_start"]["near1"]["pick"]["asked"] == 2
    assert b["by_start"]["near2"]["pick"]["phi_start"] == 0.45


def test_tries_that_began_differently_are_not_each_others_baseline():
    v = lambda k, start, r: dict(RW.verb_of(row(k, 1, [0.0, r], start=start)), task="T")  # noqa: E731
    vs = [v(1, "near2", 0.9), v(1, "near2", 0.7), v(1, None, 0.1)]
    G = {id(x): [x["phi"][-1]] for x in vs}
    b = RW.baselines(vs, G)
    alone = RW.baselines(vs[:2], {id(x): G[id(x)] for x in vs[:2]})
    assert b[(id(vs[2]), 1)] < b[(id(vs[0]), 1)]                                 # the far try is held against its class, not against the near ones of its verb
    assert abs(alone[(id(vs[0]), 1)] - 0.7) < 0.2
    assert RW.turn_record(vs[0], {}, 0.0)["verb"] != RW.turn_record(vs[2], {}, 0.0)["verb"]


# ------------------------------------------------------------------------------------------------ the rule
def walk(seen, share=0.6, stage="near2", rounds=1, state=None, k=0):
    said = []
    if state is None:
        state, w = NR.step(None, {}, share, stage, k)
    for i in range(rounds):
        k += 1
        state, w = NR.step(state, {s: [(k - 1, x) for x in xs] for s, xs in seen.items()}, share, stage, k)
        said.append(w)
    return state, said, k


def test_the_share_goes_back_as_the_near_tries_succeed():
    s, said, k = walk({"near2": [1] * 6 + [0] * 4})
    assert (s["near2"], s["near1"]) == (0.3, 0.3) and "near2 done 60%" in said[0]
    s, said, k = walk({"near1": [1] * 5 + [0] * 5, "near2": [0] * 10, "far": [1] * 2 + [0] * 8}, state=s, k=k)
    assert (s["near2"], s["near1"]) == (0.3, 0.15)
    s2, said, _ = walk({"near2": [1] * 7}, state=None)                           # fewer than 8 tries: nothing yet
    assert (s2["near2"], s2["near1"]) == (0.6, 0.0) and said == [None]


def test_a_class_whose_far_tries_succeed_needs_no_near_starts():
    s, said, k = walk({"far": [1] * 4 + [0] * 6, "near2": [0] * 10}, rounds=1)
    assert (s["near2"], s["near1"]) == (0.3, 0.0) and "far done 40%" in said[0]
    s, _, k = walk({"far": [1] * 4 + [0] * 6}, state=s, rounds=5, k=k)
    assert s["near2"] + s["near1"] == 0.0                                        # and it is off in the end, floor or not


def test_only_the_named_classes(tmp_path):
    o = NR.plan(tmp_path, 0, 0.4, classes=["uncap", "pipette"])
    assert set(o["rounds"]["0"]) == {"uncap", "pipette"} and all(v["near2"] == 0.4 for v in o["rounds"]["0"].values())


def test_it_never_falls_below_a_fifth_while_far_tries_fail():
    s = {"near2": 0.0, "near1": 0.2, "since": 0, "share": 0.6, "stage": "near2"}
    s, _, k = walk({"near1": [1] * 20, "far": [0] * 40}, state=s, rounds=4)
    assert s["near2"] + s["near1"] == pytest.approx(0.2)
    s, _, k = walk({"near1": [1] * 20, "far": [1] * 5 + [0] * 35}, state=s, rounds=8, k=k)      # far done 12 %: over the floor's limit, under "well"
    assert s["near2"] + s["near1"] < 0.06


def test_the_plan_is_written_once_and_off_means_off(tmp_path):
    run_of(tmp_path, {1: [dict(row(k, 1, [0.4, 1.0], ok=True, start="near2")) for k in range(1, 11)]})
    o = NR.plan(tmp_path, 0, 0.5)
    assert o["rounds"]["0"]["pick"] == {"held": 0.0, "near2": 0.5, "near1": 0.0}
    o = NR.plan(tmp_path, 1, 0.5)
    assert o["rounds"]["1"]["pick"] == {"held": 0.0, "near2": 0.25, "near1": 0.25} and o["rounds"]["1"]["door"] == {"held": 0.0, "near2": 0.5, "near1": 0.0}
    assert NR.plan(tmp_path, 1, 0.9) == o                                        # decided once for a round
    assert NR.plan(tmp_path, 2, 0.0)["rounds"]["2"] == {} and "round 1 pick" in o["said"][-1]


def test_the_loop_writes_it_only_when_a_share_is_set(tmp_path):
    from rua.rl_lab import loop as L

    said = []
    me = NSP(run=tmp_path, a=NSP(near_share=None, near_stage="near2"), s={"rows": {}}, log=said.append)
    cls = next(c for c in vars(L).values() if isinstance(c, type) and hasattr(c, "near") and c.__module__ == L.__name__)
    cls.near(me, 0)
    assert not (tmp_path / "gate").exists() and not said                         # not set: no file, no line
    (tmp_path / "fleet.json").write_text(json.dumps({"driver": {"near_share": 0.4, "near_classes": "recap,uncap"}}))
    me.a.near_stage = None
    cls.near(me, 0)
    assert me.s["rows"]["0"]["near"] == {c: {"held": 0.0, "near2": 0.4, "near1": 0.0} for c in ("uncap", "recap")} and any("near starts" in x for x in said)
    me.a.near_classes, me.a.near_share, me.a.near_stage = "door", 0.2, "near1"      # what is said in control.json or on the line wins
    cls.near(me, 1)
    assert me.s["rows"]["1"]["near"] == {"door": {"held": 0.0, "near2": 0.0, "near1": 0.2}}
    assert {"near_share", "near_stage", "near_classes"} <= set(L.CONTROL)


# ------------------------------------------------------------------------------------------------ where the hand is
def test_the_finger_stands_before_the_key_and_points_at_it():
    c, n = np.array([1.0, 2.0, 0.9]), np.array([0.21, 0.0, 0.98])
    n = n / np.linalg.norm(n)
    for g in NB.before_key(None, c, n):
        (s, h), = g["hands"].items()
        tip = h["p"] + h["R"] @ np.array([S.FINGERTIP_X_M, 0.0016 * (1 if s == "left" else -1), S.FINGER_Z_M])
        assert np.allclose(tip, c + 0.03 * n) and np.allclose(h["R"][:, 0], -n) and np.isclose(np.linalg.det(h["R"]), 1.0)


def test_every_door_of_the_ester_task_has_a_pose_and_it_is_well_formed():
    parts = NB.table()["parts"]
    keys = [(e["class"], e["unit"], e["to"]) for e in parts]
    assert len(keys) == len(set(keys)) and all(e["from"] for e in parts)
    ses = NSP(M={s: np.array(S.PALM_IN_HAND[s]) for s in ("left", "right")}, grasp_local=np.array([S.GRASP_X_M, 0, 0]))
    for e in parts:
        gs = NB.at_part(ses, e, (np.eye(3), np.zeros(3)))
        assert len(gs) == len(e["search_m"])
        h = gs[0]["hands"][e["hand"]]
        assert set(h["fingers"]) == {f"{e['hand']}_hand_{j}_joint" for j in S.FINGER_ORDER} and np.isclose(np.linalg.det(h["R"]), 1.0)
        assert np.allclose(gs[-1]["hands"][e["hand"]]["p"] - h["p"], (e["search_m"][-1] - e["search_m"][0]) * np.array(e["back"]) / np.linalg.norm(e["back"]))


def test_a_body_without_poses_and_a_level_nobody_knows_begin_far():
    port = NSP(SC=NSP(STATE={"adapter": NSP(name="no_such_body")}), body=[NSP(K=1)])
    assert HN.begin(port, {"verb_class": "pick"}, "near2")["start"] == "far" and HN.begin(port, {}, "far") == {"start": "far"}
    assert HN.body_side("unitree_g1d_dex3") is not None and {g["id"] for g in HN._grips("unitree_g1d_dex3", "labware.duran_gl45_250ml_amber", True, "x")}


def test_what_a_hand_holds_goes_with_it(monkeypatch):
    """A press with the bottle in the other hand: the near posture moves the trunk, the bottle keeps its place in the palm."""
    import torch

    from rua.host2.room import carry as CY

    wrote = {}

    class Item:
        def __init__(self, name, pose):
            self.n, self.data = name, NSP(root_link_pose_w=torch.tensor([pose]))

        def write_root_link_pose_to_sim_index(self, root_pose, env_ids):
            wrote[self.n] = root_pose[0].numpy().astype(float)

        def write_root_link_velocity_to_sim_index(self, root_velocity, env_ids):
            assert not root_velocity.any()
    q = [0.0, 0.0, float(np.sin(0.3)), float(np.cos(0.3))]
    items = {"bottle": Item("bottle", [1.0, 2.0, 0.9, *q]), "bottle_cap": Item("bottle_cap", [1.0, 2.0, 1.0, *q])}
    monkeypatch.setattr(CY, "movers", lambda env, held, e=0: items)
    R0, p0 = np.eye(3), np.array([0.9, 2.0, 1.0])
    R1, p1 = KM.rot_axis(np.array([0.0, 0.0, 1.0]), 0.8) @ KM.rot_axis(np.array([0.0, 1.0, 0.0]), 0.2), np.array([0.5, 1.5, 1.2])
    port = NSP(_inner=lambda: NSP(env=None), body=[NSP()])
    assert HN._load(port, NSP(), {}) is None
    HN._load(port, NSP(palm=lambda ses, side: (R0, p0)), {"right": "bottle"})({"right": (R1, p1), "left": (R0, p0)})
    for n, a in items.items():
        v = a.data.root_link_pose_w[0].numpy().astype(float)
        assert np.allclose(R1.T @ (wrote[n][:3] - p1), R0.T @ (v[:3] - p0), atol=1e-6) and np.allclose(R1.T @ CY.q2R(wrote[n][3:]), R0.T @ CY.q2R(v[3:]), atol=1e-6)


def test_a_pipette_is_met_in_its_stand_the_same_way_wherever_the_stand_is():
    ses = NSP(M={s: np.array(S.PALM_IN_HAND[s]) for s in ("left", "right")}, grasp_local=np.array([S.GRASP_X_M, 0, 0]))
    for kind, grips in NB.table()["tools"].items():
        assert HN.KIND.match(kind + "_fume_hood").group(1) == kind and all(g["from"] for g in grips)
        a = NB.at_tool(ses, grips, np.eye(3), np.zeros(3))
        Rz, o = NB.rz(1.1), np.array([3.0, -2.0, 0.4])
        b = NB.at_tool(ses, grips, Rz, o)
        assert len(a) == len(b) == sum(2 * len(g.get("turns") or range(22)) for g in grips) and all(g["off_mm"] in (0, 5) for g in a)
        for x, y in zip(a, b):
            (s, h), (_s, k) = *x["hands"].items(), *y["hands"].items()
            assert np.allclose(Rz @ h["R"], k["R"]) and np.allclose(Rz @ h["p"] + o, k["p"]) and ("up_m" not in x["tool"] or 0.05 < np.hypot(*(h["p"] + h["R"] @ ses.grasp_local)[:2]) < 0.1)


def test_a_recorded_grip_is_put_back_where_the_item_stands():
    """The palm of a goal, taken with the grip's own item pose, gives the item's place again, at every turn."""
    g = json.load(open(ROOT / "rua/bodies/unitree_g1d_dex3/grips.json"))["grips"][0]
    pi, Ri = np.array(g["item_in_palm"]["p"]), KM.quat_to_mat(g["item_in_palm"]["q"])
    for a in (0.0, 1.0, 2.5):
        Rw = NB.upright(NB.rz(0.4)) @ NB.rz(a) @ Ri.T
        p = np.array([1.0, 2.0, 0.9]) - Rw @ pi
        assert np.allclose(p + Rw @ pi, [1.0, 2.0, 0.9]) and np.allclose((Rw @ Ri)[:, 2], [0, 0, 1], atol=0.02)


# ---------------------------------------------------------------- held starts (heldstart.py)
def test_the_stage_is_said_for_all_or_by_class():
    assert [NR.stage_of("held", c) for c in ("uncap", "recap", "door", "pipette", "pick", "press")] == ["held"] * 4 + ["near2"] * 2
    assert NR.stage_of(None, "uncap") == "near2" and NR.stage_of("near1", "pick") == "near1"
    by = "uncap=held,pick=near1"
    assert [NR.stage_of(by, c) for c in ("uncap", "pick", "recap")] == ["held", "near1", "near2"]
    for bad in ("hold", "pick=held", "lid=near2", "uncap=held,pick"):
        with pytest.raises(ValueError):
            NR.stage_of(bad, "uncap")
        with pytest.raises(SystemExit):                                        # said at the start of a run, not found out rounds later
            NR.main(["plan", "--run", "/nowhere", "--round", "0", "--share", "0.4", "--stage", bad])


def test_the_share_goes_from_held_to_near2_to_near1_to_far():
    s, said, k = walk({"held": [1] * 6 + [0] * 4}, stage="held")
    assert (s["held"], s["near2"], s["near1"]) == (0.3, 0.3, 0.0) and "held done 60%" in said[0] and "to near2" in said[0]
    s, said, k = walk({"held": [0] * 10, "near2": [1] * 6 + [0] * 4, "far": [0] * 10}, stage="held", state=s, k=k)
    assert (s["held"], s["near2"], s["near1"]) == (0.3, 0.15, 0.15)
    s, said, k = walk({"far": [1] * 5 + [0] * 5}, stage="held", state=s, k=k, rounds=1)
    assert s["held"] + s["near2"] + s["near1"] == pytest.approx(0.3) and "far done 50%" in said[0]


def test_held_verbs_are_drawn_first_and_the_same_on_every_simulator(tmp_path):
    (tmp_path / "gate").mkdir(parents=True, exist_ok=True)
    (tmp_path / "gate" / "near.json").write_text(json.dumps({"rounds": {"3": {"uncap": {"held": 0.5, "near2": 0.25, "near1": 0.0}}}}))
    a, b = gate_at(tmp_path, "a").near("t"), gate_at(tmp_path, "b").near("t")
    xs = [a(x, {}) for x in specs(cls="uncap")]
    assert xs == [b(x, {}) for x in specs(cls="uncap")]
    n = {w: xs.count(w) / len(xs) for w in ("held", "near2", "near1", None)}
    assert abs(n["held"] - 0.5) < 0.08 and abs(n["near2"] - 0.25) < 0.08 and n["near1"] == 0.0


def test_a_class_without_a_held_start_begins_far_and_says_why():
    port = NSP(SC=NSP(STATE={"adapter": NSP(name="unitree_g1d_dex3")}), body=(NSP(),))
    r = HN.begin(port, {"verb_class": "pick"}, "held", NSP())
    assert r["start"] == "far" and r["asked"] == "held" and "no held start for pick" in r["why_not"]


def test_onto_brings_an_axis_upright_and_nothing_more():
    for a in ([0.2, -0.1, 0.97], [0.0, 0.0, 1.0], [1.0, 0.0, 0.02]):
        R = HS.onto(a, [0.0, 0.0, 1.0])
        assert np.allclose(R @ (np.array(a) / np.linalg.norm(a)), [0, 0, 1], atol=1e-9) and np.allclose(R @ R.T, np.eye(3), atol=1e-9)


class Hand:
    """A stand-in for heldstart.Go: a hand that holds a thing rigidly, reaches only some turns."""

    def __init__(self, free):
        self.free, self.at, self.asked = free, (np.eye(3), np.array([0.4, 0.1, 1.2])), []
        self.bs, self.log, self.body = None, [], NSP(fits=lambda bs, s, R, p: "" if self.free(R) else "out of reach")

    def hand(self, s):
        return self.at

    turns = HS.Go.turns

    def move(self, s, R, p, **kw):
        self.at = (R, p)
        self.asked.append(kw)
        return {"status": "reached"}


def test_what_is_carried_ends_upright_over_the_place_whatever_turn_the_arm_gets_to():
    deg = lambda R: math.degrees(math.atan2(R[1, 0], R[0, 0]))
    g = Hand(lambda R: abs(deg(R) + 40.0) < 1.0)                               # only 40 deg to the right
    tilt = HS.onto([0.0, 0.0, 1.0], [0.1, 0.0, 0.995])
    thing_in_hand = np.array([0.02, 0.01, -0.05])
    p, ax = g.at[1] + thing_in_hand, tilt[:, 2]
    o = HS.Go.carry(g, "left", (p, ax), [0.6, -0.2, 1.05])
    R, x = g.at
    assert o["status"] == "reached" and np.allclose(x + R @ thing_in_hand, [0.6, -0.2, 1.05], atol=1e-9) and np.allclose(R @ ax, [0, 0, 1], atol=1e-9)
    assert abs(deg(R) + 40.0) < 1.0
    assert HS.Go.carry(Hand(lambda R: False), "left", (p, ax), [0.6, -0.2, 1.05])["status"] == "refused"


def test_the_cap_must_be_counted_by_the_thread_and_the_container_must_stand():
    def go(count, moved=0.0, tilt=0.0):
        at = [[0.5, 0.1, 0.9]]
        inner = NSP(pose=lambda n: (at[0], (0, 0, 0, 1)), tilt_deg=lambda q: tilt, hold=lambda s: None)

        def close(s, h):
            at[0] = [0.5 + moved, 0.1, 0.9]
        return NSP(inner=inner, close=close, sess=NSP(_cap_count=lambda: count))
    r = {"hands": ["left"], "goal": {"spin": ("left", None), "hands": {"left": {"shape": "power"}}}}
    held = {"cap_gripped": True}
    assert HS._uncap(go(held), {}, r, {"n": "b"}) == ""
    assert "does not count" in HS._uncap(go({"cap_gripped": False, "cap_grip_why": "one finger"}), {}, r, {"n": "b"})
    assert "moved" in HS._uncap(go(held, moved=0.02), {}, r, {"n": "b"}) and "tilt" in HS._uncap(go(held, tilt=9.0), {}, r, {"n": "b"})


def test_a_refused_start_puts_the_thread_count_and_the_tool_back(monkeypatch):
    import torch as t

    said = []
    monkeypatch.setattr(HS.A, "snapshot", lambda port: {"poses": {}})
    monkeypatch.setattr(HS.A, "_Hold", lambda port: __import__("contextlib").nullcontext())
    monkeypatch.setattr(HS.NS, "_back", lambda *a: said.append("body"))
    bs = NSP(q=np.zeros(3), tgt=np.zeros(3), shape={}, root_R=np.eye(3), root_p=np.zeros(3))
    inner = NSP(docked={"tool_a": True}, hold=lambda s: said.append("hold"))
    port = NSP(body=(bs,), _inner=lambda: inner)
    sess, th = NSP(shape_cmd={"left": 1.0}, _knocked_told={1: 2}), NSP(twist=t.tensor([0.4]), on=t.tensor([True]))
    b = HS.Before(port, sess, th)
    th.twist += 1.0
    inner.docked["tool_a"], sess.shape_cmd["left"], sess.shape_cmd["right"] = False, -1.0, -1.0
    b.back()
    assert said == ["body", "hold"] and float(th.twist[0]) == pytest.approx(0.4) and inner.docked == {"tool_a": True} and sess.shape_cmd == {"left": 1.0} and sess._knocked_told == {}


def test_the_hand_at_a_bar_looks_at_the_leaf_and_has_the_bar_between_its_pads(monkeypatch):
    M = {"right": np.eye(3), "left": np.eye(3)}
    ses = NSP(M=M)
    mid = np.array([0.07, 0.0, -0.05])
    monkeypatch.setattr(NB, "_pads", lambda ses, s, fj, shape: (0.016, mid))
    monkeypatch.setattr(NB, "opened", lambda ses, s, shape, fj, by: dict(fj))
    c, n = np.array([1.0, 2.0, 1.1]), np.array([-1.0, 0.0, 0.0])                 # a leaf that looks at the robot, an upright bar
    G = NB.around_bar(ses, c, [0, 0, 1.0], n, (0.10, 0.008, 0.008), free=("right",), swing=((1.0, 2.4), 1.0))
    assert G and all(g["spin"][0] == "right" and g["spin"][3] == NB.BAR["turn_deg"] for g in G)
    for g in G:
        h = g["hands"]["right"]
        at = h["p"] + h["R"] @ mid - c
        assert np.allclose(h["R"][:, 2], n, atol=1e-9) and np.linalg.norm(at[:2]) < 0.0085 and abs(at[2]) <= 0.07 and abs(np.linalg.det(h["R"]) - 1.0) < 1e-9
    assert NB.around_bar(ses, c, [0, 0, 1.0], n, (0.10, 0.04, 0.008)) == []        # 80 mm across: not a bar for a pinch


def test_a_bar_counts_as_held_only_between_thumb_and_finger_with_the_door_where_it_stood():
    def door(stopped, on, dv=0.0, slide=False):
        v = [0.0]
        P = NSP(slide=slide, axis=np.array([0.0, 0.0, 1.0]), point=np.zeros(3))

        def close(s, h):
            v[0] += dv
            return {"status": "stopped", "fingers_stopped": stopped}
        go = NSP(close=close, sess=NSP(_stopped_on=lambda s, f: on), inner=NSP(hold=lambda s: None), bs=NSP(RA=np.eye(3)), there=lambda R, p: (p, R),
                 ad=NSP(observe=lambda bs: {"hands": {"left": {"opening_m": 0.018}}}))
        r = {"hands": ["left"], "goal": {"hands": {"left": {"shape": "pinch"}}}}
        return HS._door(go, {}, r, {"part": P, "value": lambda: v[0], "bar_mm": [200, 16, 16], "o0": np.zeros(3), "target": 1.57}), r
    both, one = {"thumb": True, "index": True}, {"thumb": False, "index": True}
    why, r = door(both, {"thumb": "cab", "index": "cab"})
    assert why == "" and r["hinge"]["deg"] == pytest.approx(90.0, abs=0.1) and r["bar"]["opening_mm"] == 18.0
    assert "no pinch" in door(one, {"index": "cab"})[0]
    assert "not on one thing" in door(both, {"thumb": "cab", "index": "bottle"})[0]
    assert "moved by 3.0 deg" in door(both, {"thumb": "cab", "index": "cab"}, dv=math.radians(3.0))[0]


def test_a_grip_that_does_not_fit_where_the_thing_goes_is_known_before_it_is_closed():
    asked = []

    def fits(bs, s, R, p, fingers=None, root=None):
        asked.append((round(float(p[2]), 3), fingers, root[0]))
        return "" if p[2] > 1.0 else "hand inside the balance"
    go = HS.Go.__new__(HS.Go)
    go.bs, go.body, go.log = None, NSP(fits=fits, frame_of=lambda bs, s, h: (np.eye(3), np.array([0.5, 0.0, 0.95]))), []
    go.shut = {}
    c = {"goal": {"hands": {"left": {"fingers": {"a": 1.0}}}}, "root": ("here", None, None)}
    now = (np.array([0.5, 0.0, 0.9]), np.array([0.0, 0.0, 1.0]))
    assert go.leads(c, {"now": now, "to": [0.6, 0.0, 1.0], "then": [0.6, 0.0, 0.97]}) == ""
    assert asked[0] == (1.02, {"a": 1.0}, "here")                              # where the next step takes it is asked first, with the grip's own fingers
    assert "inside the balance" in go.leads(c, {"now": now, "to": [0.6, 0.0, 1.0], "then": [0.6, 0.0, 0.94]})
    assert go.shut == {}
    c["goal"]["id"], what = "nip", ["left_hand_palm"]
    go.body = NSP(fits=lambda *a, **k: f"{what[0]} 22 mm inside the balance", frame_of=go.body.frame_of)
    for n in (1, 2):                                                           # the hand itself at every turn: from another place it is the same (counted; twice and the grip is given up)
        assert go.leads(c, {"now": now, "to": [0.6, 0.0, 1.0]}) and go.shut == {"nip": n}
    what[0] = "left_elbow"                                                     # the arm: another place may serve
    assert go.leads(c, {"now": now, "to": [0.6, 0.0, 1.0]}) and go.shut == {"nip": 2}


def test_the_recorded_ways_out_of_the_tool_stands_are_well_formed():
    for kind, grips in NB.table()["tools"].items():
        for g in grips:
            if g["shape"] == "nip":                                # a spatula hangs in a ring: straight up out of it (heldstart.RING_UP_M), one way round (its flat between the two tips)
                assert g["close"] == -1.0 and g["turns"] == [0] and g["back"] == [1.0, 0.0, 0.0] and not {"out", "up_m"} & set(g)
                continue
            assert g["close"] <= -0.8 and 0.0 < g["up_m"] <= 0.03 and 0.05 <= g["out_m"] <= 0.08 and np.linalg.norm(g["out"]) == pytest.approx(1.0)


def test_a_thin_cap_is_closed_on_by_a_fixed_bit_and_a_wide_one_until_the_fingers_stop():
    most = S.SHAPES["nip"]["aperture"][0][1]
    v = NB.nip_value(0.0118)
    assert (v + 1.0) / 2.0 * most == pytest.approx(0.0095, abs=1e-5) and NB.nip_value(0.023) == -1.0


def test_a_class_that_begins_near_is_asked_often_enough_and_nothing_changes_without(tmp_path):
    from rua.rl_lab import curriculum as CU

    verbs = [{"n": i, "verb_class": "pick" if i <= 50 else "recap"} for i in range(1, 101)]
    u = {v["n"]: 0.4 if v["verb_class"] == "pick" else 0.01 for v in verbs}               # recap: every far try fails alike
    asked = lambda rest: sum(1 for v in verbs if v["verb_class"] == "recap" and v["n"] not in rest)
    old = CU.choose(verbs, u, 0.45, 0.0, "t 3")
    assert asked(old) == 8 and CU.choose(verbs, u, 0.45, 0.0, "t 3", CU.near_floors(tmp_path, 3)) == old      # no file: as before
    (tmp_path / "gate").mkdir(exist_ok=True)
    (tmp_path / "gate" / "near.json").write_text(json.dumps({"rounds": {"3": {"recap": {"held": 0.5, "near2": 0.0, "near1": 0.0}, "uncap": {"held": 0.0}}}}))
    assert CU.near_floors(tmp_path, 3) == {"recap": CU.NEAR_FLOOR} and CU.near_floors(tmp_path, 4) == {}
    new = CU.choose(verbs, u, 0.45, 0.0, "t 3", CU.near_floors(tmp_path, 3))
    assert asked(new) == 20 and {n for n in old if n <= 50} == {n for n in new if n <= 50}                    # the other classes keep theirs


def test_a_way_of_gripping_that_twice_does_not_count_gives_way_to_another(monkeypatch):
    import types

    assert HS.kind_of("cap_side_power_left") == "cap_side_power" and HS.kind_of("cap_pinch_right_steep") == HS.kind_of("cap_pinch_left_steep") == "cap_pinch_steep"
    goals = [{"id": i, "lift_mm": m, "turn": 0, "hands": {"left": {}}} for i in ("cap_side_power_left", "cap_side_power_right") for m in (12, 0)] + [{"id": "cap_pinch_left", "lift_mm": 0, "turn": 0, "hands": {"left": {}}}]
    asked, closed, back = [], [], []

    class Body:
        def postures(self, bs, gs, roots, of=(), info=None, **kw):
            asked.append(len(gs))
            return [{"goal": g, "root": (r,)} for g in gs for r in ("here", "there")]

    ad = types.SimpleNamespace(name="b", holding=lambda bs, s: None, gripped=lambda bs, s: None)
    port = types.SimpleNamespace(body=[types.SimpleNamespace(K=1)], SC=types.SimpleNamespace(STATE={"adapter": ad}))
    go = types.SimpleNamespace(ad=ad, bs=port.body[0], log=[], until=None)
    monkeypatch.setattr(HS.NS, "body_side", lambda name: Body())
    monkeypatch.setattr(HS, "_wanted", lambda *a: {"goals": goals, "roots": [("here",), ("there",), ("far off",)], "of": (), "n": "c"})
    monkeypatch.setattr(HS, "Before", lambda *a: types.SimpleNamespace(back=lambda: back.append(1), snap={}))
    monkeypatch.setattr(HS, "Go", lambda *a: go)
    monkeypatch.setattr(HS.NS, "_try", lambda port, body, cands, level, tried: {"start": "near2", "grip": cands[0]["goal"]["id"], "turn_deg": 0, "base": cands[0]["root"][0], "at": 0, "hands": ["left"]})
    monkeypatch.setattr(HS.A, "disturbed", lambda *a: [])

    def step(go, row, r, w):
        closed.append(r["grip"])
        return "" if "pinch" in r["grip"] else "the grip does not count: one finger"
    monkeypatch.setitem(HS.STEP, "uncap", step)
    r = HS.begin(port, {"verb_class": "uncap"}, types.SimpleNamespace(tooluse=None))
    assert r["start"] == "held" and r["grip"] == "cap_pinch_left" and len(closed) == 3 and len(back) == 2 and asked == [5, 1]
    monkeypatch.setitem(HS.STEP, "uncap", lambda *a: (closed.append(0), "the container moved 9 mm")[1])            # another reason: the next place of the same grip, five in all
    closed.clear()
    r = HS.begin(port, {"verb_class": "uncap"}, types.SimpleNamespace(tooluse=None))
    assert r["start"] == "far" and len(closed) == HS.TRIES and "moved 9 mm" in r["why_not"]
    goals[:] = [goals[-1]]                                            # one grip, two places looked at first: when both fail the third is looked at, once, and then no more
    monkeypatch.setattr(Body, "postures", lambda self, bs, gs, roots, of=(), info=None, **kw: asked.append([x[0] for x in roots]) or [{"goal": g, "root": x} for g in gs for x in roots[:2]])
    asked.clear(), closed.clear()
    r = HS.begin(port, {"verb_class": "uncap"}, types.SimpleNamespace(tooluse=None))
    assert r["start"] == "far" and len(closed) == 3 and asked == [["here", "there", "far off"], ["far off"]]


def test_the_wrist_is_wound_up_before_a_cap_goes_over_its_mouth():
    """The turn of the hand with the most room to screw on is tried first, what the arm really has there is measured, three moves at most."""
    deg = lambda R: round(math.degrees(math.atan2(R[1, 0], R[0, 0])))
    ax, p = [0.0, 0.0, 1.0], np.array([0.4, 0.1, 1.1])
    planned, real = {0: 10.0, 20: 40.0, -20: 100.0, 40: 90.0}, {}
    def go():
        g = Hand(lambda R: deg(R) in planned)
        g.body.wound = lambda bs, s, c, at=None: planned[deg(at[0])] if at is not None else real[deg(g.at[0])]
        o = HS.Go.wind(g, "left", (p, ax), [0.6, -0.2, 1.05], ax, None, speed_m_s=0.1)
        return g, o, deg(g.at[0])
    real.update({-20: 105.0})
    g, o, at = go()
    assert o["status"] == "reached" and at == -20 and len(g.asked) == 1 and "can screw on 105" in g.log[-1]
    real.update({-20: 5.0, 40: 70.0, 20: 10.0})                      # the move ends with the arm in another posture than planned: the next ones, then back to the best
    g, o, at = go()
    assert at == 40 and len(g.asked) == 4 and o["status"] == "reached"
    real.update({20: 50.0})                                          # nothing to gain by going back
    g, o, at = go()
    assert at == 20 and len(g.asked) == 3
    planned.clear()
    assert go()[1]["status"] == "refused"
    import os
    assert HS.WIND == (os.environ.get("HOST2_HELD_WIND") in ("1", "2"))       # off unless asked for


def test_the_room_is_that_of_the_hand_with_the_cap_on_its_thread(monkeypatch):
    """HOST2_HELD_WIND=2: 30 mm over the mouth the arm has the room, on the thread it has none: the next turn of the hand"""
    deg = lambda R: round(math.degrees(math.atan2(R[1, 0], R[0, 0])))
    ax, p, to = [0.0, 0.0, 1.0], np.array([0.4, 0.1, 1.1]), np.array([0.6, -0.2, 1.05])
    over, on = {0: 120.0, 20: 110.0, -20: 90.0}, {0: 5.0, 20: 100.0, -20: 100.0}
    for low, best in ((False, 0), (True, 20)):
        monkeypatch.setattr(HS, "WIND_LOW", low)
        g = Hand(lambda R: deg(R) in over)
        seen = []
        g.body.wound = lambda bs, s, c, at=None: seen.append(float(c[2])) or (over if abs(float(c[2]) - 1.05) < 1e-9 else on)[deg((at or g.at)[0])]
        assert HS.Go.wind(g, "left", (p, ax), to, ax, to - [0.0, 0.0, 0.026], speed_m_s=0.1)["status"] == "reached" and deg(g.at[0]) == best
        assert (min(seen) < 1.03) is low


def test_a_body_that_turns_in_another_way_is_not_asked_for_the_wrists_room():
    import types
    other = types.ModuleType("some.body.session"), types.ModuleType("some.body.regrip")
    sys.modules.update({"some": types.ModuleType("some"), "some.body": types.ModuleType("some.body"), "some.body.session": other[0], "some.body.regrip": other[1]})
    try:
        assert NB.wound(type("Session", (), {"__module__": "some.body.session"})(), "left", [0, 0, 1]) == 150.0
    finally:
        for m in ("some", "some.body", "some.body.session", "some.body.regrip"):
            sys.modules.pop(m)


def test_a_start_that_takes_too_long_is_given_up():
    go = HS.Go.__new__(HS.Go)
    go.log, go.until = [], 0.0
    try:
        go.act("hand", hand="left", shape="nip", value=-1)
        assert False
    except TimeoutError:
        pass


def test_many_goals_are_looked_at_in_mixed_parts_the_same_everywhere():
    g = list(range(384))
    a = NB.parts_of(g)
    assert a == NB.parts_of(g) and sorted(x for p in a for x in p) == g and max(map(len, a)) <= 130
    assert all(len({x // 48 for x in p}) == 8 for p in a) and NB.parts_of(g[:96]) == [g[:96]] and NB.parts_of([]) == [[]]


# ---------------------------------------------------------------- 12-23: a pour that begins with the vessel over the receiver's mouth (heldpour.py)
def vessel(long=0.11, fat=0.0085, r=0.0073, wide=0.014, body=0.046):
    h = HP.Held.__new__(HP.Held)
    h.side, h.z, h.r, h.wide, h.off, h.long, h.fat, h.body = "right", long, r, wide, 0.0, long, fat, body
    h.rim = np.array([0.8, -0.1, 1.1])
    h.Rh, h.ph = NB.rz(0.7), np.array([0.02, 0.01, 0.08])
    h.vessel = lambda: (np.array([0.3, -0.2, 1.0]), np.eye(3))
    return h


def test_a_vessel_is_tilted_about_its_lip_over_the_mouth():
    h, at, way = vessel(), np.array([0.8, -0.1, 1.16]), np.array([0.0, -1.0, 0.0])
    for t in (30.0, 60.0, 95.0):
        for turn in (0.0, 40.0):
            R, p = h.hand_at(HS.rot_z(turn), way, t, at, False)
            Rv = R @ h.Rh.T
            foot = p - Rv @ h.ph                                                # the vessel goes with the hand, rigidly
            ring = [foot + Rv @ np.array([h.r * math.cos(a), h.r * math.sin(a), h.z]) for a in np.linspace(0, 2 * math.pi, 3601)]
            assert np.allclose(min(ring, key=lambda x: x[2]), at, atol=2e-5) and math.degrees(math.acos(Rv[2, 2])) == pytest.approx(t, abs=1e-6)      # the lowest point of its lip
            assert foot[1] > at[1]                                              # leaning back from the way its mouth goes
    R, p = h.hand_at(np.eye(3), way, 0.0, at, True)
    assert np.allclose(R @ h.Rh.T, np.eye(3)) and np.allclose(p - h.ph, at - [0, 0, h.z])                    # level: its mouth's middle there


def test_a_short_vessel_begins_level_a_long_one_leans_and_nothing_is_near_running():
    assert vessel(long=0.032, fat=0.006).ways(80.0)[0] == (0.0, pytest.approx(0.047), True)
    w = vessel().ways(82.0)
    assert w and all(not centre and 25 < t <= 70 for t, _a, centre in w) and all(vessel().clear(t, a) for t, a, _c in w)
    assert not vessel().clear(5.0, 0.06)                                        # nearly upright it would stand in the receiver
    assert all(t <= 40.0 - HP.RUNS_DEG for t, _a, c in vessel().ways(40.0) if not c)
    assert vessel(long=0.24, fat=0.04).ways(20.0) == []                         # full and long: neither way


def test_only_places_from_which_the_whole_pour_fits_and_every_way_once(monkeypatch):
    h, seen = vessel(), []
    monkeypatch.setattr(HN, "roots", lambda port, station, places: [("here", np.eye(3), np.zeros(3)), ("u 0.2 v 0.06", np.eye(3), np.array([0.0, -0.2, 0.0]))])

    def fits(bs, side, R, p, root=None):
        seen.append(root[0])
        ax = (R @ h.Rh.T)[:, 2]
        return "" if root[0] != "here" and ax[1] < 0.01 else "head 9 mm inside sash"      # only from elsewhere, only to the right
    go = NSP(bs=NSP(RA=np.eye(3)), body=NSP(fits=fits, through=lambda bs, side, first, poses, root=None: next(((w, i) for i, x in enumerate(poses) if (w := fits(bs, side, *x, root=root))), ("", len(poses)))), port=NSP(body=(None, None, "bench")))
    info = {}
    got = list(HP.places(go, h, h.ways(82.0), 94.0, time.time() + 20, info))
    assert got and {c["root"][0] for c in got} == {"u 0.2 v 0.06"} and all(c["way"][1] < 0.01 for c in got) and got[0]["heading"] == 90
    assert len({(c["t"], c["above"], c["heading"], c["root"][0]) for c in got}) >= len(got) // 2 and info["looked"]["why"] == {"sash": info["looked"]["why"]["sash"]}
    assert list(HP.places(go, h, h.ways(82.0), 94.0, time.time() - 1, info)) == [] and info["looked"]["out_of_time"]


def test_a_refused_pour_start_gives_the_watch_back_as_it_was(monkeypatch):
    track = [(0.0, 1, 2, 3)]
    w = NSP(src="tube", tgt="waste", track=list(track), max_tilt=0.4, left_ml=10.0, n=1)

    def readout(ctx):
        return {"flowed_ml": 10.0 - w.left_ml, "fill_ml": 10.0}
    w.readout = readout
    sess = NSP(ctx={"pour_watch": w})
    ad = NSP(holding=lambda bs, s: "tube" if s == "left" else None, gripped=lambda bs, s: None)
    backs = []
    monkeypatch.setattr(HS, "Go", lambda port, sess, body: NSP(ad=ad, bs=None, log=[], until=None))
    monkeypatch.setattr(HS, "Before", lambda port, sess: NSP(snap={}, back=lambda: backs.append(1), lost=[]))
    monkeypatch.setattr(HP, "Held", lambda go, w, side: NSP(known=True, side=side, ways=lambda runs: [(40.0, 0.06, False)]))
    monkeypatch.setattr(HP, "places", lambda *a: iter([{"root": ("here",), "t": 40.0, "above": 0.06, "heading": 90, "spin": 0}] * 9))
    monkeypatch.setattr(LV, "tilts_left", lambda sess, r: {"runs_deg": 80.0, "done_deg": 90.0})
    monkeypatch.setattr(HP.A, "disturbed", lambda port, snap, held: [])

    def spills(go, h, c):
        w.left_ml, w.max_tilt = 4.0, 88.0
        w.track.append((88.0, 1, 2, 3))
        return ""
    monkeypatch.setattr(HP, "bring", spills)
    r = HP.begin(None, {}, sess, None, {"start": "far", "asked": "held"})
    assert r["start"] == "far" and "6.0 ml ran out" in r["why_not"] and len(backs) == HP.TRIES
    assert w.track == track and (w.max_tilt, w.left_ml, w.n) == (0.4, 10.0, 1)
    ad.holding = lambda bs, s: None
    assert "not in a hand" in HP.begin(None, {}, sess, None, {"start": "far"})["why_not"]


def test_a_pour_begins_over_the_mouth_only_when_it_is_named(tmp_path):
    assert NR.stage_of("held", "pour") == "" and NR.stage_of(None, "pour") == "" and NR.stage_of("recap=held", "pour") == ""
    assert NR.stage_of("recap=held,pour=held", "pour") == "held" and NR.stage_of("recap=held,pour=held", "scrape") == "" and NR.stage_of("scrape=held", "scrape") == "held"
    with pytest.raises(ValueError):
        NR.stage_of("pour=near2", "pour")
    for said, cls, there in (("held", None, False), ("recap=held,pipette=held", None, False), ("recap=held,pour=held", ["recap", "pour"], True)):
        run = tmp_path / said.replace("=", "").replace(",", "")
        (run / "drivers").mkdir(parents=True)
        o = NR.plan(run, 0, 0.5, said, cls)["rounds"]["0"]
        assert ("pour" in o) is there and (not there or o["pour"] == {"held": 0.5, "near2": 0.0, "near1": 0.0})


def test_a_pours_share_goes_from_over_the_mouth_straight_to_far():
    s, said = NR.step(None, {}, 0.5, "held", 0, ("held",))
    s, said = NR.step(s, {"held": [(0, 1.0)] * 9, "far": [(0, 0.0)] * 9}, 0.5, "held", 1, ("held",))
    assert (s["held"], s["near2"], s["near1"]) == (0.25, 0.0, 0.0) and "half of it to far" in said
    s, said = NR.step(s, {"held": [(1, 1.0)] * 9, "far": [(1, 0.0)] * 9}, 0.5, "held", 2, ("held",))
    assert (s["held"], s["near2"], s["near1"]) == (0.2, 0.0, 0.0)               # never below a fifth while the far tries fail


@pytest.mark.parametrize("kind,side,spoon,held", [("tool_spatula", "left", (-0.0705, 0.0, 0.00125), (0.10, 0.146)), ("tool_longspatula", "right", (-0.1205, 0.0, 0.00075), (0.15, 0.196)),
                                                  ("tool_microspatula", "right", (-0.072, 0.0, 0.00075), (0.10, 0.17))])
def test_a_spatula_is_met_with_its_flat_blade_between_the_two_tips_above_the_spoon(kind, side, spoon, held):
    """The recorded grip, closed on the blade: the middle of the tips on the rod's axis, on the flat (held: from .. to over the spoon; rod along x, flat in x-y of the tool's frame)."""
    g = next(g for g in NB.table()["tools"][kind] if g["hand"] == side)
    k = KM.Kin()
    ses = NSP(K=k, qdict=lambda: {n: 0.0 for n in k.joints}, palm={x: f"{x}_hand_palm_link" for x in ("left", "right")}, M={x: np.array(S.PALM_IN_HAND[x]) for x in ("left", "right")}, grasp_local=np.array([S.GRASP_X_M, 0, 0]))
    h = NB.at_tool(ses, [g], np.eye(3), np.zeros(3))[0]["hands"][side]
    fj = S.shape_joint_q(side, "nip", S.aperture_to_t("nip", 0.0008))
    w, mid = NB._pads(ses, side, fj, "nip")
    m = h["p"] + h["R"] @ mid - np.array(spoon)
    assert held[0] < m[0] < held[1] and abs(m[1]) < 0.002 and abs(m[2]) < 0.002 and w < 0.003


def test_a_spatula_goes_straight_up_on_the_rings_axis_and_only_then_over_its_source(monkeypatch):
    """Every step of the way out is measured from the spoon as it is, back onto the axis it had in the stand; a spatula lost, stopped or left in its stand is no start."""
    def run(slip=0.003, held=lambda n: True, status=lambda n: "reached", docked=False):
        spoon, went, n = [np.array([1.0, 2.0, 0.9])], [], [0]
        t = NSP(name="tool_spatula_bench", tool_now=lambda: (spoon[0] + [0, 0, 0.1], spoon[0], [0, 0, 1.0], None))

        def by(s, d, **kw):
            n[0] += 1
            assert kw["path"] == "straight" and kw["use"] == "arm"
            spoon[0] = spoon[0] + np.asarray(d) + [slip * (-1) ** n[0], 0, 0]             # (it swings a little between the fingertips)
            went.append(spoon[0].copy())
            return {"status": status(n[0])}
        go = NSP(sess=NSP(tooluse=t), port=NSP(SC=NSP(env_origin=lambda i: (0.0, 0.0, 0.0))), inner=NSP(held=lambda name: held(n[0]), docked={"tool_spatula_bench": docked}), log=[], act=lambda *a, **k: {}, felt=lambda *a: None, by=by)
        monkeypatch.setattr(HS, "_source", lambda go, t: ([1.2, 2.2, 0.9], 0.95, 0.03))
        over = []
        monkeypatch.setattr(HS, "_over_source", lambda *a: over.append(1) or "")
        return HS._scrape(go, {}, {"hands": ["left"], "goal": {"tool": {"shape": "nip"}}}, {}), went, over
    why, went, over = run()
    assert why == "" and over and went[-1][2] == pytest.approx(0.9 + HS.RING_UP_M[-1]) and all(abs(p[0] - 1.0) < 0.0031 and p[1] == 2.0 for p in went)
    assert "out of its stand" in run(held=lambda n: False)[0] and "lost 66 mm up" in run(held=lambda n: n < 4)[0]
    assert "did not come out" in run(status=lambda n: "stopped" if n == 3 else "reached")[0] and "still in its stand" in run(docked=True)[0]


def test_a_pose_with_the_hand_in_a_neighbour_is_thrown_out_once_before_any_place_is_walked_through(monkeypatch):
    """The hand alone is put where the goal has its palm, in the frame of the wheels; the own body never counts; a millimetre is given to the joints' solution; a hand's goal goes with either hand's no."""
    Rl, pl = NB.rz(0.3), np.array([0.01, 0.02, 0.03])                # the palm on its frame
    asked, reqs = [], []

    class Look:
        def __init__(self, ses, fin, joints, q, root, of):
            self.mv = NSP(link={"left_hand_palm_link": (7, Rl, pl), "right_hand_palm_link": (9, Rl, pl)})
            self.item = np.array([True, False, False])
            self.sc = NSP(own=np.array([False, False, True]), links=["a", "b"], req=lambda t: reqs.append(t) or "req", clear_at=self.clear_at)

        def clear_at(self, frame, R, p, req):
            palm = np.asarray(p) + R @ pl
            asked.extend((frame, tuple(np.round(x, 6)), tuple(np.round((R @ Rl)[:, 0], 6))) for x in palm)
            return np.where(palm[:, 0] > 0.5, -0.002, 0.004)          # the neighbour stands beyond x 0.5
    monkeypatch.setattr(NB, "_Look", Look)
    monkeypatch.setattr(NB.MINE, "finder", lambda ses: NSP(b={"palms": {s: (f"{s}_hand_palm_link", None) for s in ("left", "right")}, "torso": ["t"], "arms": {"left": ["l"], "right": ["r"]}}))
    ses = NSP(qdict=lambda: {})
    root, F = ("here", NB.rz(math.pi / 2), np.array([1.0, 2.0, 0.0])), {}
    goal = lambda i, **at: {"id": i, "hands": {s: {"R": root[1] @ NB.rz(0.7), "p": root[1] @ np.array(p) + root[2], "fingers": F} for s, p in at.items()}}
    gs = [goal("a", left=(0.4, 0, 1)), goal("b", left=(0.6, 0, 1)), goal("c", left=(0.4, 0, 1), right=(0.6, 0, 1)), goal("d", left=(0.3, 0, 1), right=(0.4, 0, 1))]
    info = {}
    assert [g["id"] for g in NB.hand_alone(ses, gs, root, (), 0.004, info)] == ["a", "d"] and info["hand_fits"] == 2 and info["hand_best_mm"]["b"] == -2.0
    assert {a[0] for a in asked} == {7, 9} and (7, (0.4, 0.0, 1.0), tuple(np.round(NB.rz(0.7)[:, 0], 6))) in asked
    assert np.allclose(reqs[0], [[NB.GAP_ITEM_M - 0.001, 0.003, -1.0]] * 2)


def test_where_nothing_has_the_usual_air_less_serves_and_the_record_says_so(monkeypatch):
    asked, have, room = [], {}, [0.004]
    monkeypatch.setattr(NB, "hand_alone", lambda ses, goals, root, of, gap_m, info=None: asked.append(gap_m) or [g for g in goals if gap_m <= room[0]])
    monkeypatch.setattr(NB.MINE, "finder", lambda ses: None)
    monkeypatch.setattr(NB, "_at_root", lambda ses, fin, now, sides, gs, root, of, back_m, other, info, way_out, gap_m, tight=None: asked.append((root[0], gap_m, tight)) or [{"cost": c, "air_m": a, "root": root} for c, a in have.get(root[0], [])])
    g, roots, ses = [{"id": "a", "hands": {"left": {"fingers": {}}}}], [(r, None, None) for r in "xyz"], NSP(qdict=lambda: {})
    t, info = NB.GAP_TIGHT_M, {}
    assert NB.postures(ses, g, roots, info=info) == [] and asked == [t, 0.004] + [(r, 0.004, t) for r in "xyz"] and "gap_m" not in info
    have["x"], info = [(1, t)] * 9, {}                                 # narrow ones do not end the search ...
    asked.clear()
    assert {c["air_m"] for c in NB.postures(ses, g, roots, info=info)} == {t} and len(asked) == 5 and info["gap_m"] == t
    have["y"], info = [(2, 0.004)] * 6, {}                             # ... and serve no more when a place with the usual air is found
    asked.clear()
    got = NB.postures(ses, g, roots, info=info)
    assert len(got) == 6 and {c["root"][0] for c in got} == {"y"} and len(asked) == 4 and "gap_m" not in info
    room[0], info = 0.001, {}                                          # no hand pose has the usual air at all: the first place with enough narrow ones is taken
    asked.clear()
    assert len(NB.postures(ses, g, roots, info=info)) == 9 and asked == [t, 0.004, ("x", t, t)] and info["gap_m"] == t
    asked.clear()
    NB.postures(ses, g, roots[:1], info={}, gap_m=0.0002)
    assert asked == [0.0002, ("x", 0.0002, 0.0002)]                  # (what is asked for more tightly from the start stays as it is)


def test_from_one_place_a_posture_with_the_usual_air_goes_before_a_tight_one(monkeypatch):
    """"as it is" has only a tight one, "tucked" one with 5 mm: that one is taken; with neither, the nearest miss is written down."""
    gaps, other = {}, S.TUCKED_ARM_RAD["right"]
    arms = {s: [f"{s}_{i}" for i in range(len(other))] for s in ("left", "right")}
    b = {"tree": None, "limits": defaultdict(lambda: (-3.0, 3.0)), "torso": list(S.COLUMN_JOINTS), "arms": arms, "cost": {}, "seeds": [{}, {}, {}], "palms": {s: (f"{s}_palm", None) for s in arms}}
    monkeypatch.setattr(NB.AR, "Moving", lambda *a: NSP(solve=lambda X0, *a, **k: (X0, np.ones(len(X0), bool))))
    monkeypatch.setattr(NB, "_Look", lambda ses, fin, joints, qq, root, of: NSP(gaps=lambda X: (np.full(len(X), 0.01), np.full(len(X), gaps["tucked" if qq["right_0"] == other[0] else "as it is"]), [(0, 0)] * len(X)), what=lambda x: "a wall"))
    monkeypatch.setattr(NB, "_with_way_out", lambda ses, look, rows, a, o, joints, q, root, how, back_m, info, way_out, gap_m: [{"how": how, "gap": gap_m}])
    now = {n: 9.0 for n in list(S.COLUMN_JOINTS) + arms["left"] + arms["right"]}
    goal = {"id": "a", "turn": 0, "hands": {"left": {"p": np.array([0.5, 0.0, 1.0]), "R": np.eye(3), "fingers": {}}}}

    def at(tight, **g):
        gaps.update({k.replace("_", " "): v for k, v in g.items()})
        info = {"ik": 0, "near": {}}
        return NB._at_root(None, NSP(b=b), now, ("left",), [goal], ("here", np.eye(3), np.zeros(3)), (), 0.05, ("as it is", "tucked"), info, True, 0.004, tight), info
    t = NB.GAP_TIGHT_M
    assert at(t, as_it_is=0.001, tucked=0.005)[0] == [{"how": "tucked", "gap": 0.004, "air_m": 0.004}]
    assert at(t, as_it_is=0.001, tucked=0.001)[0] == [{"how": "as it is", "gap": t, "air_m": t}]
    got, info = at(None, as_it_is=0.001, tucked=0.001)
    assert got == [] and len(info["near"]) == 2                      # no less air asked for: refused, as before
    got, info = at(t, as_it_is=0.0001, tucked=0.0002)
    assert got == [] and len(info["near"]) == 2
