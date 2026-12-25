"""12-23: a door that stands ajar when the verb begins (training only: the stages ajar70 / ajar45 / ajar20), and the fridge's own stand (HOST2_DOOR_STANDS5)."""
import contextlib
import json
import math
import sys
import types
from pathlib import Path
from types import SimpleNamespace as NSP

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT)]
from rua.host2.labtask import ajarstart as AJ, assist as A, gate as GT, heldstart as HS, nearstart as HN, stand_clear as ST  # noqa: E402
from rua.rl_lab import nearstart as NR  # noqa: E402
from rua.skills.door import facts as DF, judge as JD, swing as SW  # noqa: E402

D = math.radians
FRIDGE, OVEN, SHUT = "Open the door of fridge_4c to 1.571 rad.", "Open the oven_door of agilent_gc8890b to 1.571 rad.", "Close the door of fridge_4c to 0.000 rad."


# ------------------------------------------------------------------------------------------------ the stand
def test_the_fridge_has_its_own_stand_only_when_asked(monkeypatch):
    b, me = "unitree_g1d_dex3", "HOST2_DOOR_STANDS5"
    for w in json.loads((ROOT / "rua" / "bodies" / b / "door_stands.json").read_text())["by_switch"]:
        monkeypatch.delenv(w, raising=False)
    old = ST.proven(b)
    shut = ST.proven(b, "shut")
    assert old["fridge_4c:door"] == (0.798, -0.622)
    monkeypatch.setenv(me, "1")
    assert ST.proven(b) == {**old, "fridge_4c:door": (0.838, -0.5)}
    assert ST.proven(b, "shut") == shut and ST.proven("no_such_body") == {}


def test_every_row_behind_a_switch_has_its_evidence_and_its_switch_is_offered():
    files = [json.loads(f.read_text()) for f in (ROOT / "rua" / "bodies").glob("*/door_stands.json")]
    from rua.rl_lab import fleet

    up = fleet.start_script()                                  # (in a frozen version: the live repo's, tests/conftest.py)
    for switch, ways in [x for d in files for x in (d.get("by_switch") or {}).items()]:
        assert switch + "=${" + switch + ":-0}" in up and set(ways) <= {"open", "shut", "with"}
        for w, name, e in [(w, *y) for w in ("open", "shut") for y in (ways.get(w) or {}).items()]:      # a leaf that is shut stands out towards the robot, its hinge is further off (gas cabinet 1.028, shown by hand)
            assert name.count(":") == 1 and 0.4 <= e["hinge"][0] <= (1.0 if w == "open" else 1.1) and abs(e["hinge"][1]) <= 0.7 and e["evidence"]


# ------------------------------------------------------------------------------------------------ which verb begins so
def test_only_a_hinged_part_that_is_to_be_opened():
    assert GT.opened(FRIDGE) == "fridge_4c" and GT.opened(OVEN) == "agilent_gc8890b"
    assert [GT.opened(x) for x in (SHUT, "Open the sash of esco_efa5uduvw to 0.300 m.", "Open the door_top of mt_xpr204e to 0.150 m.", "Pick up thing_1.", None)] == [None] * 5


def test_the_driver_draws_it_by_the_door(tmp_path):
    (tmp_path / "gate").mkdir()
    G = GT.Gate(tmp_path / "gate", tmp_path / "a")
    G.save(round=3)
    f = G.near("T")
    z = {"ajar70": 0.0, "ajar45": 0.0, "ajar20": 0.0}
    (tmp_path / "gate" / "near.json").write_text(json.dumps({"rounds": {"3": {"door": dict(z, ajar45=1.0), "door:agilent_gc8890b": z, "door:fridge_4c": dict(z, ajar70=0.5, ajar45=0.5)}}}))
    ask = lambda s: [f({"k": k, "verb_class": "door", "instruction": s}) for k in range(200)]  # noqa: E731
    x = ask(FRIDGE)
    assert set(x) == {"ajar70", "ajar45"} and 0.35 < x.count("ajar70") / 200 < 0.65
    assert set(ask(OVEN)) == {None} and set(ask(SHUT)) == {None}                         # a door that no longer needs it; a door to be shut
    assert set(ask("Open the door of acids_cabinet to 1.571 rad.")) == {"ajar45"}        # not tried yet: the class's share


def test_the_old_stages_are_drawn_for_every_door_verb_as_before(tmp_path):
    (tmp_path / "gate").mkdir()
    G = GT.Gate(tmp_path / "gate", tmp_path / "a")
    G.save(round=3)
    (tmp_path / "gate" / "near.json").write_text(json.dumps({"rounds": {"3": {"door": {"held": 1.0, "near2": 0.0, "near1": 0.0}}}}))
    assert {G.near("T")({"k": k, "verb_class": "door", "instruction": s}) for k in range(9) for s in (FRIDGE, SHUT)} == {"held"}


# ------------------------------------------------------------------------------------------------ the share, door by door
def rows(tmp, rs):
    d = tmp / "drivers" / "slot1"
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "verbs.jsonl", "a") as f:
        for i, (rnd, text, start, ok) in enumerate(rs):
            f.write(json.dumps({"round": rnd, "key": f"0|{text}", "ep": f"E{rnd}", "n": i, "k": i, "command": 0, "verb_class": "door", "instruction": text, "verdict": {"success": ok, "code": "OK" if ok else "DOOR_SHORT"},
                                "reward": [{"turn": 0, "phi": 0.0}, {"turn": 1, "phi": 1.0 if ok else 0.2}], "turns": 1, "controls": ["move:reached"], "end": "done", **({"start": start} if start else {})}) + "\n")


def test_every_door_gives_its_share_back_by_itself(tmp_path):
    o = NR.plan(tmp_path, 0, "door=0.8", "door=ajar70")
    assert o["rounds"]["0"] == {"door": {"ajar70": 0.8, "ajar45": 0.0, "ajar20": 0.0}}
    rows(tmp_path, [(0, FRIDGE, "ajar70", True)] * 2 + [(0, OVEN, None, True)] * 2 + [(0, SHUT, None, True)] * 40)
    o = NR.plan(tmp_path, 1, "door=0.8", "door=ajar70")
    assert set(o["rounds"]["1"]) == {"door", "door:fridge_4c", "door:agilent_gc8890b"}             # closings are no such door
    rows(tmp_path, [(1, FRIDGE, "ajar70", i < 6) for i in range(10)] + [(1, FRIDGE, None, False)] * 10 + [(1, OVEN, None, i < 5) for i in range(10)] + [(1, SHUT, None, True)] * 40)
    o = NR.plan(tmp_path, 2, "door=0.8", "door=ajar70")["rounds"]["2"]
    assert o["door:fridge_4c"] == {"ajar70": 0.4, "ajar45": 0.4, "ajar20": 0.0}                    # 6 of 10 from 70 deg: half of them go on from 45
    assert o["door:agilent_gc8890b"] == {"ajar70": 0.4, "ajar45": 0.0, "ajar20": 0.0}              # half of its far tries are done: it needs it less
    assert o["door"]["ajar70"] == 0.8                                                               # a door nobody has tried yet
    assert "door:fridge_4c 0.4/0.4/0" in NR.line(json.loads((tmp_path / "gate" / "near.json").read_text()), 2)


def test_only_named_and_only_for_doors():
    assert NR.stage_of("door=ajar45,uncap=held", "door") == "ajar45" and NR.stage_of("door=ajar45,uncap=held", "uncap") == "held" and NR.stage_of("door=ajar45", "pick") == "near2"
    for bad in ("ajar45", "pick=ajar45", "door=ajar50"):
        with pytest.raises(ValueError):
            NR.stage_of(bad, "door")
    assert NR.AJAR == AJ.STAGES == HN.AJAR == GT.AJAR
    s, w = NR.step(None, {}, 0.5, "near2", 0)
    assert {k for k in s if k in NR.STAGES + NR.AJAR} == set(NR.STAGES)                            # the other classes' state as before


# ------------------------------------------------------------------------------------------------ where the leaf goes
def test_where_it_is_set():
    assert AJ.where(0.0, 0.0, D(90), 45.0) == (pytest.approx(D(45)), None)
    assert AJ.where(0.0, 0.0, -D(90), 20.0) == (pytest.approx(-D(20)), None)                       # a leaf that opens the other way
    for shut, v, target, deg, why in ((0.0, D(90), 0.0, 45.0, "shut"), (0.0, 0.0, D(75), 70.0, "75 deg only"), (0.0, D(50), D(90), 45.0, "50 deg already"), (0.0, D(100), D(90), 45.0, "as far open")):
        to, w = AJ.where(shut, v, target, deg)
        assert to is None and why in w


class Leaf:
    """A stand-in for the lab: one leaf; stays (it falls shut otherwise), pushed (by the hands when they come up)."""

    def __init__(self, mp, stays=True, pushed=False, free=1.0, hold=(), moved=(), slide=False):
        self.v, self.log, self.latch = 0.0, [], []
        P = NSP(shut=0.0, slide=slide)
        inner = NSP(hold=self.hold)
        self.stays, self.pushed, self.free = stays, pushed, free
        self.port = NSP(SC=NSP(STATE={"adapter": None}), body=[None, None, "fridge_4c"], _inner=lambda: inner)
        runner = NSP(joint_value=lambda *_a: self.v)
        self.sess = NSP(ctx={"door_v0": 0.0, "door_seen": {"low": 0.0}, "gesture": {"target": D(90), "joint": "j"}, "instrument": "fridge_4c"}, step={"instrument": "fridge_4c", "gesture": {"joint": "j", "target": D(90)}},
                        inner=NSP(attach_gestures=lambda: NSP(runner=runner)), door_latch=NSP(sample=lambda: self.latch.append(self.v)), starts=[])
        self.sess._reward_at = lambda what: self.sess.starts.append((what, self.sess.ctx["door_v0"]))
        me = self

        class Was:
            snap = {}

            def __init__(self, *_a):
                self.v = me.v

            def back(self):
                me.v = self.v
                me.log.append("back")
        mp.setattr(HS, "Before", Was)
        mp.setattr(DF, "moving", lambda s: (P, "fridge_4c", "door", me.v, D(90)))
        mp.setattr(SW, "body_hits", lambda *_a, **_k: None)
        mp.setattr(SW, "free_way", lambda *_a: (me.free, D(52), "chassis"))
        mp.setattr(A, "_Hold", lambda _p: contextlib.nullcontext())
        mp.setattr(A, "_walk_pose", lambda _p: me.log.append("in"))
        mp.setattr(A, "ready_pose", self.up)
        mp.setattr(A, "set_door", self.set)
        mp.setattr(A, "hands_hold", lambda _p: list(hold))
        mp.setattr(A, "disturbed", lambda *_a: list(moved) + ["fridge_4c:j"])

    def hold(self, _s):
        if not self.stays:
            self.v = 0.0

    def up(self, _p):
        self.log.append("up")
        if self.pushed:
            self.v -= D(5)
        return {"arrival": "ready"}

    def set(self, _p, spec):
        self.v = spec["gesture"]["target"]
        self.log.append(f"set {math.degrees(self.v):.0f}")
        return {"ok": True, "unit": "fridge_4c", "joints": {"j": self.v}, "_vals": [self.v]}

    def begin(self, level="ajar45"):
        return HN.begin(self.port, {"verb_class": "door", "instrument": "fridge_4c", "gesture": {"joint": "j", "target": D(90)}}, level, self.sess)


def test_the_arms_come_in_first_and_the_verb_counts_from_there(monkeypatch):
    L = Leaf(monkeypatch)
    r = L.begin()
    assert r["start"] == "ajar45" and r["deg"] == 45.0 and r["arrival"] == "ready"
    assert L.log == ["in", "set 45", "up"] and L.latch[0] == pytest.approx(D(45))                  # its latch saw the open leaf before a step was made
    assert L.sess.ctx["door_v0"] == pytest.approx(D(45)) and L.sess.ctx["door_seen"] == {} and L.sess.starts == [("start", pytest.approx(D(45)))]


def test_nothing_is_paid_for_the_degrees_it_was_given(monkeypatch):
    G = types.ModuleType("matterix_tasks.chemlab_embodied.gestures")                               # (the numbers the judge takes from the lab's own module)
    G.SWING_TOL_RAD, G.SLIDE_TOL_M = 0.06, 0.01
    pkg = types.ModuleType("matterix_tasks.chemlab_embodied")
    pkg.gestures = G
    for n, m in (("matterix_tasks", types.ModuleType("matterix_tasks")), (pkg.__name__, pkg), (G.__name__, G)):
        monkeypatch.setitem(sys.modules, n, m)
    L = Leaf(monkeypatch)
    L.begin("ajar70")
    inner = L.sess.inner
    ctx = dict(L.sess.ctx, gesture={"target": D(90), "joint": "j", "kind": "swing"})
    r = JD.check_door(inner, ctx)
    assert not r["success"] and r["code"] == "DOOR_SHORT" and r["progress"] == 0.0 and r["start"] == pytest.approx(D(70))
    L.v = D(80)
    assert JD.check_door(inner, ctx)["progress"] == pytest.approx(0.5)
    L.v = D(89)
    assert JD.check_door(inner, ctx)["success"]


def test_hands_that_push_it_stay_drawn_in(monkeypatch):
    L = Leaf(monkeypatch, pushed=True)
    r = L.begin()
    assert r["start"] == "ajar45" and r["arrival"] == "tucked" and L.log == ["in", "set 45", "up", "in", "set 45"] and "hands up" in r["tried"][0]


@pytest.mark.parametrize("kw, why, back", [(dict(stays=False), "does not stay", True), (dict(free=0.6), "chassis stands in the leaf's way at 52 deg", True), (dict(hold=["vial_1"]), "holds vial_1", False),
                                           (dict(moved=["vial_2"]), "moved ['vial_2']", True), (dict(slide=True), "slides", False)])
def test_else_it_begins_far_and_all_is_as_before(monkeypatch, kw, why, back):
    L = Leaf(monkeypatch, **kw)
    r = L.begin()
    assert r["start"] == "far" and why in r["why_not"] and L.v == 0.0 and L.sess.ctx["door_v0"] == 0.0 and ("back" in L.log) == back
    if back:
        assert L.sess.starts[-1] == ("start", 0.0)


def test_a_failure_of_the_start_never_costs_the_verb(monkeypatch):
    L = Leaf(monkeypatch)
    monkeypatch.setattr(A, "set_door", lambda *_a: 1 / 0)
    r = L.begin()
    assert r["start"] == "far" and "ZeroDivisionError" in r["why_not"] and L.log[-1] == "back"
