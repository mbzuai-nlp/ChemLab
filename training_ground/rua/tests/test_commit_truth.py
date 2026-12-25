"""12-12 (rua/CONTRACT.md amendment CT): the commit tells the text world what physically is - pure logic, no Isaac, no model."""
import json
import types

import pytest

from robot_harness.executors import rua as R
from rua.isaac import checks as CH


def body(cid, *, loc=None, pos=(0.5, 0.2, 0.9), tilt=0.0, held=False, floor=False, near=None, nearest=None):
    return {"scene": cid, "container": cid, "loc": loc, "text": "", "pos": list(pos), "tilt_deg": tilt, "held": held,
            "lying": (not held) and tilt > 45.0, "on_floor": floor, "near": near, "nearest_any": nearest}


PAD1 = {"place": "bench_pad", "position": "P1"}
PAD2 = {"place": "bench_pad", "position": "P2"}


# ------------------------------------------------------------------------------------------------ sync_plan (12-13: physics is the truth)
def test_held_item_fell_on_bench_is_recorded_loose_where_it_lies_and_toppled_once():
    pre = {"a": body("a", held=True, pos=(0.5, 0.2, 1.10))}
    post = {"a": body("a", pos=(0.52, 0.21, 0.87), tilt=88.0, near={"loc": PAD1, "key": "bench_pad:P1", "d_mm": 40.0, "dz_mm": 13.0})}
    sp = R.sync_plan({"a": {"robot": "gripper"}}, "a", pre, post, station_of=lambda loc: "bench")
    t = sp["containers"]["a"]["toppled"]
    assert t["quiet_if_nothing_lost"] is True
    L = t["location"]["loose"]
    assert L["xyz"] == [0.52, 0.21, 0.87] and L["near"] == "bench_pad:P1" and L["near_m"] == 0.04 and L["surface"] == "bench"
    assert L["station"] == "bench" and L["inside_instrument"] is None
    assert "a lies on its side" in sp["facts"][0] and "40 mm from bench_pad:P1" in sp["facts"][0]
    assert sp["unexpressed"] == []                       # nothing is left unsaid: the record has a loose place and a posture
    # the record already has it lying loose right there: nothing to tell again (no second spill)
    sp2 = R.sync_plan({"a": {"place": "loose_bench", "position": "L1"}}, None, post, post,
                      info={"a": {"posture": "lying", "rest": {"xyz": [0.52, 0.21, 0.87]}}})
    assert sp2["containers"] == {} and sp2["facts"] == []


def test_a_body_close_to_an_instrument_slot_is_recorded_at_that_instrument():
    slot = {"instrument": "tuttnauer_3870elvd", "slot": "basket:1"}
    pre = {"a": body("a", held=True)}
    post = {"a": body("a", pos=(0.6, 0.1, 0.35), tilt=90.0, near={"loc": slot, "key": "tuttnauer_3870elvd:basket:1", "d_mm": 60.0, "dz_mm": 5.0})}
    sp = R.sync_plan({"a": {"robot": "gripper"}}, "a", pre, post)
    L = sp["containers"]["a"]["toppled"]["location"]["loose"]
    assert L["inside_instrument"] == "tuttnauer_3870elvd" and L["slot"] == "basket:1" and L["surface"] == "instrument"
    far = {"a": body("a", pos=(0.6, 0.1, 0.35), near={"loc": slot, "key": "k", "d_mm": 200.0, "dz_mm": 5.0})}
    L2 = R.sync_plan({"a": {"robot": "gripper"}}, "a", pre, far)["containers"]["a"]["location"]["loose"]
    assert L2["inside_instrument"] is None and L2["surface"] == "bench"


def test_wrong_item_in_hand_and_the_text_held_one_is_set_down():
    pre = {"a": body("a", loc=PAD1), "b": body("b", held=True)}
    post = {"a": body("a", held=True), "b": body("b", loc=PAD2)}
    sp = R.sync_plan({"a": PAD1, "b": {"robot": "gripper"}}, "b", pre, post)
    assert sp["containers"]["a"] == {"location": {"robot": "gripper"}}
    assert sp["containers"]["b"] == {"location": PAD2}


def test_a_place_another_container_leaves_in_the_same_plan_counts_as_free():
    seen = {}

    def expressible(cid, loc, leaving=()):
        seen[cid] = set(leaving)
        return True if "a" in leaving else "a is recorded at bench_pad:P1 already"
    pre = {"a": body("a", loc=PAD1), "b": body("b", loc=PAD2)}
    post = {"a": body("a", pos=(0.9, 0.5, 0.03), tilt=90.0, floor=True), "b": body("b", loc=PAD1)}
    sp = R.sync_plan({"a": PAD1, "b": PAD2}, None, pre, post, expressible=expressible)
    assert seen["b"] == {"a"}
    assert list(sp["containers"]) == ["a", "b"]          # the one that leaves first, then the one that takes its place
    assert sp["containers"]["b"] == {"location": PAD1}


def test_knocked_over_in_place_is_toppled_and_a_fall_to_the_floor_carries_its_height():
    pre = {"a": body("a", loc=PAD1, pos=(0.5, 0.2, 0.86)), "b": body("b", loc=PAD2, pos=(0.6, 0.2, 0.86))}
    post = {"a": body("a", loc=PAD1, pos=(0.51, 0.2, 0.88), tilt=80.0), "b": body("b", pos=(0.9, 0.5, 0.03), tilt=90.0, floor=True)}
    sp = R.sync_plan({"a": PAD1, "b": PAD2}, None, pre, post)
    assert sp["containers"]["a"] == {"toppled": {"quiet_if_nothing_lost": True}}   # it stays at its place: only the posture
    assert sp["containers"]["b"]["fall"] == pytest.approx(0.83)
    assert set(sp["changed"]) == {"a", "b"}


def test_a_container_that_stands_again_is_recorded_upright():
    b = {"a": body("a", loc=PAD1)}
    sp = R.sync_plan({"a": PAD1}, None, b, b, info={"a": {"posture": "lying"}})
    assert sp["containers"] == {"a": {"posture": "upright"}}


def test_loose_with_no_place_near_is_recorded_loose_never_the_floor():
    pre = {"a": body("a", loc=PAD1)}
    post = {"a": body("a", pos=(1.2, 0.9, 1.16), tilt=90.0, nearest={"loc": PAD2, "key": "bench_pad:P2", "d_mm": 420.0, "dz_mm": 300.0})}
    sp = R.sync_plan({"a": PAD1}, None, pre, post)
    L = sp["containers"]["a"]["toppled"]["location"]["loose"]
    assert L["surface"] == "other" and L["near"] == "bench_pad:P2" and L["xyz"] == [1.2, 0.9, 1.16]


def test_a_named_place_the_record_cannot_take_is_recorded_loose_there_with_the_reason():
    slot = {"instrument": "milestone_dma80", "slot": "pos_4"}
    pre = {"a": body("a", held=True)}
    post = {"a": body("a", loc=slot, near=None)}
    sp = R.sync_plan({"a": {"robot": "gripper"}}, "a", pre, post, expressible=lambda c, l, lv=(): "the dust cover is closed")
    L = sp["containers"]["a"]["location"]["loose"]
    assert "milestone_dma80:pos_4" in L["note"] and "the dust cover is closed" in L["note"]
    assert sp["unexpressed"][0]["why"] == "the dust cover is closed"


def test_ok_verbs_skip_their_own_container_and_agreeing_bodies_change_nothing():
    pre = {"a": body("a", loc=PAD1), "b": body("b", loc=PAD2)}
    post = {"a": body("a", held=True), "b": body("b", loc=PAD2)}
    sp = R.sync_plan({"a": PAD1, "b": PAD2}, None, pre, post, skip={"a"})
    assert sp["containers"] == {} and sp["facts"] == [] and sp["disagree"] == []


# ------------------------------------------------------------------------------------------------ instrument parts
def test_a_part_off_the_runtime_is_recorded_through_its_writer_or_goes_back_by_the_drive():
    off = [{"instrument": "mt_xpr204e", "joint": "door_top_joint", "value": 0.032, "was": 0.0, "state": "door.top.opening_m",
            "runtime": 0.0, "scale": 1.0, "offset": 0.0},
           {"instrument": "ika_c6000", "joint": "cover_shell_joint", "value": 0.05, "state": "lift.position_m", "runtime": 0.195},
           {"instrument": "binder_fd056", "joint": "door_joint", "value": 0.3, "state": "door.angle_rad", "runtime": 0.0}]
    writers = {"mt_xpr204e": {"door.top.opening_m": {"capability": "scene.set_door", "arg": "opening_m", "fixed": {"side": "top"}}},
               "binder_fd056": {"door.angle_rad": {"capability": "door.set", "arg": "angle_rad", "fixed": {}}}}

    def call_for(iid, w, v, sc, of, rg=None):
        return {"instrument": iid, "capability": w["capability"], "arguments": dict(w["fixed"], **{w["arg"]: round((v - of) / sc, 4)})}
    calls, facts, back = R.part_plan(off, writers, call_for=call_for, own=[("binder_fd056", "door_joint")])
    assert calls == [{"instrument": "mt_xpr204e", "capability": "scene.set_door", "arguments": {"side": "top", "opening_m": 0.032},
                      "principal": "evaluator"}]
    assert "door_top_joint of mt_xpr204e stands at 0.032" in facts[0] and "it was at 0.000" in facts[0]
    assert back == [{"instrument": "ika_c6000", "joint": "cover_shell_joint", "value": 0.05, "runtime": 0.195}]   # no writer: the drive
    lines = R.back_facts([{"instrument": "ika_c6000", "joint": "cover_shell_joint", "was": 0.05, "now": 0.195}], "before this action ")
    assert lines == ["before this action joint cover_shell_joint of ika_c6000 had been pushed to 0.050; the instrument's own drive "
                     "moved it back to 0.195"]


def test_joints_moved_and_off_runtime():
    pre = {"i": {"d": {"value": 0.0, "runtime": 0.0}, "own": {"value": 0.0}}}
    now = {"i": {"d": {"value": 0.032, "runtime": 0.0, "state": "s", "scale": 2.0, "offset": 0.1}, "own": {"value": 0.1}}}
    m = CH.joints_moved(pre, now, own=[("i", "own")])
    assert [x["joint"] for x in m] == ["d"] and m[0]["agrees"] is False
    o = CH.joints_off_runtime(now)[0]
    assert o["joint"] == "d" and o["scale"] == 2.0 and o["offset"] == 0.1


# ------------------------------------------------------------------------------------------------ check_place codes
class _Inner:
    def __init__(self, loc, pos, tilt):
        self._w = (loc, "elsewhere", {"tilt_deg": tilt}) if loc != {"robot": "gripper"} else (loc, "in the robot gripper", {})
        self._p = pos
        self.scene = types.SimpleNamespace(containers={"a": "a"}, cid_of={}, target=lambda to, cid: None)

    def where(self, n):
        return self._w

    def pose(self, n):
        return self._p, (0, 0, 0, 1)


@pytest.mark.parametrize("loc,pos,tilt,code", [
    (None, (0.5, 0.2, 0.05), 90.0, "DROPPED"),          # on the floor
    (None, (0.5, 0.2, 0.87), 88.0, "TOPPLED"),          # lying on the bench top: not the floor (1212_1523: 'floor' whatever the height)
    (None, (0.6, -0.8, 0.88), 15.3, "MISPLACED"),       # on the balance pan 11 mm off, tilted 15 deg
    (None, (-23.5, -27.5, 1.162), 30.0, "MISPLACED"),   # on top of an instrument
    ({"robot": "gripper"}, (0.5, 0.2, 1.0), 0.0, "STILL_HELD"),
])
def test_check_place_codes_say_what_is_physically_true(loc, pos, tilt, code):
    r = CH.check_place(_Inner(loc, pos, tilt), {"container": "a", "plan": {"to": {"instrument": "mt_xpr204e", "slot": "pan"}}})
    assert r["code"] == code


# ------------------------------------------------------------------------------------------------ the RUA's own words
def test_rua_statement_reads_the_done_note_then_the_last_reply(tmp_path):
    assert R.rua_statement(None, None, [{"action": {"control": "done", "note": "91 strokes  need 182 actuations"}}]) == "91 strokes need 182 actuations"
    tr = {"transcript": [{"kind": "reply", "turn": 1, "text": "This step can't be done: 91 strokes need 182 primitives, the cap is 60.\n\n```python\ndone()\n```"}]}
    (tmp_path / "t__9048__scrape.json").write_text(json.dumps(tr))
    s = R.rua_statement(str(tmp_path), "t/9048/scrape", [{"action": {"control": "done", "note": ""}}])
    assert s.startswith("This step can't be done: 91 strokes") and "```" not in s


# ------------------------------------------------------------------------------------------------ _commit end to end (fakes)
class _C:
    def __init__(self, cid, loc):
        self.id, self.location, self.type_id, self.info = cid, dict(loc), "t", {}


class _World:
    def __init__(self, conts, holding=None, station="bench"):
        self.containers = {c.id: c for c in conts}
        self.robot = types.SimpleNamespace(holding=holding, station=station)
        self.places = {"bench_pad": {"positions": ["P1", "P2"], "station": "bench"}}
        self.bridges = {}

    def occupant(self, loc):
        for c in self.containers.values():
            if c.location.get("place") == loc.get("place") and c.location.get("position") == loc.get("position"):
                return c
        return None


def _executor(monkeypatch, post):
    ex = R.RuaExecutor(policy="session", session="isaac", rows_path="/dev/null")
    ex.inner = types.SimpleNamespace(queue=None, scene=object())
    ex.task_id, ex.verbs, ex.ep_dir = "t", [], None
    monkeypatch.setattr(ex, "_phys_read", lambda world, settle=False: post)
    ex.noted = []
    monkeypatch.setattr(ex, "_note_ok", lambda world, eff: ex.noted.append(eff))
    return ex


def _ctx(world, plan=None):
    return types.SimpleNamespace(world=world, plan=plan or {}, instrument="mt_xpr204e", holding=world.robot.holding)


def test_commit_press_that_dropped_the_held_item_tells_the_text_world(monkeypatch):
    w = _World([_C("boat", {"robot": "gripper"})], holding="boat")
    pre = {"bodies": {"boat": body("boat", held=True, pos=(0.6, -0.8, 1.2))}, "joints": {}}
    post = {"bodies": {"boat": body("boat", pos=(0.74, -0.82, 0.857), near={"loc": PAD1, "key": "bench_pad:P1", "d_mm": 60.0, "dz_mm": 5.0})},
            "joints": {}}
    ex = _executor(monkeypatch, post)
    rec = {"end": "done", "readout": {"success": False, "code": "KNOCKED", "key": "door_left", "instrument": "mt_xpr204e",
                                      "post": {"pressed": False}, "collateral": [{"container": "boat"}]},
           "primitives": [], "primitive_counts": {"press": 2, "done": 1}, "sim_s": 3.0, "phys_pre": pre}
    row = {"verb_class": "press", "instrument": "mt_xpr204e", "gesture": {"key": "door_left"}}
    res = ex._commit("instrument", ["mt_xpr204e", "before"], _ctx(w), row, rec)
    assert res.status == "KNOCKED"                       # the press's own read-out code (its key was not pressed)
    L = res.world_delta["containers"]["boat"]["location"]["loose"]
    assert L["near"] == "bench_pad:P1" and L["near_m"] == 0.06 and L["xyz"] == [0.74, -0.82, 0.857]
    assert "Physically now: boat stands upright on a surface" in res.message and "60 mm from bench_pad:P1" in res.message
    assert "nothing moved" not in res.message


def test_commit_pick_that_knocked_a_neighbour_is_still_a_pick_and_the_neighbour_is_recorded(monkeypatch):
    w = _World([_C("a", PAD1), _C("b", PAD2)])
    pre = {"bodies": {"a": body("a", loc=PAD1), "b": body("b", loc=PAD2)}, "joints": {}}
    post = {"bodies": {"a": body("a", held=True), "b": body("b", loc=PAD2, tilt=85.0)}, "joints": {}}
    ex = _executor(monkeypatch, post)
    rec = {"end": "done", "readout": {"success": False, "code": "KNOCKED", "collateral": [{"container": "b"}]}, "primitives": [],
           "primitive_counts": {"move": 3, "done": 1}, "phys_pre": pre}
    res = ex._commit("pick", ["a"], _ctx(w, {"container": "a", "from": PAD1}), {"verb_class": "pick"}, rec)
    assert res.ok and res.world_delta is None            # the pick's own goal is met: a is in the hand (the text world's own effect)
    assert ex.noted == [{"containers": {"b": {"toppled": {"quiet_if_nothing_lost": True}}}}]
    assert res.details["sync"]["applied"] is True and "b lies at bench_pad:P2" in res.details["sync"]["facts"][0]


def test_commit_failed_pick_records_everything_that_is_not_where_the_record_has_it(monkeypatch):
    w = _World([_C("a", PAD1), _C("b", PAD2)])
    pre = {"bodies": {"a": body("a", loc=PAD1), "b": body("b", loc=PAD2)}, "joints": {}}
    post = {"bodies": {"a": body("a", loc=PAD1, tilt=80.0), "b": body("b", held=True)}, "joints": {}}
    ex = _executor(monkeypatch, post)
    rec = {"end": "done", "readout": {"success": False, "code": "PICK_FAILED"}, "primitives": [], "primitive_counts": {"move": 3, "done": 1},
           "phys_pre": pre}
    res = ex._commit("pick", ["a"], _ctx(w, {"container": "a", "from": PAD1}), {"verb_class": "pick"}, rec)
    assert res.status == "PICK_FAILED" and ex.noted == []
    assert res.world_delta["containers"] == {"a": {"toppled": {"quiet_if_nothing_lost": True}}, "b": {"location": {"robot": "gripper"}}}
    assert "a lies at bench_pad:P1" in res.message and "b is in the gripper" in res.message


def test_commit_abstention_passes_the_rua_reason(monkeypatch, tmp_path):
    w = _World([_C("src", PAD1)])
    pre = {"bodies": {"src": body("src", loc=PAD1)}, "joints": {}}
    ex = _executor(monkeypatch, pre)
    tr = {"transcript": [{"kind": "reply", "text": "91 strokes need at least 182 primitives; the cap is 60.\n```python\ndone()\n```"}]}
    (tmp_path / "t__9048__scrape.json").write_text(json.dumps(tr))
    rec = {"end": "done", "readout": {"success": False, "code": "TOOL_NOT_TAKEN", "strokes_needed": 91, "strokes_done": 0, "tool": "spatula",
                                      "tool_docked": True}, "primitives": [{"action": {"control": "done", "note": ""}}],
           "primitive_counts": {"done": 1}, "phys_pre": pre, "verb_dir": str(tmp_path), "step_id": "t/9048/scrape"}
    res = ex._commit("scrape", [], _ctx(w, {"container": "src"}), {"verb_class": "scrape"}, rec)
    assert res.status == "TOOL_NOT_TAKEN" and res.world_delta is None
    assert "strokes done 0 of 91" in res.message and "on its dock" in res.message
    assert 'gave as its reason: "91 strokes need at least 182 primitives; the cap is 60."' in res.message
    assert "Nothing else moved." in res.message


def test_commit_ok_place_applies_nothing_extra(monkeypatch):
    w = _World([_C("a", {"robot": "gripper"})], holding="a")
    pre = {"bodies": {"a": body("a", held=True)}, "joints": {}}
    post = {"bodies": {"a": body("a", loc=PAD1)}, "joints": {}}
    ex = _executor(monkeypatch, post)
    rec = {"end": "done", "readout": {"success": True, "code": "OK", "collateral": []}, "primitives": [], "primitive_counts": {}, "phys_pre": pre}
    res = ex._commit("place", ["bench_pad:P1"], _ctx(w, {"container": "a", "to": PAD1}), {"verb_class": "place", "held": "a"}, rec)
    assert res.ok and res.world_delta is None and res.details["sync"]["disagree"] == [] and ex.noted == []


def test_expressible_follows_the_text_worlds_own_conditions():
    w = _World([_C("a", PAD1), _C("b", PAD2)])
    f = R.RuaExecutor._expressible(w)
    assert f("a", PAD1) is True
    # probe 1212_2040_ct (l4_ed_desalt_1): a position the record has taken leaves the container where it was -> reported, not applied
    assert f("a", {"place": "bench_pad", "position": "P2"}) == "b is recorded at bench_pad:P2 already"
    assert f("a", {"place": "bench_pad"}) is True                          # no position asked: the first free one (P1: a itself)
    assert "no place" in f("a", {"place": "nowhere", "position": "X"})
    b = types.SimpleNamespace(slots={"pos_4": {}}, check_place=lambda c, s: (_ for _ in ()).throw(RuntimeError("COVER_CLOSED")))
    w.bridges = {"milestone_dma80": b}
    assert "COVER_CLOSED" in f("a", {"instrument": "milestone_dma80", "slot": "pos_4"})


def test_physical_account_lines():
    assert "pressed" in R.physical_account("press", {"key": "k", "instrument": "i", "post": {"pressed": False}, "keys_missing": ["k2"]})
    assert "door_joint of binder_fd056 now at 0.0000" in R.physical_account("door", {"joint": "door_joint", "instrument": "binder_fd056",
                                                                                      "value": 0.0, "goal": 1.57, "tol": 0.05, "start": 0.0})
    assert "the cap is on its thread" in R.physical_account("uncap", {"cap_on": True, "container": "c", "container_tilt_deg": 89.0})


# ------------------------------------------------------------------------------------------------ probe stand-in + preflight (no host)


def test_knobs_are_not_parts_and_unexpressed_is_said_once_per_fact():
    assert CH._is_part("door_top_joint") and CH._is_part("dust_cover_joint")
    assert not CH._is_part("knob_voltage_joint") and not CH._is_part("door_key_joint")
    u = [{"container": "a", "physical": "a lies on its side", "why": "w1"}, {"container": "a", "physical": "a lies on its side", "why": "w2"},
         {"instrument": "i", "joint": "lid_joint", "physical": 0.5, "why": "no capability"}]
    assert R.unexpressed_text(u) == "a lies on its side (w1; w2); joint lid_joint of i at 0.5 (no capability)"


def test_ok_verb_records_what_else_moved_and_stays_ok(monkeypatch):
    w = _World([_C("a", PAD1), _C("b", PAD2)])
    pre = {"bodies": {"a": body("a", loc=PAD1), "b": body("b", loc=PAD2)}, "joints": {}}
    post = {"bodies": {"a": body("a", loc=PAD1), "b": body("b", loc={"place": "bench_pad", "position": "P3"})}, "joints": {}}
    w.places["bench_pad"]["positions"].append("P3")
    ex = _executor(monkeypatch, post)
    rec = {"end": "done", "readout": {"success": True, "code": "OK", "station": "bench"}, "primitives": [], "primitive_counts": {},
           "phys_pre": pre, "catch_up": ["before this action joint lid_joint of x had been pushed to 0.050; the instrument's own drive "
                                         "moved it back to 0.195"]}
    res = ex._commit("goto", ["bench"], _ctx(w), {"verb_class": "base"}, rec)
    assert res.ok and res.world_delta is None
    assert ex.noted[0]["containers"] == {"b": {"location": {"place": "bench_pad", "position": "P3"}}}
    assert ex.noted[0]["facts"][0].startswith("before this action joint lid_joint of x")


def test_ok_verb_during_which_another_container_fell_stays_ok_and_the_fall_is_recorded(monkeypatch):
    w = _World([_C("a", PAD1), _C("b", PAD2)])
    pre = {"bodies": {"a": body("a", loc=PAD1), "b": body("b", loc=PAD2, pos=(0.6, 0.2, 0.86))}, "joints": {}}
    post = {"bodies": {"a": body("a", loc=PAD1), "b": body("b", pos=(0.7, 0.4, 0.05), tilt=90.0, floor=True)}, "joints": {}}
    ex = _executor(monkeypatch, post)
    rec = {"end": "done", "readout": {"success": True, "code": "OK", "station": "bench"}, "primitives": [], "primitive_counts": {"base": 1},
           "phys_pre": pre}
    res = ex._commit("goto", ["bench"], _ctx(w), {"verb_class": "base"}, rec)
    assert res.ok and "fall" not in json.dumps(ex.noted)       # the fall became chemlab's own kind (dropped / broken)
    assert set(ex.noted[0]["containers"]) == {"b"}
    sub = ex.noted[0]["containers"]["b"]
    assert "broken" in sub or sub["dropped"]["quiet_if_nothing_lost"] is True


def test_a_verb_that_met_its_own_goal_is_ok_even_when_the_read_out_says_knocked(monkeypatch):
    w = _World([_C("a", PAD1), _C("b", PAD2)])
    pre = {"bodies": {"a": body("a", loc=PAD1), "b": body("b", loc=PAD2)}, "joints": {}}
    post = {"bodies": {"a": body("a", loc=PAD1), "b": body("b", loc=PAD2, tilt=85.0)}, "joints": {}}
    ex = _executor(monkeypatch, post)
    ro = {"success": False, "code": "KNOCKED", "own_success": True, "own_code": "OK", "joint": "door_joint", "instrument": "i",
          "value": 1.5, "goal": 1.5, "collateral": [{"container": "b"}]}
    rec = {"end": "done", "readout": ro, "primitives": [], "primitive_counts": {"move": 2}, "phys_pre": pre}
    res = ex._commit("instrument", ["i", "before"], _ctx(w), {"verb_class": "door", "instrument": "i", "gesture": {"joint": "door_joint"}}, rec)
    assert res.ok and ex.noted[0]["containers"]["b"] == {"toppled": {"quiet_if_nothing_lost": True}}
    ro2 = dict(ro, own_success=False, own_code="DOOR_SHORT")
    res2 = ex._commit("instrument", ["i", "before"], _ctx(w), {"verb_class": "door", "instrument": "i", "gesture": {"joint": "door_joint"}},
                      dict(rec, readout=ro2))
    assert res2.status == "DOOR_SHORT" and "b lies at bench_pad:P2" in res2.message
    res3 = ex._commit("instrument", ["i", "before"], _ctx(w), {"verb_class": "door"}, dict(rec, readout=dict(ro, diverged="nan", code="DIVERGED")))
    assert res3.status == "DIVERGED"


def test_a_door_past_its_goal_is_over_not_short():
    assert CH.door_code(1.275, 0.448, 1.2, 0.06) == "DOOR_OVER"
    assert CH.door_code(0.077, 0.0, 1.8, 0.06) == "DOOR_SHORT"
    assert CH.door_code(0.2, 0.6, 0.3, 0.06) == "DOOR_OVER"          # closing: past the goal on the closing side
    assert CH.door_code(None, 0.0, 1.0, 0.06) == "DOOR_SHORT"


def test_a_bool_part_pushed_part_way_is_recorded_only_when_its_side_changed():
    # a lid whose runtime state is a bool (open = upper limit 1.2): pushed to 0.9 it is still on the open side -> the drive takes it
    # back; pushed to 0.2 it is on the closed side -> the runtime is told (closed)
    w = {"lid.open": {"kind": "bool", "capability": "lid.set", "arg": "open", "fixed": {}}}

    def call_for(iid, wr, v, sc, of, rg=None):
        lo, hi = rg
        return {"instrument": iid, "capability": wr["capability"], "arguments": {wr["arg"]: (v - lo) / (hi - lo) > 0.5}}
    row = {"instrument": "ac", "joint": "lid_joint", "state": "lid.open", "runtime": 1.2, "runtime_bool": True, "range": [0.0, 1.2],
           "runtime_kind": "bool"}
    calls, facts, back = R.part_plan([dict(row, value=0.9)], {"ac": w}, call_for=call_for)
    assert calls == [] and [b["joint"] for b in back] == ["lid_joint"]
    calls, facts, back = R.part_plan([dict(row, value=0.2)], {"ac": w}, call_for=call_for)
    assert back == [] and calls[0]["arguments"] == {"open": False} and calls[0]["principal"] == "evaluator"


def test_joints_off_runtime_uses_the_sync_tolerance_of_bool_parts():
    js = {"ac": {"lid_joint": {"value": 1.17, "state": "lid.open", "runtime": 1.2, "runtime_kind": "bool", "tol": 0.06, "range": [0.0, 1.2],
                               "runtime_bool": True},
                 "door_joint": {"value": 0.05, "state": "door.m", "runtime": 0.0}}}
    off = CH.joints_off_runtime(js)
    assert [o["joint"] for o in off] == ["door_joint"]
    js["ac"]["lid_joint"]["value"] = 0.9
    off = CH.joints_off_runtime(js)
    assert {o["joint"]: o.get("range") for o in off} == {"lid_joint": [0.0, 1.2], "door_joint": None}


def test_an_item_recorded_on_the_floor_and_lying_there_is_not_knocked_over_again():
    """Round 1213_0823 (l4_pt_btex_1): the dropped vial broke and was recorded at floor_analysis:F1 (no posture record); the drift
    check then planned a 'toppled' for it at every verb start."""
    b = {"a": body("a", pos=(0.9, 0.5, 0.03), tilt=90.0, floor=True)}
    sp = R.sync_plan({"a": {"place": "floor_analysis", "position": "F1"}}, None, b, b, info={"a": {"posture": None}})
    assert sp["containers"] == {} and sp["facts"] == []


def test_a_guard_is_a_part_and_a_knob_is_not():
    assert CH._is_part("guard_joint") and CH._is_part("trap_door_joint") and CH._is_part("latch_joint")
    assert not CH._is_part("knob_guard_joint") and not CH._is_part("stir_bar_joint")


def test_the_thread_count_fact_says_relative_to_the_container():
    from rua.isaac import step_facts as SF
    text = " ".join(SF.count_rule_facts(450.0, 450.0, [], True))
    assert "RELATIVE TO THE CONTAINER" in text and "counts in full" not in text and "cap_container_turned_deg" in text
