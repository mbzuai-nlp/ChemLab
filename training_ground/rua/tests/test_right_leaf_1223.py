"""(HOST2_RIGHT_LEAF, rua/host2/labtask/leaves.py): a cupboard with two leaves is opened and shut leaf by leaf where the task's things stand behind both.  No simulator."""
from rua.tests.start_default import live_lists, stands      # 0 in the live repo, a frozen version's own value there
import json
import re
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
ROOM = ROOT / "rua/host2/checks/room"
SENS, U, GC = "l6_lab4_sensitiser_qc_photoox", "flammables_cabinet", "gas_cabinet_flammable"


def verbs(name):
    return [v for c in json.loads((ROOM / name).read_text())["commands"] for v in c.get("verbs") or []]


def test_the_switch_and_the_units(monkeypatch):
    from rua.host2.labtask import executor as EX, leaves as LV, run as LR
    monkeypatch.delenv("HOST2_RIGHT_LEAF", raising=False)
    assert not LV.on() and LV.units(SENS) == frozenset() and LV.units(SENS, "1") == {U} and LV.units("l6_lab3_calcination", "1") == frozenset()
    monkeypatch.setenv("HOST2_RIGHT_LEAF", "1")
    assert LV.units(SENS) == {U} and LV.units(SENS, "0") == frozenset()
    monkeypatch.delenv("HOST2_RIGHT_LEAF")
    for h, want in (({"right_leaf": "1"}, {U}), ({"hand_parts": "1"}, set()), ({}, set())):             # the simulator's word holds for its driver
        r = LR.HostRunner(types.SimpleNamespace(get=lambda _p, h=h: h), lambda s: None)
        r.start = lambda *_a: {}
        ex = EX.LabTaskExecutor(runner=r)
        ex.start_episode(SENS, None, None, {})
        assert ex.ex.leaves == want
    assert stands("HOST2_RIGHT_LEAF")


def test_one_command_two_verbs_each_with_its_own_joint():
    from rua.host2.labtask import assist as AS, doable as DB, executor as EX, expand as EXP, scene_port as SP
    out = {}
    for leaves in ((), (U,)):
        ex = EXP.Expander(leaves=leaves)
        ex.station, ex._stations_of = U, lambda *_a: [U]
        for verb, deg in (("open-door", 89.5), ("close-door", 0.0)):
            out[(bool(leaves), verb)] = ex.robot_verb(verb, [U], plan={"to_deg": deg})
    one = out[(False, "open-door")]
    assert len(one) == 1 and one[0]["gesture"]["part"] == "door" and one[0]["gesture"]["joint"] is None and one[0]["instruction"] == f"Open the door of {U} to 1.562 rad."      # off: as before
    two, shut = out[(True, "open-door")], out[(True, "close-door")]
    assert [v["instruction"] for v in two] == [f"Open the door_left of {U} to 1.562 rad.", f"Open the door_right of {U} to 1.562 rad."]
    assert [v["instruction"] for v in shut] == [f"Close the door_right of {U} to 0.000 rad.", f"Close the door_left of {U} to 0.000 rad."]
    assert [v["gesture"]["joint"] for v in two + shut] == ["door_left_joint", "door_right_joint", "door_right_joint", "door_left_joint"] and [v["k"] for v in two + shut] == [1, 2, 3, 4]
    d = AS.net(two)["doors"]                                                                             # a stretch put in at once: both leaves, not the last one only
    assert set(d) == {(U, "door_left_joint"), (U, "door_right_joint")}
    assert [SP.part_of(v) for v in shut] == [(f"{U}:door_right", {"open": False}), (f"{U}:door", {"open": False})]
    assert "door_right" not in " ".join(DB.names_of(two[0])[0]) and f"{U}:door" in DB.names_of(two[0])[0] and f"{U}:door" not in DB.names_of(two[1])[0]      # what a hand has shown is the left one
    assert EX.part_of(two[1]) == {"kind": "storage", "unit": U, "read": U}
    assert EX._joint_value({"joint": {"door_left_joint": 0.0, "door_right_joint": 0.9}}) == 0.9          # a leaf that did not shut: the record's door is open


def test_the_judge_reads_the_leaf_it_names(monkeypatch):
    from rua.skills.door import judge as J
    monkeypatch.setattr(J, "tolerance", lambda g: 0.06)                                                  # (its number lives in the simulator's own package)
    q = {"door_left_joint": 1.56, "door_right_joint": 0.0}
    inner = types.SimpleNamespace(attach_gestures=lambda: types.SimpleNamespace(runner=types.SimpleNamespace(joint_value=lambda _i, j: q[j])))
    ctx = lambda j: {"gesture": {"kind": "swing", "part": j[:-6], "joint": j, "target": 1.562}, "instrument": U, "door_v0": 0.0}      # noqa: E731
    assert J.check_door(inner, ctx("door_left_joint"))["success"] and not J.check_door(inner, ctx("door_right_joint"))["success"]


PRESENT = {"lab1_gc_ester": "lab1_gc_ester_verbs_v2.json"}
LISTS = [("lab4_sensitiser_qc_photoox_parts", U, 8), ("lab4_plga_np_size_parts", U, 8), ("lab4_plga_np_size_parts_told", U, 8),
         ("lab2_water_panel_parts", "standards_cabinet", 4),
         ("lab1_gc_ester", GC, 2), ("lab1_gc_ester_tools_hexane", GC, 2), ("lab1_gc_ester_tools_hexane_sampler", GC, 2),
         ("lab5_parr_hydrogenation_parts", GC, 8), ("lab5_parr_hydrogenation_parts_sampler", GC, 8), ("lab5_parr_hydrogenation_parts_vent", GC, 8), ("lab5_parr_hydrogenation_parts_vent_sampler", GC, 8)]


@live_lists
@pytest.mark.parametrize("name, unit, n", LISTS)
def test_the_lists_beside_the_present_ones(name, unit, n):
    a, b = verbs(PRESENT.get(name, name + "_verbs.json")), verbs(name + "_leaves_verbs.json")
    right = [v for v in b if v.get("instrument") == unit and (v.get("gesture") or {}).get("part") == "door_right"]
    left = [v for v in b if v.get("instrument") == unit and (v.get("gesture") or {}).get("part") == "door_left"]
    assert len(right) == len(left) == n and len(b) == len(a) + n and [v["k"] for v in b if "k" in v] == list(range(1, len(b) + 1))
    same = lambda t: re.sub(r"the (lid|vessel) of parr_4591 to 0.\d+ m", "the vessel of parr_4591", t)      # noqa: E731  (HOST2_COVER_REPAIR=parr_4591: its word and its way)
    assert [same(v["instruction"].replace("the door_left of", "the door of")) for v in b if v not in right] == [same(v["instruction"]) for v in a]      # nothing else has changed


def test_the_fleet_takes_the_list_of_the_switch():
    from rua.rl_lab import fleet as F
    env = {"HOST2_HAND_PARTS": "1", "HOST2_GC_SAMPLER": "0", "HOST2_RIGHT_LEAF": "0"}
    for t, n in ((SENS, 8), ("l6_lab5_parr_hydrogenation", 8), ("l6_lab3_calcination", 0)):
        a, b = F.verbs_file(t, env), F.verbs_file(t, dict(env, HOST2_RIGHT_LEAF="1"))
        assert "leaves" not in a.name and (a == b if not n else b.name == a.name.replace("_verbs.json", "_leaves_verbs.json"))
    assert F.verbs_file("l6_lab5_parr_hydrogenation", dict(env, HOST2_GC_SAMPLER="1", HOST2_RIGHT_LEAF="1")).name.endswith("_parts_sampler_leaves_verbs.json")


def test_a_leaf_s_verb_begins_where_that_leaf_was_opened(monkeypatch):
    """the table's "door" of a cupboard is its left leaf, which the two-verb form calls "door_left": its place holds for that too; the right leaves have rows of their own, read only with HOST2_RIGHT_LEAF=1."""
    from rua.host2.labtask import stand_clear as ST
    B = "unitree_g1d_dex3"
    for n in ("HOST2_RIGHT_LEAF", "HOST2_DOOR_STANDS5", "HOST2_DOOR_STANDS6", "HOST2_TURN_LED"):
        monkeypatch.delenv(n, raising=False)
    old = ST.proven(B)
    for u in (U, GC, "standards_cabinet"):
        assert ST.proven(B, "open", (u, "door")) == ST.proven(B, "open", (u, "door_left")) == old[f"{u}:door"]
        assert ST.proven(B, "open", (u, "door_right")) is None and ST.proven(B, "shut", (u, "door_left")) is None
    assert ST.proven(B, "open", ("parr_4591", "door_left")) is None
    monkeypatch.setenv("HOST2_RIGHT_LEAF", "1")
    new = ST.proven(B)
    assert {k: v for k, v in new.items() if not k.endswith(":door_right")} == old
    for u in (U, GC, "standards_cabinet"):
        (x, y), (xs, ys) = ST.proven(B, "open", (u, "door_right")), ST.proven(B, "shut", (u, "door_right"))
        assert y < 0 and 0.70 <= x <= 0.73 and ys < 0 and xs > x      # its hinge to the robot's right; further off when it is shut
        assert ST.proven(B, "open", (u, "door_left")) == old[f"{u}:door"]


def test_with_every_door_switch_on_a_leaf_s_place_is_its_own(monkeypatch):
    """DOOR_STANDS6's rows were shown at the left leaf: they serve "door" and "door_left", never the right leaf, whatever is on."""
    from rua.host2.labtask import stand_clear as ST
    B, six = "unitree_g1d_dex3", json.loads((ROOT / "rua/bodies/unitree_g1d_dex3/door_stands.json").read_text())["by_switch"]["HOST2_DOOR_STANDS6"]
    for right in ("0", "1"):
        for n, v in (("HOST2_RIGHT_LEAF", right), ("HOST2_DOOR_STANDS5", "1"), ("HOST2_DOOR_STANDS6", "1"), (six["with"], "1")):
            monkeypatch.setenv(n, v)
        for u in (U, GC, "standards_cabinet"):
            left, r = ST.proven(B, "open", (u, "door_left")), ST.proven(B, "open", (u, "door_right"))
            assert left == ST.proven(B, "open", (u, "door")) and left[1] > 0      # the left leaf's hinge is to the robot's left
            assert f"{u}:door" not in six["open"] or left == tuple(six["open"][f"{u}:door"]["hinge"])
            assert r is None if right == "0" else r[1] < 0
