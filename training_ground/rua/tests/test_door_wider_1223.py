"""HOST2_DOOR_WIDER: a cupboard's, cabinet's, fridge's or oven's door opened wider than asked counts as done once nothing touches its leaf; nothing else changes."""
import contextlib
import importlib
import math
import sys
import types
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rua.skills.door import judge as J, wide as WD
from rua.tests.test_judges_shut_1222 import inner, lab  # noqa: F401
from rua.tests.test_why_door_1222 import cabinet

G90 = {"kind": "swing", "part": "door", "joint": "j", "target": math.radians(90.0)}


def deg(x):
    return math.radians(x)


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setenv("HOST2_DOOR_WIDER", "1")


def door(monkeypatch, v, v0=0.0, met=(), iid="fridge_4c", g=G90, seen=None):
    monkeypatch.setattr(WD, "touching", lambda *a, **k: None if met is None else list(met))
    return J.check(inner(v), {"gesture": dict(g), "instrument": iid, "door_v0": v0, "door_seen": {} if seen is None else seen})


def test_off_everything_is_as_before(lab, monkeypatch):  # noqa: F811
    monkeypatch.delenv("HOST2_DOOR_WIDER", raising=False)
    r = door(monkeypatch, deg(105))
    assert r["code"] == "DOOR_OVER" and not r["success"] and "wider" not in r and "message" not in r
    from rua.rl_lab import fleet

    assert "HOST2_DOOR_WIDER=${HOST2_DOOR_WIDER:-0}" in fleet.start_script()


@pytest.mark.parametrize("v, met, code", [(94, [], "OK"), (105, [], "OK"), (110, [], "OK"), (105, ["the left hand (index 1)"], "DOOR_OVER"), (105, ["hplc_bench"], "DOOR_OVER"), (105, None, "DOOR_OVER"),
                                          (86, [], "DOOR_SHORT"), (45, [], "DOOR_SHORT"), (88, ["the left hand (index 1)"], "OK"), (92, ["the left hand (index 1)"], "OK")])
def test_wider_is_done_once_nothing_touches_the_leaf_and_too_narrow_never(lab, monkeypatch, on, v, met, code):  # noqa: F811
    r = door(monkeypatch, deg(v), met=met)
    assert r["code"] == code and r["success"] is (code == "OK"), r
    if code == "DOOR_OVER" and met:
        assert met[0] in r["message"]


@pytest.mark.parametrize("iid, g", [
    ("agilent_gc8890b", {"part": "oven_door", "joint": "oven_door_joint", "target": 1.2}), ("thermo_dionexintegrion", {"part": "main_door", "target": 1.5}), ("nabertherm_l9", {"part": "door", "target": 1.2}),
    ("esco_efa5uduvw", {"part": "sash", "kind": "slide", "target": 0.459}), ("mt_xpr204e", {"part": "door_top", "kind": "slide", "target": 0.109}), ("antonpaar_autosorb6100", {"part": "guard", "target": 1.4}),
    ("parr_4591", {"part": "vent_handle", "target": 1.0}), ("fridge_4c", {"part": "door", "target": 0.0}), ("agilent_1260ii", {"part": "purge_valve", "target": 1.0})])
def test_shutting_sashes_lids_and_the_doors_of_instruments_are_not_touched(monkeypatch, on, iid, g):
    assert not WD.counts({"kind": "swing", "joint": "j", **g}, iid)


@pytest.mark.parametrize("iid", ["fridge_4c", "flammables_cabinet", "acids_cabinet", "gas_cabinet_flammable", "standards_cabinet", "glassware_cabinet", "reagent_cabinet", "toxics_cabinet", "binder_vd56"])
def test_the_units_it_holds_for(lab, monkeypatch, on, iid):  # noqa: F811
    assert WD.counts(G90, iid) and WD.past(deg(100), G90, iid) and not WD.past(deg(92), G90, iid) and not WD.past(deg(80), G90, iid) and not WD.past(None, G90, iid)
    assert WD.counts(dict(G90, unit=iid), "Articulations_x_17")                                  # a storage unit's articulation has its own name
    assert WD.past(-deg(100), dict(G90, target=-deg(90)), iid) and not WD.past(deg(100), dict(G90, target=-deg(90)), iid)      # a door whose value falls as it opens


def test_a_door_that_stood_wide_when_the_step_began_and_was_not_moved_is_not_paid(lab, monkeypatch, on):  # noqa: F811
    for met in ([], ["the left hand (thumb 2)"]):
        assert door(monkeypatch, deg(105), v0=deg(105), met=met)["code"] == "NOT_OPENED"
    seen = {}
    assert [door(monkeypatch, deg(v), v0=deg(105), seen=seen)["code"] for v in (105, 60, 104)] == ["NOT_OPENED", "DOOR_SHORT", "OK"]


def test_the_reward_hears_at_least_and_only_the_judge_pays_the_end(lab, monkeypatch, on):  # noqa: F811
    from rua.skills.door import reward as RD

    RW = importlib.import_module("rua.skills._reward")

    def p(v, met=(), v0=0.0):
        r = door(monkeypatch, deg(v), v0=v0, met=met)
        far = RW.Hand("claw", np.array([0.0, 0.0, 1.0]), {"a": np.array([0.0, 0.0, 1.0])}, None, None, 0.1)
        return r, RD.phi(None, dict(hands=[far], mem={"swing": cabinet(), "part_links": ("Art", ("leaf",))}, readout=r, touches=list, body_hits=None))["phi"]
    hand = ["the left hand (index 1)"]
    assert p(80)[0]["at_least"] is True and p(105, hand)[0]["at_least"] is True
    assert p(60)[1] < p(80)[1] < p(105, hand)[1] < 1.0 and p(105)[1] == 1.0 and p(105, hand)[1] == pytest.approx(p(96, hand)[1])
    assert p(105, hand, v0=deg(105))[1] < 0.2                                   # it stood there when the step began
    monkeypatch.delenv("HOST2_DOOR_WIDER")
    r, q = p(105, hand)
    assert "at_least" not in r and q < p(92, hand)[1]


def test_the_rule_is_told_and_the_target_line_says_it(monkeypatch, on):
    from rua.skills import _now as NW

    d = {"kind": "joint", "name": "door of fridge_4c", "slides": False, "value": deg(105), "asked": deg(90), "tol": 0.06, "edge": [0.3, 0.0, 1.0], "gap_mm": 900.0, "hands": []}
    assert "wider than asked, which counts as done: nothing touches the leaf" in NW.text(dict(d, wider=[]))
    s = NW.text(dict(d, wider=["the left hand (index 1)", "the left arm (wrist yaw)"]))
    assert "once nothing touches the leaf; now the left hand (index 1) and the left arm (wrist yaw) touch it" in s and "to go" not in s
    s = NW.text(dict(d, wider=["L6Room_l6_room", "Dressing/shelf", "eppendorf_cryocubef570n_01"]))
    assert "the leaf; now the bench or another fixed part of the room and eppendorf_cryocubef570n_01 touch it" in s
    assert "wider" not in NW.text(d)
    assert "Short of the asked value by more than the tolerance does not count" in WD.RULE


def test_what_touches_the_leaf_is_measured_with_its_own_boxes(monkeypatch):
    from rua.skills import _reward as RW
    from rua.skills.door import swing as SW

    part = cabinet()
    seen = []
    scene = {"/World/envs/env_0/Cab/leaf": (0.6, 0.0, 1.0), "/World/envs/env_0/Cab/body": (0.7, 0.0, 1.0), "/World/envs/env_0/StaticCarcass_Cab/base": (0.7, 0.0, 1.0), "/World/envs/env_0/Robot/left_hand_index_1_link": (0.0, 0.3, 1.0)}

    def overlap_box(h, p, _q, rep, _any):
        seen.append((h, p))
        for k in scene:
            rep(NS(rigid_body=k)) if (k.endswith("index_1_link") and hand_on) or "Cab" in k else None
    P, C = types.ModuleType("omni.physx"), types.ModuleType("carb")
    P.get_physx_scene_query_interface = lambda: NS(overlap_box=overlap_box)
    C.Float3 = C.Float4 = lambda *a: a
    monkeypatch.setitem(sys.modules, "omni", types.ModuleType("omni"))
    monkeypatch.setitem(sys.modules, "omni.physx", P)
    monkeypatch.setitem(sys.modules, "carb", C)
    monkeypatch.setattr(SW, "load", lambda *a, **k: part)
    monkeypatch.setattr(RW, "part_links", lambda *a: ("Cab", ("leaf",)))
    i = NS(env=NS(scene=NS(env_origins=np.array([[10.0, 0.0, 0.0]]))))
    hand_on = False
    assert WD.touching(i, "u", "j", deg(100), contextlib.nullcontext) == [] and len(seen) == len(part.boxes(deg(100)))
    assert all(p[0] > 9.0 for _h, p in seen) and seen[0][0][0] == pytest.approx(0.01 + WD.TOUCH_M)
    hand_on = True
    assert WD.touching(i, "u", "j", deg(100), contextlib.nullcontext) == ["the left hand (index 1)"]


def test_without_a_simulator_it_cannot_be_read_and_does_not_count():
    assert WD.touching(NS(), "u", "j", 1.7) is None
    assert WD.name("Robot/right_wrist_pitch_link") == "the right arm (wrist pitch)" and WD.name("Robot/torso_link") == "Robot" and WD.name("hplc_1/base") == "hplc_1"
