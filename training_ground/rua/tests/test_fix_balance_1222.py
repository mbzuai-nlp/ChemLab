"""the XPR balance's draft shield opens as far as the real one (rua/host2/balance_repairs.py): 0.150 m, the chamber's whole clear depth."""
from rua import where as WH
import os
import xml.etree.ElementTree as ET

import pytest

from rua.host2 import balance_repairs as BR
from rua.tests import needs

IID = "mt_xpr204e"
URDF = os.path.join(str(WH.SNAPSHOT), "matterix_root/source/matterix_assets/data/"
                    "chemsim_articulated/mt_xpr204e/controls/model.urdf")
DOORS = ("door_left_joint", "door_right_joint", "door_top_joint")


@pytest.fixture
def repair_on(monkeypatch):
    monkeypatch.setenv(BR.ENV, "1")


def _asset():
    needs.lab()
    r = ET.parse(URDF).getroot()
    J = {j.get("name"): j for j in r.findall("joint")}
    box = lambda link, k=0: [float(v) for v in [l for l in r.findall("link") if l.get("name") == link][0].findall("collision")[k].find("geometry")[0].get("size").split()]  # noqa: E731
    at = lambda joint, i: float(J[joint].find("origin").get("xyz").split()[i])                                                                                      # noqa: E731
    return J, box, at


def test_the_shipped_asset_is_what_the_repair_expects():
    J, _box, _at = _asset()
    for j in DOORS:
        assert abs(float(J[j].find("limit").get("upper")) - BR.REPAIRS[IID][j][0]) < 1e-9 and J[j].get("type") == "prismatic" and J[j].find("axis").get("xyz") == "0 1 0"


def test_an_open_door_leaves_the_chambers_whole_depth_free():
    """Front glass to partition panel = 150 mm (manual 9.3: clear depth 150); the opened side door's front edge stands at the partition's front face, not 41 mm before it."""
    J, box, at = _asset()
    front = at("front_glass_joint", 1) + box("front_glass")[1] / 2                 # the front glass's inner face
    wall = at("partition_panel_joint", 1) - box("partition_panel")[1] / 2          # the partition panel's front face
    assert abs((wall - front) - 0.150) < 5e-4
    for j, link in (("door_left_joint", "door_left"), ("door_right_joint", "door_right")):
        edge0 = at(j, 1) - box(link)[1] / 2                                         # the glass's front edge, shut
        assert abs(edge0 - front) < 5e-4
        was, now = (edge0 + t - front for t in BR.REPAIRS[IID][j])
        assert abs(was - 0.109) < 5e-4 and abs(now - (wall - front)) < 5e-4
    assert abs(at("door_left_joint", 0)) - box("door_left")[0] / 2 > box("partition_panel")[0] / 2 + 0.001     # the glass passes outside the partition panel
    assert at("door_top_joint", 2) - box("door_top")[2] / 2 > at("partition_panel_joint", 2) + box("partition_panel")[2] / 2      # the top glass passes over it


def test_off_by_default_and_on(monkeypatch):
    monkeypatch.delenv(BR.ENV, raising=False)
    assert not BR.on() and BR.travel(IID, "door_left_joint") is None and BR.scale(IID, "door_left_joint") == 1.0
    g = {"joint": "door_top_joint", "target": 0.109}
    assert not BR.goal(IID, g) and g["target"] == 0.109
    monkeypatch.setenv(BR.ENV, "1")
    assert BR.on() and all(BR.travel(IID, j) == 0.150 for j in DOORS) and BR.travel(IID, "pan_joint") is None and BR.travel("ohaus_px224e", "door_left_joint") is None


def test_a_goal_in_the_runtimes_numbers_is_the_same_share_of_the_real_travel(repair_on):
    g = {"joint": "door_top_joint", "target": 0.109}
    assert BR.goal(IID, g) and abs(g["target"] - 0.150) < 1e-9
    assert not BR.goal(IID, g) and abs(g["target"] - 0.150) < 1e-9                 # once per step, also when the judge's context holds the same gesture
    h = {"joint": "door_top_joint", "target": 0.0}
    assert BR.goal(IID, h) and h["target"] == 0.0                                    # shut stays shut
    k = {"joint": "oven_door_joint", "target": 1.2}
    assert not BR.goal("agilent_gc8890b", k) and k["target"] == 1.2 and not BR.goal(IID, {"joint": "door_top_joint", "target": None})


def test_the_joint_mirror_gets_the_factor_once(repair_on):
    class Sem:
        type = "BridgedJointSync"

        def __init__(self):
            self.mappings = [{"joint": "door_left_joint", "state": "door.left.opening_m"}, {"joint": "door_top_joint", "state": "door.top.opening_m", "scale": 1.0},
                             {"joint": "security_switch_joint", "state": "x", "kind": "bool"}]

    class Other:
        type = "ButtonPress"
        mappings = [{"joint": "door_left_joint"}]

    class Cfg:
        semantics = [Sem(), Other()]

    c = Cfg()
    assert BR.mirror_cfg(c, IID) == 2 and BR.mirror_cfg(c, IID) == 0
    m = c.semantics[0].mappings
    assert abs(m[0]["scale"] * 0.109 - 0.150) < 1e-9 and abs(m[1]["scale"] * 0.109 - 0.150) < 1e-9 and "scale" not in m[2] and "scale" not in Other.mappings[0]


def test_what_the_text_world_is_told_stays_in_the_runtimes_range(repair_on):
    from rua.host2.labtask import executor as EX

    for side in ("left", "right"):
        t = EX.PART_TEXT[(IID, f"door_{side}_joint")]
        assert t["max"] == BR.REPAIRS[IID][f"door_{side}_joint"][0]
        told = lambda v: min(float(t["max"]), v / float(t["scale"]) / BR.scale(IID, f"door_{side}_joint"))      # noqa: E731  (executor: the same two lines)
        assert abs(told(0.150) - 0.109) < 1e-9 and abs(told(0.075) - 0.0545) < 1e-9 and told(0.0) == 0.0


def test_a_top_door_step_is_asked_and_judged_in_real_metres(monkeypatch):
    from rua.host2 import balance_repairs as BR

    row = {"verb_class": "door", "instrument": "mt_xpr204e", "instruction": "Open the door_top of mt_xpr204e to 0.109 m.",
           "gesture": {"kind": "slide", "part": "door_top", "target": 0.109, "joint": "door_top_joint"}}
    monkeypatch.setenv(BR.ENV, "0")
    assert not BR.verb_row(dict(row, gesture=dict(row["gesture"])))
    monkeypatch.setenv(BR.ENV, "1")
    assert BR.verb_row(row) and row["gesture"]["target"] == 0.15 and row["instruction"] == "Open the door_top of mt_xpr204e to 0.150 m."
    assert not BR.verb_row(row) and row["gesture"]["target"] == 0.15                    # once
    shut = {"verb_class": "door", "instrument": "mt_xpr204e", "instruction": "Close the door_top of mt_xpr204e to 0.000 m.",
            "gesture": {"kind": "slide", "part": "door_top", "target": 0.0, "joint": "door_top_joint"}}
    BR.verb_row(shut)
    assert shut["gesture"]["target"] == 0.0 and shut["instruction"] == "Close the door_top of mt_xpr204e to 0.000 m."
    other = {"verb_class": "door", "instrument": "fridge_4c", "instruction": "x", "gesture": {"kind": "swing", "part": "door", "target": 1.2, "joint": "door_joint"}}
    assert not BR.verb_row(other) and other["instruction"] == "x"
