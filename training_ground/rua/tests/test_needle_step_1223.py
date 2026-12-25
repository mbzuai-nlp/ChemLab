"""12-23: the needle as a step of the task (rua/host2/needle_step.py, HOST2_NEEDLE_STEP).  No simulator: the scene's needle state is a fake that
keeps the build's own shape (skills_tools: needle_at, syringe_needle, needle_objs)."""
import math
import sys
import types

import pytest

from rua.host2 import needle_step as NS

STERICAN = "labware.bbraun_sterican_0p80x120_4665643"


class Inner:
    def __init__(self, needles=True):
        objs = {f"needle_prep_n2_{k}": {"station": "prep", "position": "N2", "type": STERICAN, "seat_w": (0, 0, 0), "sheath": f"sheath_prep_n2_{k}"} for k in (1, 2, 3)}
        objs["needle_prep_n1_1"] = {"station": "prep", "position": "N1", "type": "labware.bbraun_sterican_0p90x70_4665791b", "seat_w": (0, 0, 0), "sheath": "s"}
        self.scene = types.SimpleNamespace(containers={"syringe_10ml_1": "obj_syringe_10ml_1", "vial": "obj_vial"}, needle_objs=objs if needles else {},
                                           spec=types.SimpleNamespace(containers={"syringe_10ml_1": {"type": "labware.syringe_10ml"}, "vial": {"type": "labware.vial"}}),
                                           sharps_obj=lambda st: "sharps_prep" if st == "prep" else None)
        self.needle_at, self.syringe_needle, self.hooked = None, None, 0

    def _needle_states(self):
        if self.needle_at is None:
            self.needle_at, self.syringe_needle = {n: {"at": "rack"} for n in self.scene.needle_objs}, {}
        return self.needle_at

    def _attach_needle(self, obj, nm, typ):
        self._needle_states()[nm] = {"at": "syringe", "syringe": obj, "rel": (0.0, 0.0, 0.1)}
        self.syringe_needle[obj] = nm

    def _needle_hook(self):
        self.hooked += 1

    def pose(self, obj):
        return (2.0, 3.0, 0.9), (0.0, 0.0, 0.0, 1.0)


@pytest.fixture
def build(monkeypatch):
    ts = types.ModuleType("tool_specs")
    ts.SYRINGES = {"labware.syringe_10ml": {"tip_z": 0.0}}
    ts.SHARPS_INLET = {"floor_top_z": 0.002, "inner_half_m": 0.045}
    ts.NEEDLE_BODIES = {STERICAN: {"hub_z": (0.123, 0.138)}}
    tl = types.ModuleType("tools")
    tl.NEEDLE_TRAYS = {"prep_needle_tray": "prep", "analysis_needle_tray": "analysis", "hood_needle_tray": "fume_hood"}
    for name, m in (("matterix_tasks", types.ModuleType("matterix_tasks")), ("matterix_tasks.chemlab_embodied", types.ModuleType("ce")),
                    ("matterix_tasks.chemlab_embodied.assets", types.ModuleType("assets")), ("matterix_tasks.chemlab_embodied.assets.tool_specs", ts),
                    ("matterix_tasks.chemlab_embodied.tools", tl)):
        monkeypatch.setitem(sys.modules, name, m)
    sys.modules["matterix_tasks.chemlab_embodied"].tools = tl
    sys.modules["matterix_tasks.chemlab_embodied"].assets = sys.modules["matterix_tasks.chemlab_embodied.assets"]
    sys.modules["matterix_tasks.chemlab_embodied.assets"].tool_specs = ts
    box = types.SimpleNamespace(location={"place": "prep_needle_tray", "position": "N2"})
    return types.SimpleNamespace(containers={"prep_needles_120mm": box})


def test_off_by_default(monkeypatch):
    monkeypatch.delenv(NS.ENV, raising=False)
    assert NS.on() is False and NS.install() is False
    monkeypatch.setenv(NS.ENV, "1")
    assert NS.on() is True


def test_the_text_worlds_arguments():
    assert NS.parse(["syringe_10ml_1", "--needle", "prep_needles_120mm"]) == ("syringe_10ml_1", "prep_needles_120mm")
    assert NS.parse(["--needle", "prep_needles_120mm", "syringe_10ml_1"]) == ("syringe_10ml_1", "prep_needles_120mm")
    assert NS.parse(["syringe_10ml_1"]) == ("syringe_10ml_1", None)
    assert NS.parse([]) == (None, None)


def test_fit_takes_a_needle_of_the_named_box_and_remove_lays_it_in_the_sharps_box(build):
    inner = Inner()
    r = NS.step(None, inner, build, {"robot_verb": "fit-needle", "args": ["syringe_10ml_1", "--needle", "prep_needles_120mm"]})
    assert r["needle"] == "needle_prep_n2_1" and r["kind"] == STERICAN and r["on"] == "syringe_10ml_1"
    assert inner.syringe_needle == {"obj_syringe_10ml_1": "needle_prep_n2_1"} and inner.needle_at["needle_prep_n2_1"]["at"] == "syringe" and inner.hooked == 1
    again = NS.step(None, inner, build, {"robot_verb": "fit-needle", "args": ["syringe_10ml_1", "--needle", "prep_needles_120mm"]})
    assert "already carries" in again["skipped"] and inner.hooked == 1
    r = NS.step(None, inner, build, {"robot_verb": "remove-needle", "args": ["syringe_10ml_1"]})
    assert r["needle"] == "needle_prep_n2_1" and r["into"] == "sharps_prep" and inner.syringe_needle == {}
    s = inner.needle_at["needle_prep_n2_1"]
    assert s["at"] == "sharps" and s["sharps"] == "sharps_prep"
    (x, y, z), q = s["write"]
    assert abs(z - 0.903) < 1e-9 and abs(y - 2.98) < 1e-9 and x < 2.0 and abs(sum(c * c for c in q) - 1.0) < 1e-9
    r = NS.step(None, inner, build, {"robot_verb": "fit-needle", "args": ["syringe_10ml_1", "--needle", "prep_needles_120mm"]})
    assert r["needle"] == "needle_prep_n2_2"                                   # the first one is in the sharps box: the next of the rack


def test_nothing_is_done_where_the_scene_has_no_such_thing(build):
    assert "no such syringe" in NS.step(None, Inner(), build, {"robot_verb": "fit-needle", "args": ["syringe_x"]})["skipped"]
    assert "no syringe model" in NS.step(None, Inner(), build, {"robot_verb": "fit-needle", "args": ["vial"]})["skipped"]
    assert "no needles" in NS.step(None, Inner(needles=False), build, {"robot_verb": "fit-needle", "args": ["syringe_10ml_1"]})["skipped"]
    assert "no needle on" in NS.step(None, Inner(), build, {"robot_verb": "remove-needle", "args": ["syringe_10ml_1"]})["skipped"]


def test_the_needle_lies_inside_the_box():
    for k in range(7):
        (x, y, z), q = NS.lie_in_box((0.0, 0.0), 0.002, 0.138, 0.045, k)
        th = 2.0 * math.asin(q[1])
        assert abs(y) <= 0.045 and z == pytest.approx(0.003)
        assert x + 0.138 * math.sin(th) <= 0.045 - 0.004 + 0.045 and x >= -0.045           # point and hub end inside the 90 mm box


def test_the_rack_of_a_needle_tray_with_what_stands_in_it(build):
    poses = {k: {} for k in ("needle_rack_prep", "needle_prep_n2_1", "sheath_prep_n2_1", "needle_prep_n1_1", "needle_rack_analysis", "needle_analysis_n1_1", "sharps_prep", "pad_prep_1")}
    assert NS.rack_of("prep_needle_tray", poses) == ["needle_rack_prep", "needle_prep_n1_1", "needle_prep_n2_1", "sheath_prep_n2_1"]
    assert NS.rack_of("prep_pad", poses) == [] and NS.rack_of("hood_needle_tray", poses) == []
    assert NS.rack_of("prep_needle_tray", {"sharps_prep": {}}) == []


def test_a_needle_for_each_syringe_of_the_scene(build):
    assert NS.spare_cols(2, (6, 7, 8), 12) == (6, 7, 8) and NS.spare_cols(4, (6, 7, 8), 12) == (6, 7, 8, 9)
    assert NS.spare_cols(20, (6, 7, 8), 12) == (6, 7, 8, 9, 10, 11)                 # no more than the rack has columns
    ts, tl = sys.modules["matterix_tasks.chemlab_embodied.assets.tool_specs"], sys.modules["matterix_tasks.chemlab_embodied.tools"]
    ts.NEEDLE_RACK = {"spare_cols": (6, 7, 8), "col_x": tuple(range(12))}
    seen = []
    tl.needle_rig = lambda scene, station: seen.append(ts.NEEDLE_RACK["spare_cols"]) or "rig"
    assert NS.widen_racks() and NS.widen_racks()                                    # twice: wrapped once
    four = types.SimpleNamespace(spec=types.SimpleNamespace(containers={f"syringe_10ml_{k}": {"type": "labware.syringe_10ml"} for k in (1, 2, 3, 4)}))
    assert tl.needle_rig(four, "prep") == "rig" and tl.needle_rig(Inner().scene, "prep") == "rig"
    assert seen == [(6, 7, 8, 9), (6, 7, 8)] and ts.NEEDLE_RACK["spare_cols"] == (6, 7, 8)   # the build's table is as it was afterwards
