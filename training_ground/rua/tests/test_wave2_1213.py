"""12-13 wave 2 (round 1213_1814): faults found in the paid round, each pinned by a test without Isaac."""
from __future__ import annotations

import types

from rua.isaac import step_facts as SF


def _hold_update_cmd(self):
    return None


class _GA:
    pass


def test_hold_is_cmd_bound_method():
    ga = _GA()
    ga._hold_update = types.MethodType(_hold_update_cmd, ga)
    assert SF.hold_is_cmd(ga)


def test_hold_is_cmd_seen_through_a_wrapping_function():
    """grip_force wraps the installed hold decision in a plain function (wrapped callable in its defaults): the facts must still
    state the command-keyed rule (wave 2: 16 beaker picks closed in the air on the stock rule's text)."""
    ga = _GA()
    h0 = types.MethodType(_hold_update_cmd, ga)

    def _hold_update(_sem=ga, _h0=h0):
        return _h0()

    ga._hold_update = _hold_update
    assert SF.hold_is_cmd(ga)

    def outer():
        return _hold_update()          # a second wrapper, by closure

    ga._hold_update = outer
    assert SF.hold_is_cmd(ga)


def test_hold_is_cmd_false_for_the_stock_rule():
    class Stock:
        def _hold_update(self):
            return None

    assert not SF.hold_is_cmd(Stock())
    assert not SF.hold_is_cmd(_GA())


class _RP:
    FLAG = True

    def __init__(self, lying):
        self._lying = lying

    def lying_pose(self, asset):
        return self._lying.get(asset)


def test_lying_clause_only_for_items_with_a_lying_rest_pose():
    rp = _RP({"syringe": {"item_rot_xyzw": [0, 0, 0, 1]}})
    assert SF.lying_clause(rp, "pad", "syringe")
    assert not SF.lying_clause(rp, "pad", "vial_20ml")       # stands upright: lying = TOPPLED in the scene's rule
    assert not SF.lying_clause(rp, "slot", "syringe")
    assert not SF.lying_clause(rp, "pad", None)
    rp.FLAG = False
    assert not SF.lying_clause(rp, "pad", "syringe")


def test_clearance_pure_helpers():
    from rua.isaac import clearance as CL

    assert CL.body_label("/World/envs/env_0/mt_xpr204e/top_door/collisions") == "mt_xpr204e/top_door"
    assert CL.body_label("/World/envs/env_0/Bench") == "Bench"
    assert CL.body_label("/World/envs/env_0/Articulations_Equipment_mt_xpr204e/Geometry",
                         "/World/envs/env_0/Articulations_Equipment_mt_xpr204e/Geometry/door_top/collisions/mesh_0") == "mt_xpr204e/door_top"
    assert CL.body_label("/World/envs/env_0/StaticCarcass_Articulations_Storage_desiccator/base_link") == "desiccator/base_link"
    own = ["/World/envs/env_0/RigidObjects_Labware_cal_beaker", "/World/envs/env_0/Robot"]
    hits = [(0.0, "/World/envs/env_0/RigidObjects_Labware_cal_beaker", "c"), (0.05, "/World/envs/env_0/Robot/panda_hand", "c"),
            (0.142, "/World/envs/env_0/mt_xpr204e/top_door", "c"), (0.3, "/World/envs/env_0/Wall", "c")]
    assert CL.first_other(hits, own) == (0.142, "mt_xpr204e/top_door")
    assert CL.first_other(hits[:2], own) is None
    pts = CL.ring([1.0, 2.0, 0.5], 0.06)
    assert len(pts) == 8 and abs(pts[0][0] - 1.06) < 1e-9 and abs(pts[2][1] - 2.06) < 1e-9 and all(abs(p[2] - 0.5) < 1e-12 for p in pts)


def test_clearance_text_states_blocked_and_free_directions():
    from rua.isaac import clearance as CL

    side = [(n, None) for n, _ in CL.DIRS]
    side[0] = ("+x", (38.0, "mt_xpr204e/body"))
    L = CL.summarize("cal_beaker", (142.0, "mt_xpr204e/top_door"), [(n, None) for n, _ in CL.DIRS], side, 40.0, 60.0)
    txt = " ".join(L)
    assert "straight up from its top centre: 142 mm to mt_xpr204e/top_door" in txt
    assert "free for 600 mm at all 8" in txt and "+x 38 mm to mt_xpr204e/body" in txt and "-y free for 400 mm" in txt
    assert "should" not in txt and "approach" not in txt          # facts only


def test_tool_holders_lists_each_container_once():
    import types as _t

    ph = lambda c: _t.SimpleNamespace(holder=_t.SimpleNamespace(cid=c))
    tu = _t.SimpleNamespace(plans=[_t.SimpleNamespace(phases=[ph("jar"), ph("crucible")]), None, _t.SimpleNamespace(phases=[ph("jar")])])
    assert SF.tool_holders(tu) == ["jar", "crucible"]
    assert SF.tool_holders(None) == []


def test_part_sync_plan_records_a_drawer_the_arm_pushed_back():
    from rua.isaac import checks as CH

    rec = {"freezer_m20c:D1": 0.29, "freezer_m20c:D2": 0.0}
    key = lambda part: "freezer_m20c:D" + part.split("drawer_")[1].split("_")[0]
    live = {"freezer_m20c:drawer_1_joint": 0.041, "freezer_m20c:drawer_2_joint": 0.001}
    eff, facts, rows = CH.part_sync_plan(live, lambda k: rec[k], key)
    assert eff == {"part": "freezer_m20c:drawer_1_joint", "value_m": 0.041}
    assert facts == ["freezer_m20c:D1 stands 0.041 m out now (the lab record had 0.290 m)"] and len(rows) == 1
    # nothing off: nothing said
    assert CH.part_sync_plan({"freezer_m20c:drawer_1_joint": 0.292}, lambda k: rec[k], key) == (None, [], [])
    # two parts off: the farthest goes into the effect, both are stated
    live2 = {"freezer_m20c:drawer_1_joint": 0.20, "freezer_m20c:drawer_2_joint": 0.25}
    eff2, facts2, _ = CH.part_sync_plan(live2, lambda k: rec[k], key)
    assert eff2["part"] == "freezer_m20c:drawer_2_joint" and len(facts2) == 2
    # a part the record does not know: skipped
    assert CH.part_sync_plan({"x:probe_joint": 0.1}, lambda k: rec[k], lambda p: "x:probe") == (None, [], [])


def test_tool_state_text_is_not_contradictory():
    from rua.isaac import tool_rua as TU

    a = TU.tool_state_text("tool_spatula_bench", "spatula", "bench", True, [0, 0, 1])
    assert a == "Tool tool_spatula_bench (a spatula) stands in its stand at the bench."
    b = TU.tool_state_text("tool_spatula_bench", "spatula", "bench", False, [1.0, 0.0, 0.02])
    assert "NOT in its stand" in b and "stands in its stand" not in b and "89 deg from straight up" in b
