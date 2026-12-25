"""where the lab's helper lays an open cap: a hand must get at it again (labtask/assist._hand_room)."""
import math
import sys
import types

import pytest

from rua.host2.labtask import assist as A


@pytest.fixture
def scene(monkeypatch):
    """A bench at z 0 with boxes on it: [(x0, x1, y0, y1, height)]; rays look down on it as the simulator's own query does."""
    boxes = []

    class Q:
        def raycast_closest(self, o, d, far):
            tops = [h for x0, x1, y0, y1, h in boxes if x0 <= o[0] <= x1 and y0 <= o[1] <= y1] + [0.0]
            z = min(max(tops), o[2])
            return {"hit": o[2] - z <= far, "position": (o[0], o[1], z)}

    physx = types.ModuleType("omni.physx")
    physx.get_physx_scene_query_interface = lambda: Q()
    omni = types.ModuleType("omni")
    omni.physx = physx
    carb = types.ModuleType("carb")
    carb.Float3 = lambda *a: tuple(float(v) for v in a)
    for n, m in (("omni", omni), ("omni.physx", physx), ("carb", carb)):
        monkeypatch.setitem(sys.modules, n, m)
    return boxes


def test_free_bench_has_room(scene):
    assert A._hand_room(0.0, 0.0, 0.0, 0.029)
    assert A._hand_room(0.0, 0.0, 0.0, 0.010)


def test_a_cap_between_its_bottle_and_a_fixed_one_has_none(scene):
    # lab 2, water_ic as it was: 4 mm to the bottle on one side, a 1 l bottle 27 mm away on the other, closed in front and behind
    scene += [(-0.10, 0.10, 0.033, 0.11, 0.14), (-0.10, 0.10, -0.15, -0.056, 0.23), (0.044, 0.10, -0.06, 0.04, 0.05), (-0.10, -0.044, -0.06, 0.04, 0.05)]
    assert not A._hand_room(0.0, 0.0, 0.0, 0.029)


def test_two_free_sides_are_enough(scene):
    scene += [(-0.10, 0.10, 0.04, 0.11, 0.14), (-0.10, 0.10, -0.15, -0.04, 0.23)]          # a lane along x, 80 mm wide
    assert A._hand_room(0.0, 0.0, 0.0, 0.010)
    assert A._hand_room(0.0, 0.0, 0.0, 0.029)
    scene += [(0.03, 0.10, -0.15, 0.15, 0.05)]                                              # and now one end is shut
    assert not A._hand_room(0.0, 0.0, 0.0, 0.010)


def test_a_low_pad_beside_it_is_no_wall_and_what_hangs_over_it_is(scene):
    scene += [(-0.2, 0.2, -0.2, 0.2, 0.005)]
    assert A._hand_room(0.0, 0.0, 0.0, 0.029)
    scene += [(-0.2, 0.2, -0.2, 0.2, 0.12)]
    assert not A._hand_room(0.0, 0.0, 0.0, 0.029)


def test_the_lane_may_lie_any_way(scene):
    for deg in (0, 30, 60, 90, 150):
        scene.clear()
        c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
        for r in [0.005 * i for i in range(-24, 25)]:                                       # two rows of posts, 45 mm to each side of the lane's middle
            for side in (-0.052, 0.052):
                x, y = c * r - s * side, s * r + c * side
                scene.append((x - 0.006, x + 0.006, y - 0.006, y + 0.006, 0.10))
        assert A._hand_room(0.0, 0.0, 0.0, 0.029), deg


# ------------------------------------------------------------------------------------------------ a cap that still lies on the mouth is not taken off
def _boxed(cap_at, tilt_deg=0.0):
    """The bottle of a record of the project (rim 0.205 m over its base) and its cap (42 x 19 mm, its origin on its lower rim)."""
    a = math.radians(tilt_deg) / 2.0
    pose = {"w": ([0.5431, 0.3142, 0.9], [0.0, 0.0, 0.0, 1.0]), "w_cap": (list(cap_at), [math.sin(a), 0.0, 0.0, math.cos(a)])}
    corners = lambda r, h: [[x, y, z] for x in (-r, r) for y in (-r, r) for z in (0.0, h)]
    return types.SimpleNamespace(_sync_corners={"w": corners(0.035, 0.205), "w_cap": corners(0.021, 0.019)}, env_index=0, pose=lambda n: pose[n], cap_on=lambda n: False,
                                 P=lambda n: None, tilt_deg=lambda q: 0.0, where=lambda n: ({"place": "ws_weigh", "position": "P6"}, "ws_weigh:P6", {}))


CASES = [("as recorded: tilted on the mouth", (0.5431, 0.3142, 1.1016), 110.5, True), ("set back on the mouth, not turned", (0.5431, 0.3142, 1.1016), 0.0, True),
         ("leaning on the rim, half off it", (0.5431, 0.3452, 1.095), 60.0, True), ("on the bench beside it", (0.5247, 0.1666, 0.9), 0.0, False),
         ("on the bench against the bottle", (0.5431, 0.3142 + 0.057, 0.9), 0.0, False), ("on a rack 83 mm high", (0.6377, 0.19, 0.983), 0.0, False),
         ("on a shelf as high as the rim, beside it", (0.5431, 0.3142 + 0.08, 1.1), 0.0, False), ("far over the mouth", (0.5431, 0.3142, 1.16), 0.0, False)]


@pytest.mark.parametrize("what,at,tilt,on", CASES)
def test_a_cap_over_the_opening_is_still_on_the_mouth(what, at, tilt, on):
    from rua.skills.uncap import judge as J

    assert J.cap_on_mouth(_boxed(at, tilt), "w") is on, what


@pytest.mark.parametrize("what,at,tilt,on", CASES[:7])
def test_the_uncap_judge_refuses_a_cap_on_the_mouth_only(monkeypatch, what, at, tilt, on):
    from rua.isaac import observe as OB
    from rua.skills.uncap import judge as J

    monkeypatch.setattr(J, "scene_name", lambda inner, cid: cid)
    monkeypatch.setattr(J, "turned_here", lambda *a: True)
    monkeypatch.setattr(J, "in_a_hand", lambda inner, n: False)
    monkeypatch.setattr(OB, "finger_width", lambda inner: 0.08)
    r = J.check_uncap(_boxed(at, tilt), {"container": "w", "where0": {"place": "ws_weigh", "position": "P6"}, "tcp_world": [0.3, 0.3, 1.4]})
    assert (r["code"], r["success"], r["cap_on_mouth"]) == (("CAP_ON_MOUTH", False, True) if on else ("OK", True, False)), what
    assert r["progress"] == (0.66 if on else 1.0)


def test_a_scene_without_bounds_says_nothing_and_changes_nothing():
    from rua.skills.uncap import judge as J

    assert J.cap_on_mouth(types.SimpleNamespace(pose=lambda n: 1 / 0), "w") is None


def test_the_reward_of_a_cap_on_the_mouth_stops_where_it_came_free():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("why_cap_1222", Path(__file__).with_name("test_why_cap_1222.py"))
    W = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(W)
    far, mem = W.hand([0.1, 0.4, 1.1], 0.177), {}
    off = dict(tw=451.0, on=False)
    assert W.uncap(far, mem, cap_in_hand=False, cap_on_mouth=False, **off)["phi"] == 0.9
    assert W.uncap(far, mem, cap_in_hand=False, cap_on_mouth=True, **off)["phi"] == 0.8
    assert W.uncap(far, mem, cap_in_hand=True, cap_on_mouth=True, **off)["phi"] == 0.8          # in the hand, straight over the mouth


def test_the_water_rooms_eleventh_tube_stands_in_a_hole_only_when_asked(monkeypatch):
    """12-23: the rack body has the holes Q1 .. Q10; the variant `rack11` puts qtube15_11 into Q7 (HOST2_ROOM_INVENTORY=...,l6_lab2_water_panel=rack11), everything else stays"""
    from rua.host2.room import port as PO
    from rua.rl_lab import fleet as FL

    T, V = "l6_lab2_water_panel", "l6_lab1_gc_monitored_ester=tools,l6_lab2_water_panel=rack11"
    at = lambda inv, c: (inv["items"][c].get("location") or {}).get("position")      # noqa: E731
    monkeypatch.delenv("HOST2_ROOM_INVENTORY", raising=False)
    a = PO.inventory(T)
    assert at(a, "qtube15_11") == "Q11" and FL.verbs_file(T, {}).name == "lab2_water_panel_verbs.json"
    monkeypatch.setenv("HOST2_ROOM_INVENTORY", V)
    b = PO.inventory(T)
    assert at(b, "qtube15_11") == "Q7" and "Q7" not in {at(a, c) for c in a["items"]}
    assert set(a["items"]) == set(b["items"]) and all(a["items"][c] == b["items"][c] for c in a["items"] if c != "qtube15_11")
    lists = [[v for c in FL.json.loads(FL.verbs_file(T, e).read_text())["commands"] for v in c.get("verbs") or []] for e in ({"HOST2_ROOM_INVENTORY": ""}, {"HOST2_ROOM_INVENTORY": V})]
    assert [v["k"] for v, w in zip(*lists) if v != w] == [146, 281] and len(lists[0]) == len(lists[1]) == 283
    assert FL.verbs_file(T, {"HOST2_ROOM_INVENTORY": V, "HOST2_HAND_PARTS": "1"}).name == "lab2_water_panel_rack11_parts_verbs.json"


def _room(empty, holds):
    """a room of containers: name -> empty kg; what the lab's record says is in them"""
    import torch

    class View:
        def __init__(s, kg): s.m, s.i = torch.tensor([kg]), torch.full((1, 9), kg)
        def get_masses(s): return s.m
        def get_inertias(s): return s.i
        def set_masses(s, m, ix): s.m = m.clone()
        def set_inertias(s, i, ix): s.i = i.clone()

    N = types.SimpleNamespace
    scene = {f"b_{c}": N(root_view=View(kg)) for c, kg in empty.items()}
    inner = N(scene=N(containers={c: f"b_{c}" for c in empty}), env=N(scene=scene), world=N(containers={c: N(masses=dict(m)) for c, m in holds.items()}))
    return inner, {"items": {c: {} for c in empty}}, lambda c: round(1e3 * float(scene[f"b_{c}"].root_view.m[0]), 1), scene


def test_a_container_weighs_what_is_in_it_only_when_asked(monkeypatch):
    from rua.host2.room import content_mass as CMA

    E, H = {"std": 0.0328, "tube": 0.0089, "fixed": 0.0}, {"std": {"water": 0.0978, "nitric_acid": 0.0023}, "tube": {}}
    move = {"verb_class": "pipette", "plan": {"source": "std", "target": "tube", "kg": 0.01, "fills": {"std": {"liquid_kg": 0.1001, "solid_kg": 0}, "tube": {"liquid_kg": 0.0, "solid_kg": 0.0}}}}
    inner, inv, g, _ = _room(E, H)
    monkeypatch.delenv("HOST2_CONTENT_MASS", raising=False)
    assert CMA.start(inner, inv) == {} and CMA.passed(inner, [move]) == {} and g("std") == 32.8 and not hasattr(inner, "_content_mass")
    monkeypatch.setenv("HOST2_CONTENT_MASS", "1")
    body = types.SimpleNamespace(obj_mass={"b_std": 0.0328, "b_tube": 0.0089})
    assert CMA.start(inner, inv, body) == {"std": [32.8, 132.9]} and g("std") == 132.9 and g("tube") == 8.9 and g("fixed") == 0.0
    assert abs(body.obj_mass["b_std"] - 0.1329) < 1e-6                                        # the robot's own list of loads too
    assert CMA.passed(inner, [move, {"verb_class": "place", "plan": {"source": "std"}}], body) == {"std": 122.9, "tube": 18.9}
    assert CMA.passed(inner, [dict(move, plan={"source": "tube", "target": "sink", "kg": 0.01})], body)["tube"] == 8.9      # all of it out again: the empty tube
    assert CMA.start(inner, inv, body)["std"] == [32.8, 132.9] and g("std") == 132.9          # the task opened again: from the empty mass, not on top of the last one


def test_the_inertia_grows_with_the_mass(monkeypatch):
    from rua.host2.room import content_mass as CMA

    monkeypatch.setenv("HOST2_CONTENT_MASS", "1")
    inner, inv, g, scene = _room({"jar": 0.1}, {"jar": {"calcium_carbonate": 1.0}})
    CMA.start(inner, inv)
    assert g("jar") == 1100.0 and abs(float(scene["b_jar"].root_view.i[0, 0]) - 1.1) < 1e-5
