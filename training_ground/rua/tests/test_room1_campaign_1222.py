"""12-22: lab 1's second task in the room: its inventory against its verb list, the hood packing, the gold as the room plays it.  No simulator."""
from rua.tests.start_default import live_lists
import json
import math
from pathlib import Path

import numpy as np
import pytest
from rua.tests import needs

REPO = Path(__file__).resolve().parents[2]
TASK = "l6_lab1_acetanilide_campaign"
VERBS = json.loads((REPO / "rua/host2/checks/room/lab1_acetanilide_verbs.json").read_text())
INV = json.loads((REPO / f"rua/host2/room/inventories/{TASK}.json").read_text())


def verbs():
    return [v for c in VERBS["commands"] for v in c["verbs"]]


def key(loc):
    return f"{loc['instrument']}:{loc['slot']}" if loc.get("instrument") else f"{loc['place']}:{loc['position']}" if loc.get("place") else f"on:{loc.get('on')}"


def test_gold_of_the_room_passes_in_the_text_world():
    assert VERBS["gold_run"]["passed"] is True and VERBS["gold_run"]["score"] == 1.0
    assert VERBS["gold_changes"] == INV["gold_changes"] and set(VERBS["text_world_start"]) == set(INV["text_world_start"])


def test_inventory_names_everything_the_verbs_touch():
    items = {v["item"] for v in verbs() if v["verb_class"] in ("pick", "place", "pour", "pipette", "scrape", "uncap", "recap", "swirl") and v.get("item")}
    assert items <= set(INV["items"]) and set(VERBS["totals"]["items"]) == set(INV["items"])
    used = {u[1] for u in INV["uses"]}
    on = {v["target"] for v in verbs() if v["verb_class"] == "place" and str(v["target"]).endswith(":top")}
    down = {str(v["target"]) for v in verbs() if v["verb_class"] == "place"} - on
    assert down <= used
    assert {key(e["location"]) for e in INV["items"].values() if not e["location"].get("on")} <= used
    assert {k for k in used if k.split(":")[0].endswith("_pad")} == set(INV["pads"])


def test_no_place_without_a_body_in_the_room():
    assert not [u for u in INV["uses"] if u[1].split(":")[0] in ("glassware_cabinet", "hood_syringe_stand")]
    tool_verbs = {v["station"] for v in verbs() if v["verb_class"] in ("pipette", "scrape")}
    assert tool_verbs == set(INV["tools"])                      # every station with tool verbs has its tools
    assert len({key(l) for l in INV["text_world_start"].values()}) == len(INV["text_world_start"]) == 10


@live_lists
def test_first_tasks_shared_items_start_where_they_start_there():
    ester = json.loads((REPO / "rua/host2/room/inventories/l6_lab1_gc_monitored_ester.json").read_text())
    for cid, loc in ester["text_world_start"].items():
        if cid in INV["text_world_start"]:
            assert INV["text_world_start"][cid] == loc, cid
    assert not {"uses", "spawn", "same_unit", "gold_changes"} & set(ester)          # none of the new fields: the first task's scene is made as before


def test_gold_changes_replace_whole_lines_and_say_when_the_gold_moved_on():
    from rua.host2.room.gold import changed

    assert changed("a\n  r robot place x:1\nb", [["r robot place x:1", "r robot place y:2", "why"]]) == "a\n  r robot place y:2\nb"
    assert changed("r robot place x:12", [["r robot place x:12", "z", ""]]) == "z"
    two = [["a\nb\nc", "a\nz\nb", "a run of lines"], ["c", "d", "the line alone, elsewhere"], ["z", "c", ""]]
    assert changed("  a\n  b\n  c\nx\nc\nz", two) == "  a\n  z\n  b\nx\nd\nc"           # the new text is not looked at again
    with pytest.raises(RuntimeError):
        changed("r robot place x:12", [["r robot place x:1", "z", ""]])


def frame(du):
    return ((12.717, 1.425 - du), 0.0)


def _pack(things, solids=(), floor=((13.158, 0.838), (13.81, 2.139)), reach=0.70, sizes=None):
    from rua.host2.room import hood as H

    def ok(f, q):
        return q[0] - f[0][0] - 0.2727 <= reach and abs(q[1] - f[0][1]) < 0.30
    return H.pack(things, floor, [tuple(map(np.asarray, s)) for s in solids], [], frame, [("t", ok)], [0.0, -0.1, 0.1, -0.2, 0.2], **({"sizes": sizes} if sizes else {}))


def _pad(n):
    return {"name": n, "rect": ((0.0, 0.0), (0.15, 0.15)), "seats": [(0.075, 0.075, 0.945)], "pad": True}


LAB1 = (((13.16, 1.47), (13.77, 2.07)), ((13.28, 1.03), (13.55, 1.19)))


PAN = {"name": "pan", "rect": ((0.0, 0.0), (0.311, 0.222)), "seats": [(0.1, 0.111, 0.952), (0.211, 0.111, 0.952)], "pad": False}
STAND = {"name": "stand", "rect": ((0.0, 0.0), (0.192, 0.192)), "seats": [(0.016, 0.096, 1.11), (0.056, 0.027, 0.992), (0.056, 0.165, 1.097)], "pad": False, "back": True}


@pytest.mark.parametrize("th", [[PAN] + [_pad(f"P{i}") for i in range(7)], [PAN, STAND] + [_pad(f"P{i}") for i in range(6)]])
def test_hood_pack_lab1_everything_stands_free_on_the_floor(th):
    got, why = _pack(th, LAB1)
    assert why is None and set(got["at"]) == {t["name"] for t in th}
    c = got["cut"]
    R = [(np.asarray(t["rect"][0]) + (c if t["pad"] else 0) + got["at"][t["name"]], np.asarray(t["rect"][1]) - (c if t["pad"] else 0) + got["at"][t["name"]]) for t in th]
    for lo, hi in R:
        assert lo[0] >= 13.158 - 1e-5 and lo[1] >= 0.838 - 1e-5 and hi[0] <= 13.81 + 1e-5 and hi[1] <= 2.139 + 1e-5
        for l, h in LAB1:
            assert not (lo[0] < h[0] and hi[0] > l[0] and lo[1] < h[1] and hi[1] > l[1])
    for i, (a, b) in enumerate(R):
        for l, h in R[i + 1:]:
            assert not (a[0] < h[0] - 1e-6 and b[0] > l[0] + 1e-6 and a[1] < h[1] - 1e-6 and b[1] > l[1] + 1e-6)


def test_hood_pack_keeps_the_builds_spacing_when_it_fits_and_says_why_when_nothing_does():
    got, _ = _pack([_pad("a"), _pad("b")])
    assert (got["cut"], got["gap"], got["du"]) == (0.0, 0.02, 0.0)
    assert math.isclose(got["at"]["a"][0] + 0.075, 13.158 + 0.075, abs_tol=1e-6)            # the first named goes to the front
    none, why = _pack([_pad(f"p{i}") for i in range(30)], LAB1)
    assert none is None and "no spot for" in why


def test_milestones_of_the_second_task():
    from rua.host2.labtask import milestones as MS

    assert TASK in MS.TABLES and "l6_lab1_gc_monitored_ester" in MS.TABLES


# ------------------------------------------------------------------------------------------------ the room layer's part (a stand-in for the build's tables)
@pytest.fixture
def build(monkeypatch):
    import sys
    import types

    X = types.SimpleNamespace(PLACE_FURNITURE={"open_shelf": ("wire_shelf", "S"), "glass": ("cabinet_x", "G")}, SHARED_FURNITURE={})
    X.furniture_id = lambda p: X.SHARED_FURNITURE.get(p, p)
    X.storage_index = lambda: {"cabinet_x": {"slots": [{"name": "G1"}, {"name": "G2"}]}}
    pkg = types.ModuleType("matterix_tasks")
    pkg.__path__ = []
    ce = types.ModuleType("matterix_tasks.chemlab_embodied")
    ce.__path__ = []
    ce.crosswalk = X
    pkg.chemlab_embodied = ce
    for n, m in (("matterix_tasks", pkg), ("matterix_tasks.chemlab_embodied", ce), ("matterix_tasks.chemlab_embodied.crosswalk", X)):
        monkeypatch.setitem(sys.modules, n, m)
    return X


def _target(**kw):
    import types

    return types.SimpleNamespace(**{"rest_w": (0.0, 0.0, 1.0), "yaw_w": 0.0, "world_loc": {}, "key": None, "kind": "storage", "scene_obj": "pad_x", "station": "storage", "grasp": None, **kw})


def test_a_shelf_place_first_used_later_rides_the_rooms_unit(build):
    import types

    from rua.host2.room import place as P

    unit, park = P.T(t=(5.0, 0.0, 0.0), why="unit"), P.T(t=(0.0, 60.0, 0.0), why="park")
    A = {"units": {"open_shelf": ("room_shelf", "/World/x", unit)}, "lab_uses": True, "zones": {}, "zone_pads": {}, "park": park}
    made = {}

    def _t(loc, cid=None):
        return made.setdefault(loc["position"], _target(key=f"{loc['place']}:{loc['position']}"))
    sc = types.SimpleNamespace(_target=_t)
    P._wrap_targets(sc, A)
    t = sc._target({"place": "open_shelf", "position": "S7"})
    assert t.rest_w == (5.0, 0.0, 1.0) and t.world_loc == {"place": "open_shelf", "position": "S7"}
    assert sc._target({"place": "open_shelf", "position": "S7"}).rest_w == (5.0, 0.0, 1.0)            # asked again: not moved again
    assert P.target_anchor(dict(A, lab_uses=False), _target(world_loc={"place": "open_shelf"})) is park       # a task without 'uses': as before


def test_same_unit_enters_the_labs_name_and_takes_it_out_again(build, monkeypatch):
    import types

    from rua.host2.room import place as P

    P.STATE.pop("same_unit_added", None)
    world = types.SimpleNamespace(places={"glass": {"kind": "storage", "positions": ["G1", "G2"]}})
    spec = types.SimpleNamespace(containers={"mine": {"location": {"place": "glass", "position": "G1"}}, "builds": {"location": {"place": "glass", "position": "G2"}},
                                             "other": {"location": {"place": "desk", "position": "1"}}}, spawn={"mine", "builds", "other"})
    monkeypatch.setenv(P.ITEMS, "mine")
    monkeypatch.setenv(P.SAME_UNIT, json.dumps({"labs_cabinet": "glass"}))
    r = P.lab_world(spec, world)
    assert build.PLACE_FURNITURE["labs_cabinet"] == ("cabinet_x", "G") and build.furniture_id("labs_cabinet") == "glass"
    assert world.places["labs_cabinet"]["positions"] == ["G1", "G2"] and world.places["glass"]["positions"] == []
    assert set(spec.containers) == {"mine", "other"} and r["left_out"] == ["builds"]
    monkeypatch.delenv(P.SAME_UNIT)
    spec2, before = types.SimpleNamespace(containers={"builds": {"location": {"place": "glass", "position": "G2"}}}, spawn=None), dict(world.places)
    assert P.lab_world(spec2, world) == {"left_out": [], "same_unit": {}}
    assert "labs_cabinet" not in build.PLACE_FURNITURE and world.places == before and set(spec2.containers) == {"builds"}


def test_open_shelves_only_for_a_task_that_names_them(build, monkeypatch):
    import types

    from rua.host2.room import place as P

    built = types.SimpleNamespace(objects={"open_shelf": 1, "pad_y": 1}, articulated_assets={}, poses={"open_shelf": {"kind": "storage"}, "pad_y": {"kind": "pad"}})
    room = types.SimpleNamespace(unit_of_place=lambda p: "room_shelf" if p == "open_shelf" else None)
    monkeypatch.delenv("HOST2_ROOM_USES", raising=False)
    assert P.open_shelves(built, room) == []
    monkeypatch.setenv("HOST2_ROOM_USES", json.dumps([["c", "open_shelf:S3", "st"]]))
    assert P.open_shelves(built, room) == ["open_shelf"]


def test_unused_hood_things_in_an_instrument_or_a_fitted_thing_go(build):
    import types

    from rua.host2.room import hood as H
    from rua.host2.room import place as P

    built = types.SimpleNamespace(poses={"pad_a": {"pos": (0.5, 0.5, 0.9)}, "pad_b": {"pos": (0.2, 0.2, 0.9)}, "ring_off": {"pos": (-0.1, 0.5, 0.9)}, "pad_used": {"pos": (0.5, 0.5, 0.9)}, "far": {"pos": (9, 9, 1)}})
    half = lambda b, k: [np.asarray(b.poses[k]["pos"]) + np.array([sx * 0.07, sy * 0.07, 0.0]) for sx in (-1, 1) for sy in (-1, 1)]      # noqa: E731
    A = {"units": {}}
    args = (built, types.SimpleNamespace(containers={}), A, {"pad_used"}, P.T(), ((0.0, 0.0), (1.0, 1.0)))
    assert H.unused(*args, [(np.array([0.45, 0.45]), np.array([0.6, 0.6]))], [], half) == {"pad_a", "ring_off"}
    assert H.unused(*args, [], [(np.array([0.1, 0.1]), np.array([0.3, 0.3]))], half) == {"pad_b", "ring_off"}


def test_a_start_seed_deals_the_glassware_anew_and_nothing_else():
    from rua.host2.room import port as PT
    from rua.host2.room import starts as ST

    choices = [[key(l) for l in INV["text_world_start"].values() if key(l).startswith(p)] for p in ("storage_pad:", "reagent_shelf_a:")]
    inv = dict(INV, start_choices=INV.get("start_choices") or choices)
    seen = set()
    for seed in range(8):
        v = ST.vary(inv, seed)
        assert v == ST.vary(inv, seed)
        starts = {c: key(l) for c, l in v["text_world_start"].items()}
        assert len(set(starts.values())) == 10 and set(starts.values()) == {key(l) for l in inv["text_world_start"].values()}
        for c, k in starts.items():
            assert key(v["items"][c]["location"]) == k
            assert [c, k] in [u[:2] for u in v["uses"]] and k.split(":")[0] == key(inv["text_world_start"][c]).split(":")[0]
            assert c not in v["add"] or k in (key(v["add"][c]["location"]), key(v["add"][c]["l6_location"]))
        assert [u for u in v["uses"] if u[0] not in starts] == [u for u in inv["uses"] if u[0] not in starts] and set(v["pads"]) == set(inv["pads"])
        seen.add(tuple(sorted(starts.items())))
    assert len(seen) > 4
    before = PT.inventory(TASK)
    ST.set_start_seed(TASK, 3)
    try:
        assert ("start_choices" not in before) or PT.inventory(TASK)["start_seed"] == 3
    finally:
        ST.set_start_seed(TASK)
    assert PT.inventory(TASK) == before


def test_a_variant_file_is_read_only_when_asked_for(monkeypatch):
    from rua.host2.room import port as PT

    ester = "l6_lab1_gc_monitored_ester"
    monkeypatch.setenv("HOST2_ROOM_INVENTORY", "")
    assert "uses" not in PT.inventory(ester)
    monkeypatch.setenv("HOST2_ROOM_INVENTORY", f"{ester}=tools")
    v = PT.inventory(ester)
    assert v["tools"]["pads_fume_hood"] == "fume_hood:stand" and v["text_world_start"] == json.loads((REPO / f"rua/host2/room/inventories/{ester}.json").read_text())["text_world_start"]
    assert PT.inventory(TASK) == INV
    monkeypatch.setenv("HOST2_ROOM_INVENTORY", f"{ester}=nothing_of_this_name")
    with pytest.raises(FileNotFoundError):
        PT.inventory(ester)


@live_lists
def test_the_hexane_variant_draws_in_the_open_and_brings_the_bottle_back(monkeypatch):
    from rua.host2.room import gold as G, port as PT

    ester, pad = "l6_lab1_gc_monitored_ester", "analysis_pad:P6"
    monkeypatch.setenv("HOST2_ROOM_INVENTORY", f"{ester}=tools_hexane")
    v = PT.inventory(ester)
    d = json.loads((REPO / "rua/host2/checks/room/lab1_gc_ester_tools_hexane_verbs.json").read_text())
    vs = [x for c in d["commands"] for x in c["verbs"]]
    assert d["gold_run"]["passed"] and d["gold_run"]["score"] == 1.0
    draws = [x for x in vs if x["verb_class"] == "pipette" and x["item"] == "hexane_250ml_gc"]
    assert len(draws) == 5 and {x["station"] for x in draws} == {"pads_analysis"}                      # none under the GC bench's tier
    moves = [(x["verb_class"], x.get("target")) for x in vs if x.get("item") == "hexane_250ml_gc" and x["verb_class"] in ("pick", "place")]
    assert moves == [("pick", None), ("place", pad), ("pick", None), ("place", "ws_gc:P2")]
    busy = [x["k"] for x in vs if x["verb_class"] == "place" and x.get("target") == pad and x["item"] != "hexane_250ml_gc"]
    back = next(x["k"] for x in vs if x["verb_class"] == "place" and x.get("target") == "ws_gc:P2")
    assert busy and min(busy) > back                                                                    # the pad is another vial's only after the bottle left it
    assert pad in v["pads"] and ["hexane_250ml_gc", pad, "pads_analysis"] in v["uses"]
    assert len(v["gold_changes"]) == 1
    with pytest.raises(RuntimeError):
        G.changed("a gold without that line", v["gold_changes"])


def test_a_containers_mouth_is_no_place_of_its_own(build, monkeypatch):
    """12-22: "rbf_50ml_1:top" (the tube on the flask) rides the flask; taken for a bench place it is one thing too many in the hood and nothing there is fitted."""
    from types import SimpleNamespace as NS

    from rua.host2.room import place as P, spots as SP

    monkeypatch.setitem(P.STATE, "l6_location", {})
    scene = NS(containers={"reflux_tube_1": "RefluxTube1", "rbf_50ml_1": "Rbf1"}, instruments={}, start_targets={"reflux_tube_1": NS(kind="storage", rest_w=[0.0, 0.0, 0.0])})
    asked = []
    why = SP._room_spot(NS(poses={}), scene, NS(unit_of_place=lambda p: None), {"records": {}}, "reflux_tube_1", "rbf_50ml_1:top", "pads_fume_hood", {}, lambda *a, **k: asked.append(a))
    assert why is None and not asked


@live_lists
def test_the_rooms_gold_is_put_in_once(monkeypatch):
    """12-22: the hexane change contains the line it replaces; asked for twice it carried the bottle twice."""
    from rua.host2.room import gold as G

    ester = "l6_lab1_gc_monitored_ester"
    monkeypatch.setenv("HOST2_ROOM_INVENTORY", f"{ester}=tools_hexane")
    task = {"gold": "a\nr robot uncap hexane_250ml_gc\nb"}
    once = G.room_gold(task, ester)
    assert once["gold"].count("r robot pick hexane_250ml_gc") == 1 and G.room_gold(once, ester) is once and "gold_of_room" not in task


# ---- 12-22, places named by hand (inventory fields arrange, record_shift, station_shift) ----
def _gen(name):
    import importlib.util

    f = REPO / "rua" / "host2" / "checks" / "room" / "room1_1222" / f"{name}.py"
    sp = importlib.util.spec_from_file_location(name, f)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def _inv(name):
    return json.loads((REPO / "rua" / "host2" / "room" / "inventories" / f"{name}.json").read_text())


@live_lists
def test_the_ester_room_and_its_generator_agree():
    inv, g = _inv("l6_lab1_gc_monitored_ester.tools"), _gen("make_ester_tools")
    assert inv["arrange"] == g.ARRANGE and inv["record_shift"] == g.RECORD_SHIFT and g.RECORD_SHIFT["waste_org_rotavap"]["env"] == "HOST2_WASTE_FRONT"
    assert inv["tools"]["ws_gc"] == "storage:stand" and "gold_changes" not in inv              # a tool at the GC; the gold and its verb numbers are the standard ones
    own = _inv("l6_lab1_gc_monitored_ester")
    assert not {"arrange", "record_shift", "station_shift"} & set(own) and inv["text_world_start"] == own["text_world_start"]




def _solids():
    """(name, lo, hi) of the room's instruments, storage units and props of lab 1 in the env frame."""
    needs.lab()
    from rua.host2.room import place as P
    from rua.host2.room import tables as TB

    from rua.host2.room import spots as SP

    off, out = np.asarray(P.ROOM_OFFSET, float), []
    for it in TB.load("lab1").layout.get("items") or []:
        if it.get("kind") in ("inst", "sto"):
            boxes = [(it["bmin"], it["bmax"])]
            if it.get("name") == "radleys_mya4_01":                                               # its box holds free deck beside the front panel: its own collision shapes, as spots.py takes them
                boxes = SP.asset_parts(it["usd"]) or boxes
            for a, b in boxes:
                lo, hi = TB.aabb_of(it["M"], a, b)
                out.append((it.get("name"), np.asarray(lo, float) + off, np.asarray(hi, float) + off))
    return out


# 12-22: these two stand inside the outline of the Radleys but beside its body: height map of the running room, floor (0.940 m) free from y 1.46 to 1.615, x 13.18 to 13.38;
# the waste bottle was put there and taken from there by the hand (k 30, 197: judged OK)
GAP = {("pad hood_pad:P6", "radleys_mya4_01"), ("pad hood_pad:R1", "radleys_mya4_01")}






def test_a_record_bottle_moves_only_when_the_inventory_says_so(monkeypatch):
    from rua.host2.room import carrier as C
    from rua.host2.room import place as P

    monkeypatch.setitem(C.STATE, "inv", _inv("l6_lab1_gc_monitored_ester"))
    assert not P.record_shift("hexane_250ml_gc").any()
    monkeypatch.setitem(C.STATE, "inv", _inv("l6_lab1_gc_monitored_ester.tools"))
    assert np.allclose(P.record_shift("hexane_250ml_gc"), [0.2824, -0.0206, 0.0]) and not P.record_shift("dodecane_100ml").any()


def test_host_and_driver_take_the_same_room_by_default(monkeypatch):
    """The launcher names it for the host; a driver (start seeds, gold) reads the default of the inventory reader: the two must say the same."""
    import re

    from rua.host2.room import port as PO

    sh = (REPO / "rua" / "rl_lab" / "host_up.sh").read_text()
    assert re.search(r"^\s*RUA_OVERLAY=.*\bHOST2_ROOM_INVENTORY=\$\{HOST2_ROOM_INVENTORY-([^\s}]+)\}", sh, re.M).group(1) == PO.DEFAULT_ROOMS      # 12-23: an exported value counts
    t = "l6_lab1_gc_monitored_ester"
    monkeypatch.delenv("HOST2_ROOM_INVENTORY", raising=False)
    assert "arrange" in PO.inventory(t)
    monkeypatch.setenv("HOST2_ROOM_INVENTORY", "another_task=x")                   # a variant of another task leaves this one's default alone
    assert "arrange" in PO.inventory(t)
    for off in ("", f"{t}="):
        monkeypatch.setenv("HOST2_ROOM_INVENTORY", off)
        assert "arrange" not in PO.inventory(t) and "uses" not in PO.inventory(t)
