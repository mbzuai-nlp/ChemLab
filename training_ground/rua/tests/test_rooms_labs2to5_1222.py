"""labs 2-5 in the robot host, the parts that need no simulator (tables, inventories, doable rows, milestone tables, the level-bore and clamp rules on stand-ins)."""
import json
import math
import os
import sys
import types
from pathlib import Path

import pytest

from rua.host2 import room as ROOM
from rua.host2.labtask import doable as DO
from rua.host2.room import tables as T
from rua.tests import needs

R = Path(__file__).resolve().parents[1]
TASKS = {"l6_lab2_icp_calibration": "lab2", "l6_lab2_water_panel": "lab2", "l6_lab3_cuo_reduction": "lab3", "l6_lab3_calcination": "lab3", "l6_lab4_sensitiser_qc_photoox": "lab4",
         "l6_lab4_plga_np_size": "lab4", "l6_lab5_spray_dried_mannitol": "lab5", "l6_lab5_parr_hydrogenation": "lab5"}


def verbs(task):
    d = json.loads((R / "host2/checks/room" / f"{task[3:]}_verbs.json").read_text())
    return [v for c in d["commands"] for v in c.get("verbs") or []]


def inv(task):
    return json.loads((R / "host2/room/inventories" / f"{task}.json").read_text())


@pytest.mark.parametrize("task", sorted(TASKS))
def test_inventory_covers_the_gold(task):
    """Every item the verbs name is in the inventory (items, cylinders, or a part the lab counts itself), every station is one of the lab's."""
    needs.lab()
    room, i = T.load(TASKS[task]), inv(task)
    known = set(i["items"]) | set(i.get("add") or {}) | set(i.get("cylinders") or {})
    vs = verbs(task)
    assert not {v["station"] for v in vs} - set(room.stations)
    assert not {v["item"] for v in vs if v["verb_class"] in ("pick", "place", "pour", "uncap", "recap") and v.get("item")} - known
    assert not {s for _c, _k, s in i["uses"] if s} - set(room.stations)          # (None: the start place of an item nobody fetches)
    assert i["carrier"].count("/") == 2 and i["task"] == task


def test_every_lab_has_its_files():
    needs.lab()
    for n in range(1, 6):
        lab = ROOM.lab_of(f"room:lab{n}")
        assert all(Path(lab[k]).exists() for k in ("stage", "tables", "runtime", "inventory")), lab["lab"]


def test_desiccator_stands_where_an_arm_reaches():
    needs.lab()
    room = T.load("lab5")
    yaw, unit = room.facing_yaw("desiccator_a2")
    x, y = room.stations["desiccator_a2"]["xy"]
    assert unit == "duran_desiccator_dn250_01" and math.isclose(yaw, -math.pi / 2, abs_tol=1e-5) and y > 7.05      # beyond the desiccator, facing back to it
    r3 = T.load("lab3")                                                                                             # lab 3 the same (its desiccator is 0.25 m from the north edge of a 1.5 m bench)
    assert r3.stations["desiccator_a2"]["xy"] == ([10.225, 4.425] if os.environ.get("HOST2_LID_REPAIR") == "1" else [10.225, 2.225]) and r3.stations["desiccator_c1"]["xy"] == [6.675, 8.775]   # the other stations keep their tables


def _floor(lab):
    needs.lab()
    from rua.host2 import bodies as B
    from rua.host2.room import nav as N

    room, ad = T.load(lab), B.get("unitree_g1d_dex3")
    occ, fp = N.Occupancy(room), ad.footprint_m(None)
    r = max(-fp[2], fp[3]) + 0.03
    tab = N.stations_for_body(room, occ, ad, r, fp)
    return room, occ, r, tab.get("stations", tab)


def test_parrs_stations_have_a_way_to_them():
    """Walks are placed, not driven, in training: a station must be one a body can walk to.  The body stands in front of the N2 cylinder it turns; the H2 cabinet is behind the
    lab's cage (gate shut, no part of it moves): the body stands outside, and no way leads in, however thin the body."""
    room, occ, r, st = _floor("lab5")
    a = st["pads_bench"]["frame_xy"]
    assert not [s for s in {v["station"] for v in verbs("l6_lab5_parr_hydrogenation")} if not occ.path(a, st[s]["approach_xy"], r)["ok"]]
    it = room.items["cyl_n2_rb"]
    lo, hi = T.aabb_of(it["M"], it["bmin"], it["bmax"])
    assert abs(0.5 * (lo[0] + hi[0]) - st["cylinder_rack_rb"]["frame_xy"][0]) < 0.05
    assert st["gas_cabinet_flammable"]["frame_xy"][0] > 2.02 and not occ.path(a, (1.2, 7.3), 0.05)["ok"]


def test_a_body_with_an_item_in_its_hand_gets_through_every_gap_of_its_tasks():
    """Measured with a vial in a hand (live_gold3): the outline 0.77 x 0.85 m, the disc 0.595 m in radius.  The way into lab 5's reactor bay takes a disc of at most 0.575 m: no way for the disc, and
    the walk was driven straight at the bay's wall.  The outline goes through; nothing else in the ten tasks ever asks for it (lab 1 and the rest: path() has a way)."""
    left, right, disc = (-0.299, 0.4741, -0.2925, 0.5621), (-0.299, 0.4741, -0.5649, 0.2925), 0.596
    from rua.rl_lab import fleet

    asked, floors, way = {}, {}, {}
    assert set(TASKS) < set(fleet.VERBS) and len(fleet.VERBS) == 10
    for t, f in fleet.VERBS.items():
        lab = t.split("_")[1]
        room, occ, r, st = floors[lab] = floors.get(lab) or _floor(lab)
        here, held, legs = "pads_bench", False, set()
        for v in (x for c in json.loads(Path(f).read_text())["commands"] for x in c.get("verbs") or []):
            if v["verb_class"] in ("pick", "place"):
                held = v["verb_class"] == "pick"
            elif v["verb_class"] == "base":
                if held and v["station"] != here and here in st and v["station"] in st:
                    legs.add((here, v["station"]))
                here = v["station"]
        for a, b in sorted(legs):
            A, C = st[a]["approach_xy"], st[b]["approach_xy"]
            if way.setdefault((lab, *sorted((a, b))), None) is None:                         # one floor, both ways
                way[(lab, *sorted((a, b)))] = occ.path(A, C, disc)["ok"]
            if not way[(lab, *sorted((a, b)))]:
                asked.setdefault(t, []).append((a, b))
                assert all(occ.path_outline(A, C, fp).get("outline") for fp in (left, right)), (t, a, b)
    assert set(asked) == {"l6_lab5_parr_hydrogenation"} and ("parr_4591", "pads_fume_hood") in asked["l6_lab5_parr_hydrogenation"]
    room, occ, r, st = floors["lab5"]
    A, C = st["pads_fume_hood"]["approach_xy"], st["parr_4591"]["approach_xy"]
    assert not occ.path_outline(A, C, (-0.385, 0.385, -0.60, 0.60))["ok"]                    # 1.20 m wide: the gap is narrower
    assert not occ.path_outline(A, (1.2, 7.3), left)["ok"]                                   # nor into the cage of the gas cabinet


def test_cylinders_of_a_cabinet_and_of_a_stand_are_hosted_together(monkeypatch):
    """Parr: H2 in the gas cabinet (the build's own, on its seat), N2 on a stand; a task with stands only keeps the numbering it had (lab 3)."""
    from rua.host2.room import carrier as C

    class Sc:
        def _world_cylinders(self):
            return {}
    _with(monkeypatch, scene_more=types.SimpleNamespace(EmbodiedSceneMore=Sc, cylinder_parts=lambda t: t != "no_model"))
    try:
        for task, want in (("l6_lab5_parr_hydrogenation", {"cyl_h2_1": ("G3", "gas_cabinet_flammable"), "cyl_n2_rb": ("C2", "cylinder_rack")}),
                           ("l6_lab3_cuo_reduction", {"cyl_ar_10l_tf1": ("C1", "cylinder_rack"), "cyl_h2n2_1": ("C2", "cylinder_rack")})):
            C._host_cylinders(inv(task)["cylinders"])
            sc = Sc()
            sc.cylinder_place = {}
            got = sc._world_cylinders()
            assert {c: (got[c][1], sc.cylinder_place[c]) for c in got} == want
    finally:
        Sc._world_cylinders = C.STATE.pop("cyl")[1]


def decided(key) -> bool:
    """a frozen version's own table gives further steps to the helper: that row says why.  Never so in the live repo."""
    from rua.tests.start_default import OWN_LISTS

    row = json.loads((Path(DO.__file__).parents[2] / "rl_lab/doable/unitree_g1d_dex3.json").read_text()).get(key) or {}
    return OWN_LISTS and row.get("state") == "impossible" and bool(row.get("note"))


def test_impossible_rows_match_what_was_measured():
    say = {t: DO.impossible("unitree_g1d_dex3", t) for t in (*TASKS, "l6_lab1_gc_monitored_ester")}
    got = {t: sorted({(v["verb_class"], v.get("item")) for v in verbs(t) if v["verb_class"] != "base" and say[t](v)}) for t in TASKS}
    pan = [v for v in verbs("l6_lab2_icp_calibration") if v["verb_class"] == "pipette" and "mt_xpr204e" in json.dumps(v)]               # onto the balance's pan: the planner sees the scene's
    assert len(pan) == 3 and not any(say["l6_lab2_icp_calibration"](v) for v in pan)                                                    # doors since 12-22 20:00 (done by hand: k 28, 172)
    assert not {("valve", "cyl_ar_10l_tf1"), ("regulator", "cyl_ar_10l_tf1")} & set(got["l6_lab3_cuo_reduction"])                     # 12-23 17:30: the cart stands in the nook (HOST2_GAS_CAGE=lab3), by hand 2 of 3 and 3 of 5: asked again
    assert ("valve", "cyl_h2n2_1") not in got["l6_lab3_cuo_reduction"]
    from rua.tests.start_default import fitted

    assert (("pour", "minispray_collection_vessel") in got["l6_lab5_spray_dried_mannitol"]) is not fitted("HOST2_SPRAY_VESSEL")      # poured by hand with the vessel that a hand can hold
    parr = "l6_lab5_parr_hydrogenation"
    hand = [v for v in verbs(parr) if v["verb_class"] != "base"]
    vessel = [v for v in hand if v["verb_class"] in ("pipette", "scrape") and "parr_4591_vessel" in (v["item"], v["target"])]          # the vessel is a link of the reactor, planned where it stands (room/parts.py; k 33 by hand)
    caged = [v for v in hand if v["station"] == "gas_cabinet_flammable"]                                                                # behind the lab's cage
    lines = [v for v in hand if v["verb_class"] in ("connect", "disconnect") and "parr_4591_vessel:gas_in" in json.dumps(v)]              # the tube ends stand beside the reactor (room/plug2.py; k 77, 90 by hand)
    # 12-22: the cage's gate stands open (rua/host2/gas_cage.py), door, regulator and valve behind it were done by hand: nothing of this task is impossible any more
    assert (len(vessel), len(caged), len(lines)) == (12, 16, 8) and not [v["instruction"] for v in hand if say[parr](v) and not decided(say[parr](v))]      # nothing here is impossible; a version of the training may leave steps to the helper, each by somebody's written word
    assert not any(say["l6_lab1_gc_monitored_ester"](v) for v in caged)                                                                 # the same cabinet stands free in lab 1
    assert not say["l6_lab5_spray_dried_mannitol"]({"verb_class": "pick", "item": "mannitol_sd_ref", "from_place": "desiccator_a2:P1-01"})      # the desiccator's lid comes off (rua/host2/lid_repairs.py)


def _with(monkeypatch, **mods):
    pkg = types.ModuleType("matterix_tasks")
    sub = types.ModuleType("matterix_tasks.chemlab_embodied")
    pkg.chemlab_embodied = sub
    monkeypatch.setitem(sys.modules, "matterix_tasks", pkg)
    monkeypatch.setitem(sys.modules, "matterix_tasks.chemlab_embodied", sub)
    for k, v in mods.items():
        setattr(sub, k, v)
        monkeypatch.setitem(sys.modules, f"matterix_tasks.chemlab_embodied.{k}", v)


class _Hold:
    """labware_clamp.ClampHold's part used here: held until its jaws are open."""

    def __init__(self, ex):
        self.ex, self.state = ex, "held"
    held = property(lambda self: self.state == "held")
    pinned = property(lambda self: self.state in ("pinned", "held"))


class _Ex:
    """executor.IntegratedExecutor's clamp part on stand-ins, with the build's own order of things."""
    CLAMP_OPEN_S = 2.0

    def __init__(self):
        self.jaws, self.told, self.joint, self.off = (0.0, 0.0), (0.0, 0.0), False, []
        self.env = types.SimpleNamespace(scene={"clamp": 1})
        self.scene = types.SimpleNamespace(containers={"tube_1": "tube_1", "vial": "vial"},
                                           target=lambda loc, cid: types.SimpleNamespace(kind="clamp" if loc.get("place") == "hood_clamp" else "pad", scene_obj="clamp"))
        self._mount_joints = types.SimpleNamespace(on={"syringe": {"iid": "ic", "slot": "port"}}, joint_off=lambda n: (self.off.append(n), self._mount_joints.on.pop(n)))

    def _dclamp_state(self, name, env_i=0):
        return self.__dict__.setdefault("dclamps", {}).setdefault(name, {"hold": None, "closing": False, "obj": None, "arm": None, "hold_set": False, "name": name, "env": 0})

    def grab(self, obj):
        self._dclamp_state("clamp").update(hold=_Hold(self), closing=True, obj=obj, hold_set=True, joint_on=True)
        self.jaws, self.told, self.joint = (0.067, 0.067), (0.067, 0.067), True

    def _dclamp_jaws(self, name, q, env_i=0):
        self.told = tuple(q)

    def _dclamp_joint_sync(self, name, c):
        c["joint_on"] = self.joint = bool(c.get("hold") is not None and c["hold"].pinned)

    def _dclamp_wait(self, name, until, seconds):
        for _ in range(int(seconds / 0.1)):
            if until():
                break
            self._dclamp_step()
        return seconds

    def _dclamp_step(self):
        self.jaws = tuple(j + max(-0.02, min(0.02, t - j)) for j, t in zip(self.jaws, self.told))      # the jaws take a few steps
        for c in self.dclamps.values():
            h = c["hold"]
            if h is None:
                continue
            if not c["closing"] and max(self.jaws) < 0.01:
                h.state = "free"
            self._dclamp_joint_sync("clamp", c)
            if h.held and not c["hold_set"]:
                self.told, c["hold_set"] = (0.067, 0.067), True

    def _dclamp_open(self, name, env_i=0):
        c = self._dclamp_state(name)
        h = c["hold"]
        c.update(closing=False, hold_set=False)
        self._dclamp_jaws(name, (0.0, 0.0))
        self._dclamp_wait(name, lambda: h is None or h.state == "free", self.CLAMP_OPEN_S)
        c.update(hold=None, obj=None)


def _clamped(monkeypatch):
    from rua.host2.room import holds as H

    m4 = types.SimpleNamespace(_detach=lambda ex, obj, keep="": [], _seat=lambda ex, obj, p: "slot")
    _with(monkeypatch, mya4_setup=m4)
    ex = _Ex()
    return H, m4, ex


def test_a_clamp_lets_go_of_what_is_written_elsewhere(monkeypatch):
    H, m4, ex = _clamped(monkeypatch)
    ex.grab("tube_1")
    ex._dclamp_open("clamp")                                       # the build's own way: record gone, jaws shut, joint on
    assert ex.jaws == (0.067, 0.067) and ex.joint
    ex = _Ex()
    H.install(ex)
    ex.grab("tube_1")
    assert m4._detach(ex, "tube_1") == ["clamp/clamp"] and max(ex.jaws) < 0.01 and ex.told == (0.0, 0.0) and not ex.joint and ex.dclamps["clamp"]["hold"] is None
    assert m4._detach(ex, "tube_1") == []
    assert m4._seat(ex, "syringe", None) == {"mount": "ic:port"} and m4._seat(ex, "tube_1", None) == "slot"
    assert m4._detach(ex, "syringe") == ["ic/mount"] and ex.off == ["syringe"]


def test_a_clamp_opens_for_the_hand_that_picks_and_only_for_it(monkeypatch):
    H, _m4, ex = _clamped(monkeypatch)
    H.install(ex)
    ex.grab("tube_1")
    grips = set()
    sess = types.SimpleNamespace(_body_grips=lambda: grips)
    assert H.verb(ex, "pick", "vial", None, sess) is None          # another item's pick has nothing to do with the clamp
    end = H.verb(ex, "pick", "tube_1", None, sess)
    ex._dclamp_step()
    assert ex.jaws == (0.067, 0.067) and ex.joint                  # no hand on it: it stays shut
    grips.add("tube_1")
    for _ in range(6):
        ex._dclamp_step()
    assert ex.jaws == (0.0, 0.0) and not ex.joint and ex.dclamps["clamp"]["hold"] is None
    end()
    ex.grab("tube_1")
    for _ in range(6):
        ex._dclamp_step()                                          # steadied by a hand in another verb: shut
    assert ex.jaws == (0.067, 0.067) and ex.joint


def test_a_place_into_a_clamp_arms_it(monkeypatch):
    H, _m4, ex = _clamped(monkeypatch)
    H.install(ex)
    assert H.verb(ex, "place", "vial", {"place": "bench_pad", "position": "P1"}, None) is None
    end = H.verb(ex, "place", "tube_1", {"place": "hood_clamp", "position": "C1"}, None)
    assert ex.dclamps["clamp"]["arm"] == "tube_1"
    end()
    assert ex.dclamps["clamp"]["arm"] is None


def test_level_axis_turn():
    from rua.host2.room import bores as B

    for a in ((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.6, 0.0, 0.8)):
        x, y, z, w = B._q_z_to(a)
        up = (2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y))
        assert all(math.isclose(u, v, abs_tol=1e-9) for u, v in zip(up, a)), a


def test_a_place_on_a_part_that_moves_is_asked_again(monkeypatch):
    """The fast list of an item's places keeps them; a place that rides on a part of an instrument (the mixer's block, a port that sinks) must follow the part."""
    from rua.host2 import fastpaths_rules as FR

    asked = []

    class Sc:
        def __init__(self):
            self._target_cache, self.lays, self.instruments, self.z = {1: 1}, {}, ["mixer", "balance"], {"block": 1.2}
            self.cid_of, self.start_targets, self.containers, self.current_locs = {"cart": "cart"}, {}, {}, {}

        def target(self, loc, cid=None):
            asked.append(loc["slot"])
            return types.SimpleNamespace(key=loc["slot"], world_loc=dict(loc), rest_w=(0.0, 0.0, self.z["block"] if loc["slot"] == "seat" else 0.9))

    class Ex:
        def __init__(self, sc):
            self.scene, self.world = sc, types.SimpleNamespace(bridges={"mixer": types.SimpleNamespace(slots={"seat": 1}), "balance": types.SimpleNamespace(slots={"pan": 1})})
            eye = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
            self._occ = types.SimpleNamespace(_target_link=lambda t: ("mixer", "block") if t.key == "seat" else (None, None), _delta=lambda iid, ln: (eye, (0.0, 0.0, sc.z["block"]), (0.0, 0.0, 1.2)))

        def pose(self, o):
            return (0.0, 0.0, 0.9), (0.0, 0.0, 0.0, 1.0)

        def held(self, o):
            return False

        def where(self, o):
            return None, "", {}

        def _on_carrier_targets(self, obj, cid):
            return []

        def _candidate_targets(self, obj):
            raise AssertionError("the fast list is on")
    mod, wp = types.ModuleType("fake3.chemlab_embodied.executor"), types.ModuleType("fake3.chemlab_embodied.where_places")
    mod.Ex, mod.WHERE_ON_NOW, wp.world_place_targets = Ex, True, lambda ex, cid: []
    for k in [k for k in sys.modules if k.endswith("chemlab_embodied.executor")]:
        monkeypatch.delitem(sys.modules, k)
    monkeypatch.setitem(sys.modules, "fake3.chemlab_embodied.executor", mod)
    monkeypatch.setitem(sys.modules, "fake3.chemlab_embodied.where_places", wp)
    lab, was = Ex._candidate_targets, (FR.CANDS["on"], FR.CLOCK["on"])
    FR.CLOCK["on"] = True
    try:
        assert FR.install_candidates()["candidates"] == "on"
        sc = Sc()
        sc.cap_pad, sc.extra_candidates = (lambda st: None), (lambda cid: [])
        ex = Ex(sc)
        z = lambda: {t.key: t.rest_w[2] for t in ex._candidate_targets("cart") if t is not None}
        assert z() == {"seat": 1.2, "pan": 0.9} and asked == ["seat", "pan"]
        FR.CLOCK["steps"] += 1
        assert z()["seat"] == 1.2 and asked == ["seat", "pan"]      # nothing moved: the kept list
        sc.z["block"] = 1.0
        FR.CLOCK["steps"] += 1
        assert z() == {"seat": 1.0, "pan": 0.9} and asked == ["seat", "pan", "seat"]      # the block turned: its place only
    finally:
        Ex._candidate_targets = lab
        FR.CANDS["on"], FR.CLOCK["on"] = was


def test_follow_flags_are_authored_before_the_physics_starts():
    """12-22 (lab5): the room runtime's first Set() of a stock bottle's contact flag must not be a resync (PhysX then puts every body back to its start pose)."""
    pytest.importorskip("pxr")
    from pxr import Sdf, Tf, Usd, UsdPhysics

    from rua.host2.room import place as P

    ref = Usd.Stage.CreateInMemory()
    b = ref.DefinePrim("/World/L6/Labware/b", "Xform")
    UsdPhysics.RigidBodyAPI.Apply(b)
    b.CreateAttribute(P.FOLLOW_FLAG, Sdf.ValueTypeNames.Bool).Set(False)
    ref.DefinePrim("/World/L6/Labware/fixed", "Xform")
    seen = {}
    for ahead in (False, True):
        st = Usd.Stage.CreateInMemory()
        st.DefinePrim("/room", "Xform").GetReferences().AddReference(ref.GetRootLayer().identifier, "/World")
        if ahead:
            assert P.author_follow_flags(st, "/room") == 1
        got = []
        k = Tf.Notice.Register(Usd.Notice.ObjectsChanged, lambda n, s: got.extend(str(p) for p in n.GetResyncedPaths()), st)
        a = st.GetPrimAtPath("/room/L6/Labware/b").GetAttribute(P.FOLLOW_FLAG)
        a.Set(True)
        assert a.Get() is True
        k.Revoke()
        seen[ahead] = got
    assert seen[False] and not seen[True]
