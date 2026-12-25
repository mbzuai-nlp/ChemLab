"""12-11 (amendment PF): the scene-inventory fixes found in round 1211_0802 and the no-model preflight (CPU only, fake world)."""
import json
import sys
import tempfile
import types

import pytest

from robot_harness.executors import rua as RE


class WorldError(Exception):
    def __init__(self, code, message="", fix="", changed="no"):
        super().__init__(message)
        self.code, self.message, self.fix, self.changed = code, message, fix, changed


class C:
    def __init__(self, cid, loc):
        self.id, self.location = cid, loc

    def agent_view(self):
        return {"id": self.id, "where": str(self.location), "cap": None, "looks": "", "label": self.id, "type": "t", "you_added": []}


class Bath:
    id = "ice_bath"

    def agent_row(self):
        return {"id": "ice_bath", "station": "fume_hood", "where": "", "cap": None, "looks": "", "label": "bath"}


class World:
    """The parts of chemlab's world.World the wrapper touches (agent_list as chemlab writes it)."""

    def __init__(self):
        self.containers = {c.id: c for c in (C("jar", {"place": "bench_pad", "position": "P1"}),
                                             C("salt_lot", {"place": "characterization_pad", "position": "P1"}),
                                             C("stock_1l", {"place": "solvent_cabinet", "position": "S1"}),
                                             C("saturator", {"place": "hood_pad", "position": "P1"}))}
        self.baths = {"ice_bath": Bath()}

    def station_of(self, loc):
        return {"bench_pad": "bench", "characterization_pad": "characterization", "solvent_cabinet": "storage",
                "hood_pad": "fume_hood"}.get(loc.get("place"), "fume_hood" if loc.get("place") == "ice_bath" else None)

    def agent_list(self, key=None):              # chemlab world.World.agent_list (frozen copy): agent_view of EVERY container
        out = []
        for c in self.containers.values():
            v = c.agent_view()
            if key is not None and key not in (c.location.get("place"), c.location.get("instrument"), self.station_of(c.location)):
                continue
            v["station"] = self.station_of(c.location)
            out.append(v)
        for b in self.baths.values():
            if key is None or key in (b.id, "fume_hood"):
                out.append(b.agent_row())
        return out

    def occupant(self, loc):
        return None


def _world():
    w = World()
    mod = types.ModuleType("fake_chemlab_world")
    mod.WorldError = WorldError
    sys.modules["fake_chemlab_world"] = mod
    World.__module__ = "fake_chemlab_world"
    return w


def _inner(have, lays=("bench", "analysis", "fume_hood", "storage", "workup"), instruments=("mt_xpr204e",)):
    return types.SimpleNamespace(scene=types.SimpleNamespace(containers={c: c for c in have}, lays={k: None for k in lays},
                                                             instruments={i: None for i in instruments}),
                                 env=types.SimpleNamespace(scene={}))


def test_inventory_listing_never_reads_a_hidden_containers_view():
    """1211_0802 defect 1: the wrapper called chemlab's agent_list, which read every container's agent_view, and a hidden container's
    agent_view raises NOT_THERE (PR-4) -> `chemlab list --inventory` INTERNAL (WorldError) whenever anything was hidden."""
    w = _world()
    hidden = RE.install_scene_inventory(w, _inner(["jar"]), spawn={"jar", "salt_lot"})
    assert hidden == {"stock_1l", "saturator"}
    with pytest.raises(WorldError) as e:
        w.containers["stock_1l"].agent_view()
    assert e.value.code == "NOT_THERE"
    ids = [r["id"] for r in w.agent_list()]
    assert ids == ["jar", "salt_lot", "ice_bath"]
    assert [r["id"] for r in w.agent_list("characterization")] == ["salt_lot"]
    assert [r["id"] for r in w.agent_list("storage")] == []
    assert [r["id"] for r in w.agent_list("fume_hood")] == ["ice_bath"]
    # the pre-fix behaviour, for the record: chemlab's own agent_list over the same world raises
    with pytest.raises(WorldError):
        World.agent_list(w)


def test_spawn_items_without_a_body_stay_visible_and_go_to_the_scripted_path():
    """1211_0802 defect 2 (salt_lot): a container of the scene's spawn set the scene could not host is listed, never NOT_THERE; its
    verbs follow the scripted path (NOT_HOSTED, symbolic) like the reference route."""
    w = _world()
    ex = RE.RuaExecutor(policy="session", fallback="scripted", rows_path=tempfile.mkdtemp() + "/tasks.jsonl")
    ex.inner = _inner(["jar"])
    ex.session_kind = "isaac"
    ex.absent = RE.install_scene_inventory(w, ex.inner, spawn={"jar", "salt_lot"})
    ex.not_hosted = set(w.rua_not_hosted)
    ctx = types.SimpleNamespace(plan={}, world=w)
    assert ex._absent_named(["salt_lot"], ctx, "pick") == []
    assert "salt_lot" in ex._not_hosted("pick", ["salt_lot"], ctx)
    assert ex._not_hosted("pick", ["jar"], ctx) is None
    assert ex._absent_named(["stock_1l"], ctx, "pick") == ["stock_1l"]
    # connect / disconnect name ports: the port rule decides (1211_0802: `robot connect alicat:outlet saturator:gas_in` NOT_THERE)
    assert ex._absent_named(["alicat_mc_1slpm_rev6:outlet", "saturator:gas_in"], ctx, "connect") == []
    assert ex._absent_named(["saturator:gas_in"], ctx, "disconnect") == []


def test_goto_a_station_the_scene_does_not_build_is_not_hosted():
    """1211_0802 defect 3: goto characterization in a scene without that station read NOT_AT_STATION (the RUA had to pick another
    scene station); the scripted goto says NOT_HOSTED there (travel symbolic)."""
    ex = RE.RuaExecutor(policy="session", fallback="scripted", rows_path=tempfile.mkdtemp() + "/tasks.jsonl")
    ex.inner = _inner(["jar"])
    ex.session_kind = "isaac"
    ctx = types.SimpleNamespace(plan={})
    assert "characterization" in ex._not_hosted("goto", ["characterization"], ctx)
    assert ex._not_hosted("goto", ["bench"], ctx) is None
    assert ex._instrument_unbuilt("antonpaar_psa1190") is True
    assert ex._instrument_unbuilt("mt_xpr204e") is False


def test_no_spawn_set_keeps_the_old_rule():
    w = _world()
    hidden = RE.install_scene_inventory(w, _inner(["jar"]), spawn=None)
    assert hidden == {"salt_lot", "stock_1l", "saturator"} and not w.rua_not_hosted


TRACE = {"containers_touched": {"jar": {}, "vial": {}}, "places_used": ["bench_pad"], "bridges": ["mt_xpr204e"],
         "instruments_touched": ["mt_xpr204e"], "robot_start": {"station": "bench"},
         "requests": [{"argv": ["chemlab", "robot", "goto", "analysis"]}, {"argv": ["chemlab", "robot", "pick", "jar"]},
                      {"argv": ["chemlab", "robot", "place", "mt_xpr204e:pan"]},
                      {"argv": ["chemlab", "robot", "pour", "--to", "vial", "--volume", "1mL"]},
                      {"argv": ["chemlab", "robot", "connect", "a:out", "b:in"]},
                      {"argv": ["chemlab", "robot", "goto", "bench"]}],
         "trace": [{"req": 1, "verb": "pick", "station_before": "analysis", "station": "analysis",
                    "pre_locations": {"jar": {"place": "bench_pad", "position": "P1"}}},
                   {"req": 4, "verb": "connect", "station_before": "analysis"}]}


def test_robot_verbs_refuse_a_hidden_item_before_reach_checks():
    """Preflight finding (round 1211_1101): `robot pick expansion_adapter_1` answered NOT_AT_STATION "... is at the storage; goto storage
    first" - chemlab's reach check ran before the executor and named the place of an object that is not there."""
    w = _world()

    class Robot:
        def pick(self, cid):
            raise WorldError("NOT_AT_STATION", "%s is at the storage" % cid)

        def pour(self, to, volume=None, all_=False, mass=None):
            return "poured"
    w.robot = Robot()
    RE.install_scene_inventory(w, _inner(["jar"]), spawn={"jar"})
    with pytest.raises(WorldError) as e:
        w.robot.pick("stock_1l")
    assert e.value.code == "NOT_THERE"
    with pytest.raises(WorldError) as e:
        w.robot.pick("jar")
    assert e.value.code == "NOT_AT_STATION"
    with pytest.raises(WorldError) as e:
        w.robot.pour("saturator", "1mL")
    assert e.value.code == "NOT_THERE"
    assert w.robot.pour("jar", "1mL") == "poured"
