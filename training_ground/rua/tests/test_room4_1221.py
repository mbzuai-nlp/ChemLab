"""Room round 4: brought containers are named, in the text world too, by the bench spot where they physically stand."""
from rua.host2.labtask import run as LR
from rua.host2.room import place as P
from rua.host2.room.port import inventory

TASK = "l6_lab1_gc_monitored_ester"


class _C:
    def __init__(self, loc):
        self.location = dict(loc)


class _W:
    def __init__(self, locs):
        self.c = {k: _C(v) for k, v in locs.items()}

    def container(self, cid):
        return self.c[cid]

    def occupant(self, loc):
        return next((k for k, c in self.c.items() if c.location == loc), None)


def test_inventory_names_the_bench_spot_of_every_brought_container(monkeypatch):
    monkeypatch.setenv("HOST2_ROOM_INVENTORY", "")           # the task's first room; since 12-22 13:58 the default is its variant `tools`
    inv = inventory(TASK)
    tws = inv["text_world_start"]
    assert set(tws) == set(inv["bring"])
    spots = [(v["place"], v["position"]) for v in tws.values()]
    assert len(set(spots)) == len(spots)
    for cid, loc in tws.items():
        assert inv["items"][cid]["location"] == loc          # the room side (where(), placement) reads the same place
        assert loc["place"] in P._BENCH_PLACES


def test_text_world_start_moves_only_the_named_containers():
    w = _W({"hs_vial_20ml_1": {"place": "glassware_cabinet", "position": "G29"},
            "bottle_100ml_1": {"place": "glassware_cabinet", "position": "G51"},
            "acetic_acid_100ml": {"place": "acids_cabinet", "position": "A:S2-02"}})
    moved = LR.text_world_start(TASK, w)
    assert set(moved) == {"hs_vial_20ml_1", "bottle_100ml_1"}
    assert w.container("hs_vial_20ml_1").location == {"place": "storage_pad", "position": "P1"}
    assert w.container("bottle_100ml_1").location == {"place": "storage_pad", "position": "P2"}
    assert w.container("acetic_acid_100ml").location == {"place": "acids_cabinet", "position": "A:S2-02"}


def test_text_world_start_refuses_a_taken_spot():
    w = _W({"hs_vial_20ml_1": {"place": "glassware_cabinet", "position": "G29"},
            "bottle_100ml_1": {"place": "glassware_cabinet", "position": "G51"},
            "other": {"place": "storage_pad", "position": "P1"}})
    try:
        LR.text_world_start(TASK, w)
    except RuntimeError as e:
        assert "taken" in str(e)
    else:
        raise AssertionError("a taken spot must be refused")


def test_no_room_inventory_moves_nothing():
    assert LR.text_world_start("l4_no_such_task", _W({})) == {}
