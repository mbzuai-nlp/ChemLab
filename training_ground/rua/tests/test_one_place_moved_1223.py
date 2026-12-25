"""HOST2_ONE_PLACE_MOVED: a place that the inventory moved onto another name's spot (lab 4: fridge_4c:S1-03 onto S3-04)."""
from types import SimpleNamespace as NS

from rua.host2.room import one_place as OP

SHIFT = [0.0, 0.11, 0.72]
TABLE = {"S1-03": (0.425, 6.095, 0.9142), "S1-04": (0.425, 6.095, 0.19), "S3-03": (0.425, 5.985, 0.91), "S3-04": (0.425, 6.095, 0.91)}      # as the simulator gave them on 12-23
INV = {"slot_shift": {"fridge_4c:S1-03": SHIFT}, "uses": [["tube_15ml_3", "fridge_4c:S1-03", "fridge_4c"], ["jar", "fridge_4c:S1-01", "fridge_4c"]], "items": {}}


class Scene:
    def __init__(self):
        self._target_cache = {}

    def target(self, loc, cid):
        k = f"{loc['place']}:{loc['position']}|{cid}"
        if k not in self._target_cache:
            self._target_cache[k] = NS(key=k.split("|")[0], world_loc=dict(loc), rest_w=TABLE[loc["position"]])
        return self._target_cache[k]


def spots(s, cid="tube_15ml_3"):
    return {p: tuple(round(v, 4) for v in s.target({"place": "fridge_4c", "position": p}, cid).rest_w) for p in TABLE}


def test_the_other_name_gets_the_bare_spot(monkeypatch):
    monkeypatch.setenv(OP.MOVED, "13")
    s = Scene()
    assert OP.moved_names(s, INV, lambda p: list(TABLE)) == {"tube_15ml_3": ["fridge_4c:S3-04"]}
    assert sorted(s._target_cache) == ["fridge_4c:S1-03|tube_15ml_3", "fridge_4c:S3-04|tube_15ml_3"]
    assert spots(s) == {**TABLE, "S3-04": (0.425, 5.985, 0.19)}                       # where the table has S1-03
    assert spots(s, "jar") == TABLE                                                   # a vessel that the task does not set down there: the table as it is
    assert OP.moved_names(s, INV, lambda p: list(TABLE)) == {}


def test_a_name_the_task_uses_keeps_its_spot(monkeypatch):
    monkeypatch.setenv(OP.MOVED, "13")
    for inv in ({**INV, "uses": INV["uses"] + [["w", "fridge_4c:S3-04", "fridge_4c"]]}, {**INV, "items": {"w": {"location": {"place": "fridge_4c", "position": "S3-04"}}}}):
        s = Scene()
        assert OP.moved_names(s, inv, lambda p: list(TABLE)) == {} and spots(s) == TABLE


def test_off_and_nothing_moved(monkeypatch):
    s = Scene()
    monkeypatch.delenv(OP.MOVED, raising=False)
    assert OP.moved_names(s, INV, lambda p: list(TABLE)) == {} and not s._target_cache
    monkeypatch.setenv(OP.MOVED, "13")
    for inv in (None, {}, {"uses": INV["uses"]}):
        assert OP.moved_names(s, inv, lambda p: list(TABLE)) == {} and not s._target_cache


def test_only_as_near_as_asked(monkeypatch):
    monkeypatch.setenv(OP.MOVED, "1")                                                 # the two are 4.2 mm apart in height
    assert OP.moved_names(Scene(), INV, lambda p: list(TABLE)) == {}
