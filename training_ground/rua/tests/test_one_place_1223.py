"""HOST2_ONE_PLACE: a vessel's start place has one name, and every name one spot."""
from types import SimpleNamespace as NS

from rua.host2.room import one_place as OP

SPOT, BELOW, NEXT = (13.5125, 13.656, 1.398), (13.5125, 13.656, 0.998), (13.6875, 13.656, 1.398)
TABLE = {"S3-03": BELOW, "S2-03": (13.5125, 13.656007, 1.398), "S3-04": NEXT}


class Scene:
    """scene.target as the build has it: from the cache, else from the table"""

    def __init__(self, start="S3-03"):
        t = self._t(start, SPOT)
        self.start_targets, self._target_cache = {"b": t}, {f"cab:{start}|b": t}

    @staticmethod
    def _t(pos, xyz):
        return NS(key=f"cab:{pos}", world_loc={"place": "cab", "position": pos}, rest_w=xyz)

    def target(self, loc, cid):
        k = f"{loc['place']}:{loc['position']}|{cid}"
        if k not in self._target_cache:
            self._target_cache[k] = self._t(loc["position"], TABLE[loc["position"]])
        return self._target_cache[k]


def _spots(s, cid="b"):
    return {p: s.target({"place": "cab", "position": p}, cid).rest_w for p in TABLE}


def test_the_two_names_change_places(monkeypatch):
    monkeypatch.setenv(OP.ENV, "1")
    s = Scene()
    assert OP.one_name(s, "b", list(TABLE)) == ["cab:S2-03"]
    assert sorted(s._target_cache) == ["cab:S2-03|b", "cab:S3-03|b"]          # what was only looked at is not kept
    assert _spots(s) == {"S3-03": SPOT, "S2-03": BELOW, "S3-04": NEXT}
    assert s.target({"place": "cab", "position": "S2-03"}, "b").key == "cab:S2-03"
    assert s.start_targets["b"] is s.target({"place": "cab", "position": "S3-03"}, "b")
    assert _spots(s, "other")["S3-03"] == BELOW                    # another vessel: the table as it is
    assert OP.one_name(s, "b", list(TABLE)) == []                  # a second time: nothing left to do


def test_nothing_when_the_spot_has_one_name(monkeypatch):
    monkeypatch.setenv(OP.ENV, "13")
    s = Scene()
    s.start_targets["b"].rest_w = (13.9, 13.656, 1.398)
    assert OP.one_name(s, "b", list(TABLE)) == [] and _spots(s)["S2-03"] == TABLE["S2-03"]
    assert OP.one_name(s, "no such vessel", list(TABLE)) == []


def test_switch(monkeypatch):
    monkeypatch.setattr(OP, "positions", lambda p: list(TABLE))
    monkeypatch.delenv(OP.ENV, raising=False)
    s = Scene()
    assert OP.apply(s) == {} and list(s._target_cache) == ["cab:S3-03|b"]
    monkeypatch.setenv(OP.ENV, "1")
    assert OP.apply(s) == {"b": ["cab:S2-03"]}


def test_how_near_is_the_value(monkeypatch):
    near = dict(TABLE, **{"S2-03": (13.5125, 13.665, 1.398)})           # 9 mm behind the vessel's own spot (lab 1, dodecane_100ml)
    monkeypatch.setitem(globals(), "TABLE", near)
    monkeypatch.setattr(OP, "positions", lambda p: list(near))
    for v, out in (("", {}), ("0", {}), ("1", {}), ("13", {"b": ["cab:S2-03"]}), ("no", {})):
        monkeypatch.setenv(OP.ENV, v)
        s = Scene()
        assert OP.apply(s) == out
        assert _spots(s)["S3-03"] == SPOT and _spots(s)["S3-04"] == NEXT and _spots(s)["S2-03"] == (BELOW if out else near["S2-03"])
