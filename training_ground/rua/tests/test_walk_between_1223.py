"""a placed walk between a bench and an open leaf where the body's real shapes fit and its outline box does not (HOST2_WALK_BETWEEN)."""

import pytest

from rua.host2.labtask import stand_clear as SCL
from rua.host2.room import setdown as SD
from rua.tests.test_walk_place_1221 import RT, PlaceBody, _env, _sems, _setup, _walk, occ, room  # noqa: F401


def go(monkeypatch, room, occ, free, on="1", leaf=True):  # noqa: F811
    monkeypatch.setenv("HOST2_WALK_PLACE", "1")
    monkeypatch.setenv("HOST2_WALK_BETWEEN", on)
    _sems(monkeypatch, [], [])
    if leaf:
        monkeypatch.setattr(SD, "place_at", lambda *a, **k: (None, None, ["/x/cabinet/door_right"]))
        monkeypatch.setattr(SD, "meets", lambda *a, **k: ["/x/cabinet/door_right"])
    asked = []

    def shapes(port, x, y, f):
        assert port._inner().env is not None and port.body[0] is not None
        asked.append((round(float(x), 3), round(float(y), 3)))
        return free(len(asked))
    monkeypatch.setattr(SCL, "_shapes_free", shapes)
    ad = PlaceBody()
    tab, ses = _setup(room, occ, ad)
    return _walk(ad, ses, tab, occ, _env({}))["outcome"], ad, asked


def test_free_between_leaf_and_bench_it_is_set_down_at_the_asked_place(monkeypatch, room, occ):  # noqa: F811
    out, ad, asked = go(monkeypatch, room, occ, lambda n: True)
    assert out["status"] == "reached" and ad.followed == [] and ad.placed == ["pads_fume_hood"]          # no point further back first: that would be in the leaf
    assert out["route"]["between"] == ["door_right"] and out["route"]["whole"] is True and "set_back_from" not in out["route"]
    assert len(set(asked)) == 4                                                                            # the place, 20 mm to either side, 10 mm behind


@pytest.mark.parametrize("nth", (1, 2, 3, 4))
def test_no_room_on_one_side_driven_as_before(monkeypatch, room, occ, nth):  # noqa: F811
    out, ad, asked = go(monkeypatch, room, occ, lambda n: n != nth)
    assert ad.placed == [] and len(ad.followed) == 1 and len(asked) == nth and "between" not in out["route"]


def test_off_by_default_nothing_asked(monkeypatch, room, occ):  # noqa: F811
    _out, ad, asked = go(monkeypatch, room, occ, lambda n: True, on="0")
    assert ad.placed == [] and len(ad.followed) == 1 and not asked


def test_no_leaf_in_the_way_the_walk_as_always(monkeypatch, room, occ):  # noqa: F811
    out, ad, asked = go(monkeypatch, room, occ, lambda n: True, leaf=False)
    assert ad.placed == [RT.VIA + "place"] and not asked and "between" not in out["route"]
