"""HOST2_TOOL_STAND: which notch of the pipette stand each pipette hangs in.  Pure checks, and the build's own tool_place where it can be read."""
import dataclasses
import math

import pytest

from rua.host2 import tool_stand as TS


@dataclasses.dataclass
class TP:
    stand_origin: tuple
    pipette_dock: tuple
    pipette10_dock: tuple | None = None
    pipette200_dock: tuple | None = None
    spatula_dock: tuple | None = None


def notch(so, deg, z):
    """the build's rule (tools.tool_place)"""
    a = math.radians(deg)
    d = (-math.cos(a), -math.sin(a), 0.0)
    return ((so[0] + 0.08 * d[0], so[1] + 0.08 * d[1], z), tuple(zip((d[1], -d[0], 0.0), d, (0.0, 0.0, 1.0))))


def place():
    so = (0.7, -0.3, 0.9)
    return TP(so, notch(so, 0.0, 1.0), notch(so, 60.0, 1.1), notch(so, -60.0, 1.2), ("s", "R"))


def far(a, b):
    return 1e3 * math.dist(a[0][:2], b[0][:2])


def test_off_unless_asked(monkeypatch):
    monkeypatch.delenv(TS.ENV, raising=False)
    assert not TS.on() and TS.value() == "0"
    for v, w in (("0", "0"), ("1", "1"), ("2", "2"), ("yes", "0"), ("", "0")):
        monkeypatch.setenv(TS.ENV, v)
        assert TS.value() == w


@pytest.mark.parametrize("deg", [0.0, 60.0, -60.0, 180.0, 30.0])
def test_a_notch_is_the_builds_notch(deg):
    so = (0.7, -0.3, 0.9)
    (o, R), (o2, R2) = TS.turned(notch(so, 0.0, 1.0), so, deg), notch(so, deg, 1.0)
    assert o == pytest.approx(o2) and [c for r in R for c in r] == pytest.approx([c for r in R2 for c in r])


@pytest.mark.parametrize("v, near10, near200", [("1", 139, 139), ("2", 113, 155)])
def test_the_1_ml_stands_free_and_the_10_ml_keeps_its_place(v, near10, near200):
    a, b = place(), TS.moved(place(), TS.NOTCH_DEG[v])
    assert [round(far(a.pipette_dock, x)) for x in (a.pipette10_dock, a.pipette200_dock)] == [80, 80]
    assert (round(far(b.pipette_dock, b.pipette10_dock)), round(far(b.pipette_dock, b.pipette200_dock)), round(far(b.pipette10_dock, b.pipette200_dock))) == (near10, near200, 139)
    assert b.pipette10_dock == a.pipette10_dock and b.spatula_dock == a.spatula_dock and b.stand_origin == a.stand_origin
    assert (b.pipette_dock[0][2], b.pipette200_dock[0][2]) == (1.0, 1.2)                         # each keeps its own height


def test_a_station_without_the_small_pipette():
    b = TS.moved(dataclasses.replace(place(), pipette200_dock=None), TS.NOTCH_DEG["1"])
    assert b.pipette200_dock is None and round(far(b.pipette_dock, b.pipette10_dock)) == 139


@pytest.mark.parametrize("v", ["1", "2"])
def test_the_rooms_own_notches_count_for_their_zone_only(monkeypatch, v):
    from rua.host2.room import carrier as C

    monkeypatch.setitem(C.STATE, "inv", {"tool_notches": {"fume_hood": {"pipette": 0, "pipette10": 90, "pipette200": -150, "stand": 5}}})
    assert TS.of_room("fume_hood", v) == {"pipette": 0.0, "pipette10": 90.0, "pipette200": -150.0}
    assert TS.of_room("bench", v) == TS.NOTCH_DEG[v] and TS.of_room("fume_hood", "0") == {}
    b = TS.moved(place(), TS.of_room("fume_hood", v))
    assert b.pipette_dock[0] == pytest.approx(place().pipette_dock[0]) and round(far(b.pipette_dock, b.pipette10_dock)) == 113
    monkeypatch.setitem(C.STATE, "inv", None)
    assert TS.of_room("fume_hood", v) == TS.NOTCH_DEG[v]
