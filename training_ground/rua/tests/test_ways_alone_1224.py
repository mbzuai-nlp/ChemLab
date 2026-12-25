"""HOST2_WAYS_ALONE: a way the quick look drops for something close beside the hand is asked of the refusing check; before: "no hand stands clear" where run6 took the tube."""
from types import SimpleNamespace as NS

import numpy as np

from rua.bodies.unitree_g1d_dex3 import closing as C
from rua.skills import _clear_turn as CT, _ways_alone as WA

P, TOP, W = [0.605, -0.040, 1.124], 1.175, 0.017


class Ad:
    TRIED_MM = {"tip": (50,), "nip": (46,), "pinch": (40, 55, 75, 100, 126), "power": (60, 90)}
    looks, asked, floor, shuts = 0, 0, 1.166, True          # the hand alone has room from floor up; shuts: also when it closes

    def low_clear(self, _bs, _h, _xy, zs, rows, _w, _skip):
        return [None] * len(rows)

    def _room(self, xyz):
        return xyz[2] >= self.floor - 1e-6

    def openings(self, _bs, _h, at):
        self.asked += 1
        return {k: [1e-3 * mm for mm in self.TRIED_MM[k]] if self._room(p) else [] for k, (p, _R) in at.items()}

    def stand_look(self, _bs, _h, _k, open_m, deep=None):
        assert deep == 0.006
        self.looks += 1
        return NS(hand=lambda xyz, Rs: np.array([self._room(p) and (self.shuts or open_m > 0.03) for p in xyz]))


def _ways(ad, monkeypatch, on):
    monkeypatch.setenv("HOST2_WAYS_ALONE", on)
    monkeypatch.setattr("rua.skills._near_ways.roomy", lambda _ad, _bs, _h, _at, r: r)
    return CT.ways_in(ad, None, "left", C, lambda k: [0.0, 0.0, 0.0], P, W, ("t", "t_cap"), TOP, lambda *_a: ["nip", "tip"], (0, 30, -30))


def test_a_dropped_way_is_asked(monkeypatch):
    ad = Ad()
    assert _ways(ad, monkeypatch, "0") == [] and ad.asked == ad.looks == 0
    got = _ways(ad, monkeypatch, "1")
    assert got and all(t == 0 and k in ("nip", "tip") and abs(z - TOP) < 1e-6 for t, _y, k, z, _v in got)          # at the highest height asked
    assert ad.looks == 4                                  # two shapes: closed and open, one picture each, however many places


def test_no_room_or_none_to_close(monkeypatch):
    ad = Ad()
    ad.floor = 9.0
    assert _ways(ad, monkeypatch, "1") == [] and ad.asked == 0
    ad.floor, ad.shuts = 1.166, False
    assert _ways(ad, monkeypatch, "1") == [] and ad.asked == 0


def test_what_the_quick_look_found_stays(monkeypatch):
    ad = Ad()
    monkeypatch.setattr(Ad, "low_clear", lambda self, _b, _h, _xy, zs, rows, _w, _s: [zs[-1]] * len(rows))
    ad.floor = 0.0
    a = _ways(ad, monkeypatch, "0")
    assert a and repr(a) == repr(_ways(ad, monkeypatch, "1")) and ad.looks == 0


def test_the_note_of_the_other_search(monkeypatch):
    """k 128 in the room: "nip at z 1.144 .. higher than thumb and finger both press", and they press up to 1.173"""
    from rua.skills import _press_ways as PW
    lim = {"nip": (1.173, False), "tip": (1.150, False), "pinch": (1.173, True), "power": (None, False)}
    monkeypatch.setattr(PW, "limits", lambda *_a: lambda k, _y: lim[k])
    s, d = NS(_press_said={("t", "left"): -1}), {"n": "t"}
    w = lambda k, z: (0, (0, 0, -90), k, z, [0.03])          # noqa: E731
    r = [w("nip", 1.144), w("tip", 1.170), w("pinch", 1.150), w("power", 1.1)]
    monkeypatch.setenv("HOST2_WAYS_ALONE", "0")
    assert PW.pressing(s, d, C, "left", r) is r and s._press_said["t", "left"] == -1
    monkeypatch.setenv("HOST2_WAYS_ALONE", "1")
    assert PW.pressing(s, d, C, "left", r) == r[:1] and s._press_said["t", "left"] == 2 and PW.higher(s, "t", "left") == ""
    assert PW.pressing(s, d, C, "left", r[2:3]) == r[2:3] and s._press_said["t", "left"] == 1
    assert PW.pressing(s, d, C, "left", r[1:2]) == r[1:2] and "higher than" in PW.higher(s, "t", "left")
    assert PW.pressing(s, d, C, "left", []) == []


def test_not_higher_than_both_press(monkeypatch):
    monkeypatch.setenv("HOST2_WAYS_ALONE", "1")
    monkeypatch.setattr("rua.skills._near_ways.roomy", lambda _ad, _bs, _h, _at, r: r)
    got = CT.ways_in(Ad(), None, "left", C, lambda k: [0.0, 0.0, 0.0], P, W, ("t", "t_cap"), TOP, lambda *_a: ["nip"], (0,), press=lambda _k, _y: 1.173)
    assert got and all(z == 1.173 for *_x, z, _v in got) and (tuple(got[0][1]), "nip") in WA.NEW
