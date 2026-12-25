"""HOST2_FLAT_FACT: a flat thing that is not round (the XRD sample plate, 50 x 35 x 2 mm) is told by its two sides, and the hand's shapes and heights for the side it is taken across."""
import re
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rua.bodies.unitree_g1d_dex3 import closing as C
from rua.skills import _facts as F, _flat as FL, _top_ways as TW

PLATE = (0.050, 0.035, 0.002)


def thing(yaw=0.0, h=0.002, r=0.03052, cap=None):
    c, s = np.cos(yaw), np.sin(yaw)
    return {"n": "p", "base": np.array([0.658, 0.175, 0.920]), "top": np.array([0.658, 0.175, 0.920 + h]), "r": r, "h": h, "cap": cap, "held": None, "tilt": 0.0, "spec": {}, "axis": np.array([0.0, 0.0, 1.0]),
            "R": np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]), "where": (None, "solid_tray:S7", None)}


@pytest.fixture
def flat(monkeypatch):
    monkeypatch.setattr(F, "closing", lambda s: C)
    monkeypatch.setattr(F, "at", lambda s, p: [round(float(c), 3) for c in p])
    monkeypatch.setattr(F, "way", lambda s, d, k=2: [round(float(c), k) + 0.0 for c in d])
    monkeypatch.setattr(F, "ring_top", lambda s, d: 0.900)
    monkeypatch.setattr(F, "holder_top", lambda *a, **k: None)
    monkeypatch.setattr(F, "low_turned", lambda *a: None)
    size = {"p": PLATE}
    monkeypatch.setattr(FL, "_size", lambda s, d: size[d["n"]])
    monkeypatch.setenv("HOST2_FLAT_FACT", "1")
    return size


SESS = NS(ad=None, bs=None, ctx={}, inner=None)


def test_off_every_line_is_as_before(flat, monkeypatch):
    on = F.item_line(SESS, "plate", thing(), mid=True), F._low_line(SESS, "plate", thing())
    for v in ("0", ""):
        monkeypatch.setenv("HOST2_FLAT_FACT", v)
        a, b = F.item_line(SESS, "plate", thing(), mid=True), F._low_line(SESS, "plate", thing())
        assert a.startswith("plate: 61 mm across, 2 mm tall. It stands at solid_tray:S7: ") and "tip (51 mm) and nip (46 mm) not" in b and (a, b) != on
    assert on[0].split(". It stands")[1] == a.split(". It stands")[1]                      # only the size is said otherwise


def test_the_plate_is_told_by_its_sides(flat):
    assert F.item_line(SESS, "plate", thing(), mid=True).startswith("plate: 50 x 35 mm, 2 mm tall, its long side along [1.00, 0.00]. It stands at solid_tray:S7: ")
    for yaw, d in ((np.pi / 2, "[0.00, 1.00]"), (-np.pi / 2, "[0.00, 1.00]"), (np.pi, "[1.00, 0.00]"), (np.radians(-160), "[0.94, 0.34]")):
        assert f"its long side along {d}. " in F.item_line(SESS, "plate", thing(yaw))
    flat["p"] = (0.025, 0.060, 0.012)
    assert F.item_line(SESS, "cartridge", thing(h=0.012)).startswith("cartridge: 60 x 25 mm, 12 mm tall, its long side along [0.00, 1.00]. ")


def test_tip_and_nip_fit_the_side_it_is_taken_across(flat):
    s = F._low_line(SESS, "plate", thing())
    assert "power, pinch, tip and nip" in s.replace(" and tip and nip", ", tip and nip") or all(k in s.split("open wider than its 35 mm")[0] for k in ("power", "pinch", "tip", "nip"))
    assert "61" not in s and " not." not in s
    assert re.search(r"fingers forward, palm down: [^;]*(tip|nip) 0\.9", s)


@pytest.mark.parametrize("change", [dict(h=0.030), dict(cap={"r": 0.01, "on": True, "hi": np.zeros(3)})])
def test_tall_or_capped_things_are_left(flat, change):
    assert FL.sides(SESS, thing(**change)) is None and FL.size(SESS, thing(**change)) is None and FL.across(SESS, thing(**change)) is None


def test_round_things_boats_and_unknown_ones_are_left(flat, monkeypatch):
    flat["p"] = (0.060, 0.060, 0.008)
    assert FL.sides(SESS, thing()) is None and FL.near_top(SESS, thing())
    flat["p"] = None
    assert FL.sides(SESS, thing()) is None
    flat["p"] = PLATE
    assert FL.sides(NS(boat=object(), inner=None), thing()) is None
    monkeypatch.setattr(FL, "_size", lambda s, d: 1 / 0)
    assert FL.sides(SESS, thing()) is None


def test_no_sentence_under_the_top_of_a_plate(flat, monkeypatch):
    seen = []
    monkeypatch.setattr(TW, "on", lambda: True), monkeypatch.setattr(TW, "wanted", lambda s: True)
    monkeypatch.setattr(TW, "line", lambda s, c, d: seen.append(d["r"]) or " UNDER")
    assert " UNDER" not in F.low_line(SESS, "plate", thing())
    flat["p"] = (0.060, 0.025, 0.012)
    assert " UNDER" in F.low_line(SESS, "cartridge", thing(h=0.012)) and seen == [0.0125]
    monkeypatch.setenv("HOST2_FLAT_FACT", "0")
    assert " UNDER" in F.low_line(SESS, "plate", thing()) and seen[-1] == 0.03052
