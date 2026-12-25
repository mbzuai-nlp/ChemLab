"""HOST2_RIM_TRUE: a pipette's tip that stands on the glass of a rim was told "inside .., 0.1 mm below its rim": 16 of 16 answers pressed it down, 0 of 13 done."""
import types

import pytest

from rua.skills import _now as N
from rua.skills import _on_rim as OR

TOOL = types.SimpleNamespace(spec={"parts": {"tip_01": ("cyl", (0, 0, 0.00437), (0.0019, 0.00875)), "tip_02": ("cyl", (0, 0, 0.0131), (0.0025, 0.00875)), "handle": ("box", (0, 0, 0.33), (0.03, 0.026, 0.115))}})
D = {"verb": "pipette", "hand": "right", "end": "the tip's end"}


def _m(side_mm, up_mm, mouth_mm=17.0, verb="pipette"):
    inn = types.SimpleNamespace(mouth_r=lambda: 1e-3 * mouth_mm)
    tu = types.SimpleNamespace(verb=verb, tool=TOOL, T=types.SimpleNamespace(interior=lambda t: inn))
    ph = types.SimpleNamespace(holder=types.SimpleNamespace(type_id="x"))
    return OR.add({"up_mm": up_mm, "off_mm": max(0.0, side_mm - mouth_mm - 4.0), "over": [0, 0, 0]}, tu, ph, (0.5, 0.2, 0.9), (0.5 + 1e-3 * side_mm, 0.2, 1.0))


@pytest.fixture(autouse=True)
def _on(monkeypatch):
    monkeypatch.setenv("HOST2_RIM_TRUE", "1")


@pytest.mark.parametrize("side,up,mouth,now,rim", [
    (16.0, -0.1, 17.0, None, True), (18.0, -2.1, 17.0, None, True), (19.0, 6.0, 17.0, None, True),        # run6: on acid_2pct's rim, on bottle_100ml_1's; over it
    (4.5, 11.0, 3.3, None, True), (6.7, -0.7, 6.0, None, True),                                          # ten mm over the 2 mL vial, 4.5 mm beside; on the 20 mL vial
    (10.0, -0.1, 17.0, None, False), (1.0, 11.0, 3.3, None, False),                                      # it does go in there
    (16.0, -30.0, 17.0, None, False), (25.0, -0.1, 17.0, None, False),                                   # deep in the bottle at its wall; beside the bottle: as before
    (2.5, 1.0, 3.3, {"ok": True}, False)])                                                               # the lab's own check says this is the place
def test_on_the_glass(side, up, mouth, now, rim):
    assert OR.at(_m(side, up, mouth), now) is rim


def test_the_words_and_the_place_over_the_middle_come_first():
    m = _m(16.0, -0.1)
    n = {"what": "draw", "in": "acid_2pct", "mouth": m, "on_rim": OR.at(m)}
    t = N._t_mouth(D, n, m, {"ok": False, "why": ["100 mm above the liquid's surface"]})
    assert t == "; now the tip's end is on the glass of the rim of acid_2pct, not over its opening: 16 mm beside the middle; it goes in up to 15 mm beside the middle", t
    assert "over the glass of the rim of acid_2pct, 6 mm above it" in OR.words(_m(19.0, 6.0), D["end"], "acid_2pct", N.num)


def test_off_and_a_spatula_are_as_before(monkeypatch):
    assert "fits_mm" not in _m(16.0, -0.1, verb="scrape")
    monkeypatch.setenv("HOST2_RIM_TRUE", "0")
    m = _m(16.0, -0.1)
    assert not OR.at(m) and set(m) == {"up_mm", "off_mm", "over"}
    assert "inside acid_2pct, 0.1 mm below its rim" in N._t_mouth(D, {"what": "draw", "in": "acid_2pct", "on_rim": False}, m, None)
