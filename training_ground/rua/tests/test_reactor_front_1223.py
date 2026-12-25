"""room variants of lab 4's sensitiser task that are 'reactor' with three places in the fume hood changed, so that two hands have room for the caps there: 'reactor_front' (NMR rack back,
100 mL bottle to the front, 20 mL vial 30 mm to the left) and 'reactor_turned' (the rack turned a quarter and back, bottle and vial 25 and 45 mm to the left; every NMR tube from where the walk
stops); 'reactor_rack55': the rack turned 55 deg and back, the bottle 28 mm to the right: every NMR tube comes out under the sash with the hand straight ahead.  Everything else of the file the same, nothing nearer than 20 mm to another thing or 10 mm to the stirrer."""
import itertools
import json
import math
from pathlib import Path

import pytest

D = Path(__file__).resolve().parents[1] / "host2" / "room" / "inventories"
T = "l6_lab4_sensitiser_qc_photoox"
NEW = {"reactor_front": {"holder_hood_nmr_clean": [15.845, 1.205], "pad hood_pad:P2": [15.70, 1.235], "pad hood_pad:P1": [15.697, 1.075]},
       "reactor_turned": {"holder_hood_nmr_clean": [15.80, 1.24, 90], "pad hood_pad:P2": [15.847, 1.11], "pad hood_pad:P1": [15.697, 1.09]},
       "reactor_rack55": {"holder_hood_nmr_clean": [15.796, 1.2125, 55], "pad hood_pad:P2": [15.847, 1.057]}}
# level sizes (m) of what stands there, from the things' own collision shapes (x, y): the rack 110 x 210, the vessels' widths, the pipette stand's plate 192 x 192
SIZE = {"holder_hood_nmr_clean": (0.110, 0.210), "pad hood_pad:P1": (0.028, 0.028), "pad hood_pad:P2": (0.056, 0.056), "pad hood_pad:P3": (0.056, 0.056), "pad hood_pad:P4": (0.056, 0.056),
        "tools fume_hood": (0.192, 0.192)}
STIRRER, FLOOR_X = ((15.755, 16.025), (1.328, 1.488)), 15.66      # the room's hot plate in that hood; where the hood's floor begins behind its sill


def _two(v):
    return [json.loads((D / f"{T}.{x}.json").read_text()) for x in ("reactor", v)]


def _box(s, deg):
    """Level size of a thing turned by deg: of the upright box round it, as spots.py takes it."""
    c, n = abs(math.cos(math.radians(deg))), abs(math.sin(math.radians(deg)))
    return (s[0] * c + s[1] * n, s[0] * n + s[1] * c)


@pytest.mark.parametrize("v", sorted(NEW))
def test_only_the_named_places_differ(v):
    a, b = _two(v)
    at, bt = (x["arrange"]["pads_fume_hood"].pop("at") for x in (a, b))
    assert set(at) == set(bt) and {k: p for k, p in bt.items() if at[k] != p} == NEW[v]
    assert a.pop("about") != b.pop("about") and a == b


@pytest.mark.parametrize("v", sorted(NEW))
def test_the_named_places_stand_free_of_each_other(v):
    at = _two(v)[1]["arrange"]["pads_fume_hood"]["at"]
    size = {k: _box(s, at[k][2] if len(at[k]) > 2 else 0) for k, s in SIZE.items()}
    for a, b in itertools.combinations(size, 2):
        gap = [abs(at[a][i] - at[b][i]) - (size[a][i] + size[b][i]) / 2 for i in (0, 1)]
        assert max(gap) >= 0.02 - 1e-6, (a, b, gap)
    r = "holder_hood_nmr_clean"
    assert max(max(at[r][i] - size[r][i] / 2 - STIRRER[i][1], STIRRER[i][0] - at[r][i] - size[r][i] / 2) for i in (0, 1)) >= 0.01 and at[r][0] - size[r][0] / 2 >= FLOOR_X


@pytest.mark.parametrize("v", sorted(NEW))
def test_the_variant_is_found_by_its_name(v):
    from rua.host2.room import port
    f = port.room_file(T, f"{T}={v}")
    assert f.is_file() and f.name == f"{T}.{v}.json"


def test_the_turned_rack_stands_behind_the_sill():
    """The hood's floor has a 6 mm sill from x 15.660 to 15.672: every foot of the rack at least 6 mm behind it."""
    at = _two("reactor_rack55")[1]["arrange"]["pads_fume_hood"]["at"]["holder_hood_nmr_clean"]
    assert at[0] - _box(SIZE["holder_hood_nmr_clean"], at[2])[0] / 2 >= 15.678
