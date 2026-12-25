"""the helper sets the 91 mm waste bottle down 20 mm nearer to the front of the balance than the middle of its pan, so that a hand can take it off again (HOST2_SET_NEARER, default 0;
rua/host2/labtask/assist.py nearer, set_spots.json)."""
import json
import math
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from rua.host2.labtask import assist as A
from rua.skills.place.facts import place_tolerance


def port(yaw=0.0):
    return NS(SC=NS(stations=lambda inner: {"mt_xpr204e": {"facing_yaw": yaw}}), _inner=lambda: None)


PAN = NS(key="mt_xpr204e:pan", station="mt_xpr204e", kind="slot", grasp=None)
P0 = (1.0, 2.0, 0.9)


@pytest.mark.parametrize("yaw", [0.0, math.pi / 2, -2.0])
def test_nearer_to_the_side_the_robot_faces_the_station_from(monkeypatch, yaw):
    monkeypatch.setenv("HOST2_SET_NEARER", "1")
    p = A.nearer(port(yaw), "waste_solid_powder", PAN, P0)
    assert p[2] == 0.9 and math.dist(p, P0) == pytest.approx(0.02) and (p[0] - 1.0) * math.cos(yaw) + (p[1] - 2.0) * math.sin(yaw) == pytest.approx(-0.02)


@pytest.mark.parametrize("on, cid, t", [("0", "waste_solid_powder", PAN), ("1", "crucible_1", PAN), ("1", "waste_solid_powder", NS(key="bench_pad:P1", station="bench", kind="pad", grasp=None)),
                                        ("1", "waste_solid_powder", NS(key="mt_xpr204e:pan", station="nowhere", kind="slot", grasp=None))])
def test_everything_else_at_the_middle(monkeypatch, on, cid, t):
    monkeypatch.setenv("HOST2_SET_NEARER", on)
    assert A.nearer(port(), cid, t, P0) == P0


def test_never_further_than_half_of_what_the_place_allows_and_each_row_has_a_setting_and_its_proof(monkeypatch):
    monkeypatch.setenv("HOST2_SET_NEARER", "1")
    t = NS(key="mt_xpr204e:pan", station="mt_xpr204e", kind="slot", grasp={"seat_tol_m": 0.010})
    assert math.dist(A.nearer(port(), "waste_solid_powder", t, P0), P0) == pytest.approx(min(0.02, 0.5 * place_tolerance("slot", 0.03, False, 0.010)))
    for e in json.loads(Path(A.__file__).with_name("set_spots.json").read_text())["spots"]:
        assert e["env"].startswith("HOST2_") and e["evidence"] and 0.0 < e["nearer_m"] <= 0.02
