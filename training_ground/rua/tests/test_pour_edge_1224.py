"""HOST2_POUR_EDGE (rua/skills/pour/more.py): a wide lip is told with its own middle and how far its edge is from there; the point named is the lowest one only as long as the vessel leans as it does."""
import json
import math
import re

import pytest

from rua.skills.pour import more as PM
from rua.tests.test_pour_more_1223 import LITRE, TUBE, line, pc, reading, turned, world      # noqa: F401 - pc is a fixture

SAYS = r" \(the middle of its own mouth is at \[([-\d., ]+)\], its edge (\d+) mm from there: leaned another way, the edge on that side is the lowest point\)"


def on(monkeypatch, edge="1"):
    for n in ("HOST2_POUR_FACTS",):
        monkeypatch.setenv(n, "1")
    monkeypatch.setenv("HOST2_POUR_EDGE", edge)


@pytest.mark.parametrize("lean", (3.0, 40.0))
def test_a_wide_lip_is_told_with_its_middle(pc, monkeypatch, lean):      # noqa: F811
    on(monkeypatch)
    s = world(pc, monkeypatch, LITRE, (0.5, 0.0, 1.1), turned((0, 1, 0), lean))
    t = line(s, reading(500.0, 500.0))
    m = re.search(SAYS, t)
    assert m, t
    low = [float(c) for c in re.search(r"lowest point is at \[([-\d., ]+)\]", t)[1].split(",")]
    mid, r = [float(c) for c in m[1].split(",")], float(m[2])
    assert abs(1e3 * math.dist(low, mid) - r) < 1.5      # the lowest point lies on that edge


def test_leaned_the_other_way_the_named_edge_is_the_lowest_point(pc, monkeypatch):      # noqa: F811
    on(monkeypatch)
    s = world(pc, monkeypatch, LITRE, (0.5, 0.0, 1.1), turned((0, 1, 0), 3.0))
    m = re.search(SAYS, line(s, reading(500.0, 500.0)))
    mid, r = [float(c) for c in m[1].split(",")], float(m[2]) / 1e3
    want = [mid[0], mid[1] - r]                            # the edge to the right as it stands now ...
    s = world(pc, monkeypatch, LITRE, (0.5, 0.0, 1.1), turned((1, 0, 0), 3.0))
    low = [float(c) for c in re.search(r"lowest point is at \[([-\d., ]+)\]", line(s, reading(500.0, 500.0)))[1].split(",")]
    assert math.dist(low[:2], want) < 0.025 and low[1] < mid[1] - 0.5 * r      # ... is where the lowest point is once it leans to the right (the bottle's foot stays: 3 deg of its length)


def test_a_narrow_lip_an_empty_vessel_and_off(pc, monkeypatch):      # noqa: F811
    on(monkeypatch)
    big = PM.EDGE_SHARE
    s = world(pc, monkeypatch, LITRE, (0.5, 0.0, 1.1), turned((0, 1, 0), 3.0))
    assert not re.search(SAYS, line(s, reading(500.0, 500.0, into=500.0)))
    monkeypatch.setattr(PM, "EDGE_SHARE", 5.0)
    assert not re.search(SAYS, line(s, reading(500.0, 500.0)))
    monkeypatch.setattr(PM, "EDGE_SHARE", big)
    a = line(s, reading(500.0, 500.0))
    on(monkeypatch, "0")
    b = line(s, reading(500.0, 500.0))
    assert re.sub(SAYS, "", a) == b and a != b             # off: letter for letter as before


def test_the_reading_goes_over_the_wire(pc, monkeypatch):      # noqa: F811
    on(monkeypatch)
    s = world(pc, monkeypatch, LITRE, (0.5, 0.0, 1.1), turned((0, 1, 0), 40.0))
    d = PM.now(s, reading(500.0, 500.0), "right")
    assert json.loads(json.dumps(d))["own_mouth"] == d["own_mouth"] and d["edge_mm"] > 10.0
