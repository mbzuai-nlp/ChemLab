"""HOST2_POUR_SIDES (rua/skills/pour/more.py): a dish whose edge is as wide as the opening under it is told, while it stands nearly upright, where its edge is on each side the arm leans it to, and that the
degrees told hold about those points (room() always reckoned them so; the words called them "the lip's lowest point", which is another point)."""
import json
import math
import re

import pytest

from rua.skills.pour import more as PM
from rua.tests.test_pour_clear_1223 import body
from rua.tests.test_pour_more_1223 import LITRE, line, pc, reading, turned, world      # noqa: F401 - pc is a fixture

NAMES = ("HOST2_POUR_FACTS", "HOST2_POUR_EDGE", "HOST2_POUR_ROOM", "HOST2_POUR_CLEAR")
ONE = r"leaned (forward|to the right|to the left|back) (?:it is )?at \[([-\d., ]+)\], from there(?: to the middle of \S+'s mouth)?: \[([-+\d., ]+)\]"
xyz = lambda t: [float(c) for c in t.split(",")]      # noqa: E731


@pytest.fixture(autouse=True)
def names(monkeypatch):
    for n in NAMES:
        monkeypatch.setenv(n, "1")
    monkeypatch.setenv("HOST2_POUR_SIDES", "1")
    monkeypatch.setattr(PM, "SIDES_MM", 5.0)               # (the litre bottle stands in for a dish: over a mouth of its own width)


def at(pc, monkeypatch, lean, free=500.0, wide=0.0, about=(1, 0, 0), p=(0.5, 0.0, 1.1)):      # noqa: F811
    s = world(pc, monkeypatch, LITRE, p, turned(about, lean))
    s.bs, asked = body(monkeypatch, free)
    monkeypatch.setattr(pc, "opening", (lambda f: lambda a: (f(a)[0], f(a)[1] * wide, *f(a)[2:]))(pc.opening) if wide else pc.opening)
    return s, asked


def told(s):
    return line(s, reading(500.0, 500.0))


def test_each_side_with_its_point_and_the_way_to_the_middle(pc, monkeypatch):      # noqa: F811
    s, _ = at(pc, monkeypatch, 3.0, wide=0.5)
    t = told(s)
    rows, low, way = re.findall(ONE, t), xyz(re.search(r"lowest point is at \[([-\d., ]+)\]", t)[1]), xyz(re.search(r"from there to the middle of \S+'s mouth: \[([-+\d., ]+)\]", t)[1])
    own, r = xyz(re.search(r"own mouth is at \[([-\d., ]+)\]", t)[1]), float(re.search(r"its edge (\d+) mm", t)[1])
    assert [q[0] for q in rows] == ["forward", "to the right", "to the left", "back"], t
    mouth = [a + b for a, b in zip(low, way)]
    for name, p, v in rows:
        p, v = xyz(p), xyz(v)
        assert abs(1e3 * math.dist(p[:2], own[:2]) - r) < 1.5 and max(abs(a + b - c) for a, b, c in zip(p, v, mouth)) < 0.0025, (name, p, v, mouth)
    assert "turned about the edge's point on that side the right arm leans it forward to" in t and "turned about the lip's lowest point" not in t


def test_the_point_told_is_the_one_the_degrees_were_reckoned_about_and_the_lip_once_leaned(pc, monkeypatch):      # noqa: F811
    s, _ = at(pc, monkeypatch, 0.0, wide=0.5)
    seen = {}
    import sys
    TC = sys.modules["a_body.tilt_clear"]
    f = TC.reach
    TC.reach = lambda bs, side, about, c, deg: seen.setdefault(tuple(round(float(x)) for x in about[:2]), [float(x) for x in c]) and f(bs, side, about, c, deg)
    rows = {n: xyz(p) for n, p, _v in re.findall(ONE, told(s))}
    for (name, h) in PM.WAYS:
        assert math.dist(seen[(round(-h[1]), round(h[0]))], rows[name]) < 0.002, name
    own = [0.5, 0.0]
    for (name, h) in PM.WAYS:                              # the real lip of the same bottle once it leans that way: on the side named
        low = PM.now(at(pc, monkeypatch, 20.0, about=(-h[1], h[0], 0))[0], reading(500.0, 500.0), "right")
        a = low["own_mouth"]
        assert (low["lip"][0] - a[0]) * h[0] + (low["lip"][1] - a[1]) * h[1] > 0.009, name
    assert own


def test_only_the_ways_the_arm_gets_it_far_enough(pc, monkeypatch):      # noqa: F811
    s, _ = at(pc, monkeypatch, 3.0, free=20.0, wide=0.5)
    t = told(s)
    assert [q[0] for q in re.findall(ONE, t)] == ["forward", "to the left", "back"] and "to the right to 2" in t, t      # the degrees of all four stay


@pytest.mark.parametrize("why", ("off", "narrow", "mouth wider", "leaned already", "far off", "no edge told"))
def test_else_letter_for_letter_as_before(pc, monkeypatch, why):      # noqa: F811
    s, _ = at(pc, monkeypatch, 40.0 if why == "leaned already" else 3.0, wide=1.6 if why == "mouth wider" else 0.5, p=(0.5, 0.5, 1.1) if why == "far off" else (0.5, 0.0, 1.1))
    if why == "narrow":
        monkeypatch.setattr(PM, "SIDES_MM", 60.0)
    if why == "no edge told":
        monkeypatch.setenv("HOST2_POUR_EDGE", "0")
    if why == "off":
        monkeypatch.setenv("HOST2_POUR_SIDES", "0")
    a = told(s)
    monkeypatch.setenv("HOST2_POUR_SIDES", "0")
    assert a == told(s) and "leaned to the right it is at" not in a and "edge's point on that side" not in a


def test_over_the_wire(pc, monkeypatch):      # noqa: F811
    d = PM.now(at(pc, monkeypatch, 3.0, wide=0.5)[0], reading(500.0, 500.0), "right")
    assert json.loads(json.dumps(d))["sides"] == d["sides"] and len(d["sides"]) == 4
