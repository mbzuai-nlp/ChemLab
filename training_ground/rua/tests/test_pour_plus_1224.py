"""HOST2_POUR_PLUS: a pour's lines name every axis so that the turn about it is positive (told "by a negative angle back", then "a positive turn about [0, -1, 0]", the policy went back)."""
import json
import math
import re

import pytest

from rua.skills.pour import more as PM
from rua.tests.test_pour_more_1223 import TUBE, line, pc, reading, turned, world      # noqa: F401 - pc is a fixture

SIDES = {"forward": (1, 0), "back": (-1, 0), "to the right": (0, -1), "to the left": (0, 1)}


@pytest.fixture
def on(monkeypatch):
    for k in ("FACTS", "AXIS", "ROOM", "CLEAR", "PLUS"):
        monkeypatch.setenv("HOST2_POUR_" + k, "1")


def lean(axis, plus=True):
    k = PM.leaning(axis)
    if k["deg"] < PM.NEARLY_DEG:
        k = {"deg": k["deg"], "toward": None, "about": None, "four": "near" if k.get("about") else "up"}
    return dict(k, **({"plus": True} if plus else {}))


def test_upright_the_four_ways_are_all_positive():
    t = PM.lean_words(lean((0, 0, 1)), "0.6")
    assert t == ("tilted 0.6 deg (upright: a positive turn about [0, 1, 0] leans its mouth forward, about [0, -1, 0] back, about [1, 0, 0] to the right, about [-1, 0, 0] to the left)")
    assert PM.lean_words(lean((0.1, 0, 1)), "5.7").startswith("tilted 5.7 deg (nearly upright: a positive turn about [0, 1, 0] leans")


def test_the_axis_told_upright_is_the_one_told_leaning(on):
    """each of the four, turned by a positive angle, leans the mouth there; the next line names the same axis."""
    four = dict((w, [float(x) for x in a.split(",")]) for a, w in re.findall(r"about \[([^\]]*)\] (?:leans its mouth )?(forward|back|to the right|to the left)", PM.lean_words(lean((0, 0, 1)), "0")))
    assert set(four) == set(SIDES)
    for w, (x, y) in SIDES.items():
        k = lean((math.sin(math.radians(50)) * x, math.sin(math.radians(50)) * y, math.cos(math.radians(50))))
        assert k["about"] == pytest.approx(four[w], abs=1e-9), w
        a = [float(c) for c in re.search(r"\(a positive turn about \[([^\]]*)\] leans it further", PM.lean_words(k, "50"))[1].split(",")]
        assert a == pytest.approx(four[w], abs=0.005), w


def test_no_line_has_a_second_sign(on, pc, monkeypatch):      # noqa: F811
    """whole [target] lines, 24 directions, 0 to 85 deg, over and beside the mouth: one sign."""
    for b in range(0, 360, 15):
        ax = (math.cos(math.radians(b)), math.sin(math.radians(b)), 0)
        for deg in (0, 4, 15, 28, 50, 85):
            t = line(world(pc, monkeypatch, TUBE, (0.4 + 0.1 * (b % 2), 0.0, 1.2), turned(ax, deg)), reading(10.0, 10.0))
            assert "negative" not in t and "minus" not in t and t.count("a positive turn about") >= 1, t[:400]


def test_the_driver_needs_no_switch_and_off_is_as_before(on, pc, monkeypatch):      # noqa: F811
    s = world(pc, monkeypatch, TUBE, (0.4, 0.0, 1.2), turned((0, 1, 0), 2))
    d = json.loads(json.dumps(PM.now(s, reading(10.0, 10.0), None), default=float))
    monkeypatch.setenv("HOST2_POUR_PLUS", "0")
    assert "about [0, -1, 0] back" in PM.lean_words(d["lean"], "2")
    old = PM.now(s, reading(10.0, 10.0), None)["lean"]
    assert "plus" not in old and PM.lean_words(old, "2").endswith("upright: a turn about [0, 1, 0] leans its mouth forward, by a negative angle back; about [1, 0, 0] to the right, by a negative angle to the left)")
