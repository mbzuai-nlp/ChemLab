"""HOST2_RING_TURN (default 0): how a spatula stands in its stand's ring, and which way its spoon goes when the hand goes.  On the recorded moves (mannitol 30, nip on the blade, 12-25 00:01 to 00:17)."""
import math
from types import SimpleNamespace as NS

import numpy as np
import pytest

from robot_harness.core.paths import setup_chemlab

from rua.tests import needs  # noqa: E402
needs.lab()
setup_chemlab()

from rua.skills import _facts as F, _rare as RA, _tool_hold as TH  # noqa: E402

ENV = "HOST2_RING_TURN"
SPEC = {"spoon_m": (-0.0705, 0.0, 0.00125), "spoon_r_m": 0.0045, "spoon_half_len_m": 0.0045,
        "parts": {"spoon": ("cyl", (-0.0705, 0.0, 0.00125), (0.0045, 0.0025)), "rod": ("box", (-0.0185, 0.0, 0.0), (0.105, 0.0035, 0.0035)), "blade": ("box", (0.0545, 0.0, 0.0), (0.041, 0.005, 0.0008))}}
MIDDLE = (0.573, -0.234)                                              # where the spoon's centre hangs in the stand; the hole's own middle is 1.25 mm ahead of it
TOP = 0.9595                                                          # the ring's upper edge: 30.5 mm over the spoon's centre at z 0.929
RING = {"up_mm": 66.5, "across_mm": 11.5, "low_mm": 48.0, "top_mm": 52.0, "wall_mm": [8.25, 8.54, 9.53, 9.9, 8.08, 7.25, 7.0, 7.25, 8.08, 8.13, 6.64, 5.95, 5.75, 5.95, 6.64, 8.13, 8.08, 7.25, 7.0, 7.25, 8.08, 9.9, 9.53, 8.54]}          # as measured in the room, 12-25 02:54: a square hole of 14 mm, its middle 0.75 mm beside the tool's
# the hand, the spoon's centre: a turn, and the next one
MOVES = [((0.572, -0.234, 1.057), (0.569, -0.232, 0.914), (0.576, -0.236, 1.057), (0.567, -0.234, 0.914)),
         ((0.576, -0.236, 1.072), (0.568, -0.235, 0.929), (0.573, -0.234, 1.072), (0.569, -0.233, 0.929)),
         ((0.573, -0.234, 1.072), (0.569, -0.233, 0.929), (0.580, -0.234, 1.072), (0.567, -0.231, 0.929)),
         ((0.580, -0.234, 1.072), (0.567, -0.231, 0.929), (0.566, -0.234, 1.072), (0.571, -0.234, 0.929)),
         ((0.566, -0.234, 1.072), (0.571, -0.234, 0.929), (0.570, -0.229, 1.072), (0.569, -0.229, 0.929))]


def scene(monkeypatch, hand, spoon):
    u = np.asarray(hand, float) - np.asarray(spoon, float)
    u /= np.linalg.norm(u)
    y = np.array([0.0, 1.0, 0.0]) - u[1] * u
    y /= np.linalg.norm(y)
    R = np.stack([u, y, np.cross(u, y)], axis=1)
    monkeypatch.setattr(RA, "ring", lambda s, t: dict(RING))
    monkeypatch.setattr(F, "holder", lambda s, n: "left")
    monkeypatch.setattr(F, "model_xyz", lambda s, h: list(hand))
    monkeypatch.setattr(F, "at", lambda s, p: [float(c) for c in p])
    monkeypatch.setattr(F, "way", lambda s, d, k=2: [round(float(c) / float(np.linalg.norm(d)), k) for c in d])
    inner = NS(_dock_pose=lambda n: ([*MIDDLE, TOP - 0.0520], None), _tool_pose=lambda n: ([0, 0, 0], R))
    tu = NS(verb="scrape", name="spat", inner=inner, tool=NS(spec=SPEC), T=NS(add=lambda a, b: a, mat_vec=lambda R, v: v, quat_mat=lambda q: None),
            tool_now=lambda: ([float(a + 0.1 * b) for a, b in zip(spoon, u)], list(spoon), list(u), None))
    return NS(inner=inner), tu


def line(monkeypatch, hand, spoon):
    sess, tu = scene(monkeypatch, hand, spoon)
    r = TH.in_ring(sess, tu, list(spoon))
    return r, TH.ring_words(r)


def test_off_the_line_is_the_old_one(monkeypatch):
    monkeypatch.setenv(TH.ENV, "2")
    monkeypatch.delenv(ENV, raising=False)
    r, s = line(monkeypatch, *MOVES[1][2:])
    assert "stands" not in r
    assert s == "; its spoon is still under the ring of the stand, over it once it is 35 mm higher, 4.1 mm beside the ring's middle (from the spoon's centre to there [+0.004, -0.001]); it comes through up to 1.2 mm beside it"


def test_on_the_side_and_the_lever_are_the_recorded_ones(monkeypatch):
    monkeypatch.setenv(TH.ENV, "2")
    monkeypatch.setenv(ENV, "1")
    for h0, s0, h1, s1 in MOVES:
        r, s = line(monkeypatch, h0, s0)
        k = r["stands"]
        d = np.asarray(k["to"], float) / np.linalg.norm(k["to"])
        assert d[0] < -0.7, (s0, k)                                    # the rod lies on the side towards the robot in every one of them
        hand, spoon = 1e3 * float((np.asarray(h1) - h0)[0]), 1e3 * float((np.asarray(s1) - s0)[0])
        assert hand * spoon < 0 and -spoon / hand == pytest.approx(k["turn"], abs=1.2 / abs(hand)), (hand, spoon, k)          # each place is told to 1 mm: up to 1 mm between two
        assert s.endswith(f"to that side, the tool turns about the ring and the spoon goes the other way, about {k['turn']:.1f} mm for each mm") and "the spoon's way, not the hand's" in s
        assert ("the tool lies against the ring on the side [" in s) == (k["room_mm"] < TH.TOUCH_MM)
    assert sum(line(monkeypatch, h0, s0)[0]["stands"]["room_mm"] <= 1.5 for h0, s0, _, _ in MOVES) == 5


def test_a_spoon_that_passes_keeps_the_old_words(monkeypatch):
    monkeypatch.setenv(TH.ENV, "2")
    monkeypatch.setenv(ENV, "1")
    r, s = line(monkeypatch, (0.573, -0.234, 1.057), (0.573, -0.2335, 0.914))
    assert r["stands"]["room_mm"] == pytest.approx(4.1, abs=0.2) and "the hand" not in s and s.endswith("it comes through up to 2.5 mm beside it")


def test_free_in_the_ring_only_its_room_is_told(monkeypatch):
    monkeypatch.setenv(TH.ENV, "2")
    monkeypatch.setenv(ENV, "1")
    r, s = line(monkeypatch, (0.576, -0.234, 1.057), (0.5712, -0.234, 0.914))
    assert r["stands"]["room_mm"] > TH.TOUCH_MM and f"the tool has {r['stands']['room_mm']:.0f} mm of room in the ring on the side [" in s and "when the hand goes farther to that side, the tool turns about the ring" in s


@pytest.mark.parametrize("deg", [59, 90])
def test_a_tool_that_lies_beside_it_is_not_in_the_ring(monkeypatch, deg):
    """run6, acetanilide k 347, slot 7, round 36: leaning 59 deg over the rack, its spoon low: the line said that it has to come up through the ring."""
    monkeypatch.setenv(TH.ENV, "2")
    monkeypatch.setenv(ENV, "1")
    sp = (0.575, -0.234, 0.930)
    a = math.radians(deg)
    r, s = line(monkeypatch, (sp[0] - 0.143 * math.sin(a), sp[1], sp[2] + 0.143 * math.cos(a)), sp)
    assert r["stands"] == {"in": False} and s == "; it is beside the ring of its stand, not in it"


def test_the_wall():
    w = [6.0] * 24
    assert TH.gap(w, 0.0, 0.0)[0] == pytest.approx(6.0, abs=0.06)
    g, d = TH.gap(w, -4.0, 0.0)
    assert g == pytest.approx(2.0, abs=0.06) and d[0] == pytest.approx(-1.0, abs=0.01)
    g, d = TH.gap(w, 8.0, 0.0)
    assert g == pytest.approx(-2.0, abs=0.06) and d[0] == pytest.approx(1.0, abs=0.01)      # from outside: the way out stays the way to the wall
    assert TH.gap([6.0, None] * 12, 0.0, 0.0)[0] == pytest.approx(5.8, abs=0.06)


def test_the_middle_is_the_holes_own():
    """12-25 03:23, lab 3: the 150 mm spatula hangs 1.25 mm beside the middle of its hole of 14 mm; its spoon (9 mm) comes through up to 2.5 mm beside the middle, not 1.2."""
    x, y, g = TH.middle(RING["wall_mm"])
    assert x == pytest.approx(1.25, abs=0.1) and y == pytest.approx(0.0, abs=0.1) and g == pytest.approx(7.0, abs=0.06)
    x, y, g = TH.middle([7.0, 7.25, 8.08, 9.9, 8.95, 8.02, 7.75, 8.02, 8.95, 9.9, 8.08, 7.25, 7.0, 7.25, 8.08, 8.84, 7.22, 6.47, 6.25, 6.47, 7.22, 8.84, 8.08, 7.25])          # the 200 mm one beside it
    assert abs(x) < 0.1 and y == pytest.approx(0.75, abs=0.1) and g == pytest.approx(7.0, abs=0.06)


def test_never_the_end_of_a_turn(monkeypatch):
    monkeypatch.setenv(TH.ENV, "2")
    monkeypatch.setenv(ENV, "1")
    sess, tu = scene(monkeypatch, *MOVES[0][2:])
    monkeypatch.setattr(RA, "ring", lambda s, t: {"up_mm": 66.0, "across_mm": 11.5})                    # no wall measured: the old words
    assert TH.ring_words(TH.in_ring(sess, tu, [0.569, -0.233, 0.929])).endswith("it comes through up to 1.2 mm beside it")


def test_the_way_out_is_the_hands_place():
    """calcination 79 on try5c: "over it once it is 56 mm higher"; the hand stood at z 1.058, the model said "lift it straight out" and went to z 1.000, 1.015, 1.020: down."""
    r = {"under_mm": 56.0, "off_mm": 0.6, "way": [0.0, 0.001], "pass_mm": 4.5}
    a, b = TH.ring_words(r), TH.ring_words({**r, "hand": ("right", [0.581, -0.438, 1.114], 10.0)})
    assert "over it once it is 56 mm higher, 0.6 mm beside" in a
    assert b == a.replace("over it once it is 56 mm higher", "10 mm over that ring once the right hand is at [0.581, -0.438, 1.114], turned as now, straight up from here")
    k = {"stands": {"room_mm": 0.2, "to": [-1.0, 0.0], "turn": 0.33}, "off_mm": 5.1}
    assert "still under the ring of the stand, 10 mm over that ring once the left hand's z is 1.109, 5.1 mm beside" in TH.ring_words({**r, **k, "under_mm": 43.0, "hand": ("left", [0.541, -0.334, 1.109], 10.0)})
    q = TH.ring_words({**r, "off_mm": 5.1, "hand": ("left", [0.541, -0.334, 1.109], 10.0)})      # the same without the reading of the ring's wall
    assert "once the left hand's z is 1.109, 5.1 mm beside" in q and "turned as now" not in q
