"""HOST2_PLACE_AIR, default 0: the told place of a held thing a few mm over its seat, where at the seat itself no turn of the hand is clear (rua/skills/_place_air.py; the photometer's cell, the GC's sampler)."""
import re

import numpy as np
import pytest

from rua.host2 import first_text as FT
from rua.skills import _clear_turn as CT, _now as N, _place_air as PA
from rua.tests.test_place_turn_1223 import BLOCKED, facts, sess_of      # noqa: F401 - the same fixture: hand 0.1 m behind the thing's foot, 0.05 m above it; the place at (0.65, 0.41, 1.0)

CELL = [dict(turn=t, free=False, why="goal_inside", part="right_hand_index_1_link", thing="hach_dr6000", mm=mm) for t, mm in ((0, 30), (30, 60), (-30, 25), (60, 80), (-60, 20), (90, 90), (-90, 15))]


def test_only_turns_that_are_nearly_clear_are_asked_the_nearest_first():
    assert PA.nearly(CELL, 0.001) == [-90] and PA.nearly(CELL, 0.006) == [-60, -90] and PA.nearly(CELL, 0.010) == [-30, -60, -90]
    assert PA.nearly([dict(turn=0, why="in_the_way"), dict(turn=30, why="IK_UNREACHABLE", mm=4), dict(turn=60, why="goal_inside", mm=2, back_mm=40)], 0.010) == [0]      # clear without a way: asked; out of reach, or far from clear: not


def test_asked_lower_than_told_by_what_the_check_lets_pass(monkeypatch):
    seen = {}
    def beside(inner, bs, ad, n, h, goal, offs, turns):
        seen.update(offs=offs, turns=turns)
        return seen["r"]
    monkeypatch.setattr(CT, "beside", beside)
    s = sess_of()
    seen["r"] = {"turn": -90, "off": (0.0, 0.0, 0.004), "free": True}
    assert PA.find(s, {"n": "cuv"}, "right", [0.65, 0.41, 1.0], CELL) == {"turn": -90, "up_m": 0.008}
    assert [round(1e3 * o[2]) for o in seen["offs"]] == [1, 4, 6] and all(o[:2] == (0.0, 0.0) for o in seen["offs"]) and seen["turns"] == [-60, -90]
    seen["r"] = dict(seen["r"], free=False)                                  # clear there, but no way to it: not told as the place
    assert PA.find(s, {"n": "cuv"}, "right", [0.65, 0.41, 1.0], CELL) is None
    seen.clear()
    assert PA.find(s, {"n": "cuv"}, "right", [0.65, 0.41, 1.0], [dict(turn=0, why="IK_UNREACHABLE", mm=60)]) is None and not seen      # nothing nearly clear: not asked


@pytest.fixture
def cell(facts, monkeypatch):                     # noqa: F811
    monkeypatch.setenv("HOST2_PLACE_AIR", "1")
    monkeypatch.setenv("HOST2_PLACE_HAND_AT", "1")

    def say(up_free=0.005, side=0.0, turn=-90, beside=None):
        def ask(inner, bs, ad, n, h, goal, offs, turns=CT.TURNS_DEG):
            if len(offs[0]) == 2:
                return beside
            r = next((o for o in offs if o[2] >= up_free - 0.004 - 1e-9), None)
            return {"turn": turn, "off": r, "free": True} if r and turn in turns else None
        monkeypatch.setattr(CT, "beside", ask)
        s = sess_of()
        s.ctx = {}
        return facts([r for r in CELL], sess=s, side=side), s
    return say


def test_the_told_place_names_the_height_the_turn_and_why(cell):
    s, sess = cell()
    assert s == ("It stands upright with the right hand at yaw_deg -90, pitch_deg 5, roll_deg 0; turned so, its base centre is 5 mm above its place, at [0.65, 0.41, 1.005], when that hand's xyz is [0.65, 0.51, 1.055]. "
                 "With its base centre exactly at its place no turn of that hand is clear from where the robot stands (turned as now: the right hand index 1 would be 30 mm inside hach_dr6000); let go 5 mm above it, it comes down by itself.")
    assert sess.ctx["place_turn"] == {"hand": "right", "ypr": [-90.0, 5.0, 0.0], "off": [0.0, 0.0, 0.005]}
    for w in ("should", "better", "try ", "instead", "must"):
        assert w not in s


def test_off_or_nothing_near_or_a_clear_place_at_0_mm_the_words_are_as_before(cell, facts, monkeypatch):      # noqa: F811
    assert "above its place" not in cell(up_free=0.02)[0] and "not clear either" in cell(up_free=0.02)[0]
    s = cell(side=0.04, beside={"turn": 60, "off": (-0.02, 0.0), "free": True})[0]
    assert "20 mm nearer to the robot than that point" in s and "above its place" not in s                        # beside the middle it is clear at 0 mm: that spot, as before
    assert "5 mm above its place" in cell(side=0.04, beside={"turn": 60, "off": (-0.02, 0.0), "free": False})[0]    # clear there, but no way to it: over the middle
    assert "above its place" not in facts([{"turn": 0, "free": True}])
    monkeypatch.setenv("HOST2_PLACE_AIR", "0")
    assert "above its place" not in cell()[0] and "not clear either" in cell()[0]


def test_the_first_text_and_the_target_line_name_the_same_place(cell, monkeypatch):
    s, sess = cell()
    ls = ["- The place hach_dr6000:cell: cuvette_qs_1's base centre belongs at [0.65, 0.41, 1.0], within 5 mm sideways and 10 mm in height, tilted less than 10 deg.",
          "- cuvette_qs_1 is held in the right hand and turns with it. Its base centre is [+0.100, +0.000, -0.050] from that hand's xyz [0.4, -0.2, 1.05] now.", "- " + s]
    out = FT._place(list(ls), {}, {"right": {"holding": "cuvette_qs_1", "quat_xyzw": [0, 0, 0, 1]}})
    assert out[0].startswith("- The place hach_dr6000:cell takes the right hand to xyz [0.65, 0.51, 1.055], yaw_deg -90, pitch_deg 5, roll_deg 0: cuvette_qs_1 then stands upright in it, its base centre 5 mm above its place, "
                             "at [0.65, 0.41, 1.005]; it belongs at [0.65, 0.41, 1.0], within 5 mm sideways") and out[0].endswith("it comes down by itself.") and len(out) == 2
    from rua.skills import _facts
    monkeypatch.setattr(_facts, "model_xyz", lambda sess, h: [0.4, -0.2, 1.05])
    d = {"name": "cuvette_qs_1", "hand": "right", "up_mm": 0.0, "held": True, "at": [0.5, -0.2, 1.0], "top": [0.5, -0.2, 1.045], "tilt": 0.0, "place": {"name": "hach_dr6000:cell", "at": [0.65, 0.41, 1.0], "side_mm": 628.0, "up_mm": 0.0, "tol_mm": [5.0, 10.0]}}
    sess.ctx["place_turn"]["ypr"] = [-90.0, 0.0, 0.0]                    # the fixture's turn leans the thing by its made-up 5 deg of pitch: here one that keeps it upright
    N._place_hand_at(sess, d)
    p = d["place"]
    assert p["hand_up_mm"] == 5 and p["hand_ypr"] == [-90, 0, 0] and np.allclose(p["hand_at"], [0.65, 0.51, 1.055], atol=1e-6)
    line = N._t_place(d)
    assert line.endswith(f"; it is not in its place now: it stands upright 5 mm above it once the right hand is at [{', '.join(f'{c:.3f}' for c in p['hand_at'])}], yaw_deg -90, pitch_deg 0, roll_deg 0")
    assert len(re.findall("once the right hand is at", line)) == 1
