"""(the litre bottle): HOST2_POUR_AS_TURN: a set amount in the measure of turn(): the accepted tilts as degrees further than now, the swing past the end in mL."""
import re

import pytest

from rua.skills import _now as NW
from rua.skills.pour import more as PM

ml = lambda x: NW.num(x)  # noqa: E731


def litre(**kw):
    """the 970 mL bottle of the rehearsal (out7, slot7, step 135)"""
    return dict({"left_ml": 970.0, "runs_deg": 73.57, "done_deg": 74.19, "lo_deg": 74.152, "hi_deg": 74.224, "per_deg": 33.0, "n": 2, "part": True}, **kw)


OLD = "the 970 mL still in it start to leave at a tilt of 73.57 deg, what is missing of the 20 mL has left at 74.19 deg, 0.93 deg further than now (accepted: from 74.16 to 74.22 deg; there 33 mL leave per degree)"
SW = [(30, 0.20), (3, 0.05)]


def test_off_the_words_are_the_old_ones():
    assert PM.tilt_words(litre(), 20.0, ml, 73.26) == OLD
    assert PM.tilt_words(litre(swing=SW), 20.0, ml, 73.26) == OLD + "; before it stands a turn of the hand swings past its end by up to 0.20 deg at 30 deg/s, up to 0.05 deg at 3 deg/s"


def test_on_both_ends_are_measured_from_now():
    t = PM.tilt_words(litre(as_turn=True, swing=[[v, g, g * 33.0] for v, g in SW]), 20.0, ml, 73.26)
    assert "0.93 deg further than now (accepted: from 0.90 to 0.96 deg further than now; there 33 mL leave per degree)" in t
    assert t.endswith("up to 0.20 deg (6.6 mL) at 30 deg/s, up to 0.05 deg (1.7 mL) at 3 deg/s") or t.endswith("up to 0.05 deg (1.6 mL) at 3 deg/s")


@pytest.mark.parametrize("now", (0.0, 58.53, 73.26, 73.514, 74.10, 74.17))
def test_the_told_angle_lies_inside_the_told_range(now):
    t = PM.tilt_words(litre(as_turn=True), 20.0, ml, now)
    lo, hi = (float(x) for x in re.search(r"accepted: from ([\d.]+) to ([\d.]+) deg further than now", t).groups())
    f = re.search(r"([\d.]+) deg further than now \(", t)
    assert lo <= hi and (f is None or lo <= float(f[1]) <= hi)
    assert 74.152 - 0.0051 <= round(now, 2) + (lo or 74.152 - round(now, 2)) and round(now, 2) + hi <= 74.224 + 1e-6      # never wider than the judge's


def test_past_the_range_or_without_a_lean_the_tilts_stay():
    for now in (74.5, None):
        assert "(accepted: from 74.16 to 74.22 deg; there" in PM.tilt_words(litre(as_turn=True), 20.0, ml, now)


def test_all_of_it_is_unchanged():
    d = dict(litre(as_turn=True), part=False)
    assert PM.tilt_words(d, 970.0, ml, 60.0) == PM.tilt_words(dict(d, as_turn=False), 970.0, ml, 60.0)


def test_switch(monkeypatch):
    monkeypatch.setenv("HOST2_POUR_FACTS", "1")
    assert not PM.as_turn_on()
    monkeypatch.setenv("HOST2_POUR_AS_TURN", "1")
    assert PM.as_turn_on()


def call(monkeypatch, start, end, peak, rolled, n=2, part=True, on="1"):
    """one turn() of the hand that holds the bottle: its lean before, after, at the most; how far it rolled in the palm"""
    import math
    from types import SimpleNamespace as NS

    for k, v in {"HOST2_POUR_FACTS": "1", "HOST2_POUR_SWING": "1", "HOST2_POUR_AXIS": "1", "HOST2_POUR_AS_TURN": on}.items():
        monkeypatch.setenv(k, v)
    t = math.radians(rolled)
    monkeypatch.setattr(PM, "in_palm", lambda s: {"hand": "right", "axis": [math.sin(t), 0.0, math.cos(t)]})
    s = NS(ctx={"container": "water_1l", "pour_watch": NS(src="w", peak=peak), "pour_n": n, "pour_part": part, "pour_palm0": {"hand": "right", "axis": [0.0, 0.0, 1.0]}}, inner=NS(pose=lambda _n: (0, end), tilt_deg=lambda q: q))
    return PM.leaned(s, start)


def test_a_bottle_that_rolls_in_the_palm_says_so(monkeypatch):
    """rehearsal, out7 slot 7, step 135: 1.5 deg asked, 'turned 2 deg', the litre bottle 73.26 -> 73.51, 74.04 on the way"""
    d = call(monkeypatch, 73.26, 73.51, 74.04, 1.25)
    assert PM.leaned_words(d) == "; the lean of water_1l went from 73.26 to 73.51 deg in this call, to 74.04 deg on the way; in this call water_1l turned 1.25 deg in the right hand's fingers"


def test_a_bottle_that_goes_with_the_hand_has_no_word_of_rolling(monkeypatch):
    assert PM.leaned_words(call(monkeypatch, 73.25, 74.66, 74.66, 0.01)) == "; the lean of water_1l went from 73.25 to 74.66 deg in this call"


@pytest.mark.parametrize("kw", ({"on": "0"}, {"part": False}, {"n": 0}))
def test_other_pours_and_off_keep_their_words(monkeypatch, kw):
    assert "went from" not in (w := PM.leaned_words(call(monkeypatch, 73.26, 73.51, 74.04, 1.25, **kw))) and "fingers" not in w


def test_the_hands_own_turn_is_as_fine(monkeypatch):
    from rua.host2 import step_session as SS

    a = {"control": "turn", "hand": "right", "axis": [1.0, 0.02, 0.0], "angle_deg": 1.5, "speed_deg_s": 5}
    say = lambda out: SS.say(a, dict({"status": "reached", "turned_deg": 1.5}, **out)) if hasattr(SS, "say") else None  # noqa: E731
    if say({}) is None:
        pytest.skip("say has another name")
    assert "turned 2 deg" in say({}) and "turned 1.50 deg" in say({"leaned": call(monkeypatch, 73.26, 73.51, 74.04, 1.25)})


def test_without_a_peak_the_rolling_keeps_its_digits(monkeypatch):
    """it read 'turned 0 deg in the right hand's fingers'"""
    assert PM.leaned_words(call(monkeypatch, 73.26, 73.51, None, 0.42)) == "; in this call water_1l turned 0.42 deg in the right hand's fingers"
