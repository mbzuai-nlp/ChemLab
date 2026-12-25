"""HOST2_NARROW_NO (default 0): four sentences that denied more than had been looked at (rua/skills/_narrow_no.py)."""
import json
import pathlib
import re

import pytest

from robot_harness.core.paths import setup_chemlab

from rua.tests import needs  # noqa: E402
needs.lab()
setup_chemlab()

from rua.host2 import step_session as SS  # noqa: E402
from rua.skills import _cap_room as CR, _fallen as FL, _narrow_no as NN  # noqa: E402

ROOT = pathlib.Path(NN.__file__).parents[1]


@pytest.mark.parametrize("v", [None, "0", "1"])
def test_no_way_around(monkeypatch, v):
    monkeypatch.delenv(NN.ENV, raising=False) if v is None else monkeypatch.setenv(NN.ENV, v)
    o = {"control": "move", "status": "stopped", "reason": "in_the_way", "in_the_way": ["cage"], "goal_inside": None, "plan_ms": 2412}
    old = "; in its way: cage; no way around was found: it stopped clear of it"
    assert SS._way(o) == (old if v != "1" else "; in its way: cage; no way around was found in the 2.4 s it was looked for, from where the hand stood: it stopped clear of it")
    assert SS._way(dict(o, plan_ms=None)) == old                                  # how long is not known: no number is made up
    assert SS._way(dict(o, reason="contact")) == (old if v != "1" else "; in its way: cage; no way around was found in the 2.4 s it was looked for, from where the hand stood").removesuffix(": it stopped clear of it")


@pytest.mark.parametrize("v", ["0", "1"])
def test_a_lying_thing(monkeypatch, v):
    monkeypatch.setenv(NN.ENV, v)
    how = "clear across it as it lies" if v == "0" else "clear straight across it (up to 20 deg to either side) as it lies"
    no = {"over": False}
    assert FL.words({"tall_mm": 57, "where": None, "hands": {"left": no, "right": no}}) == f"neither hand is {how}"
    can = {"at": [0.7, 0.0, 0.9], "at_mm": 40, "way": "yaw_deg 0, pitch_deg 15, roll_deg 0: tip open 30 mm"}
    s = FL.words({"tall_mm": 57, "where": None, "hands": {"left": can, "right": no}})
    assert s.startswith("clear across it as it lies: the left hand") and s.endswith(f"; the right hand is not {how}")       # what is clear reads as before


@pytest.mark.parametrize("v", ["0", "1", "2"])
def test_no_closing_shape(monkeypatch, v):
    from rua.bodies.unitree_g1d_dex3 import closing as C

    monkeypatch.setenv(NN.ENV, v)
    assert {w for w, _p, _r in C.WAYS} == {"palm sideways", "palm down", "pitch 15", "pitch 45", "pointing down"}      # all with yaw 0: what the sentence says was asked
    wide, turned = "sideways, down or back", "sideways, down or back, nor turned about the vertical by 30, 60 or 90 deg to either side"
    o = {"control": "move", "status": "refused", "reason": "goal_inside", "goal_inside": {"part": "right_hand_palm_link", "thing": "mt_xpr204e", "depth_mm": 12},
         "clear_open": {"pinch": [], "power": []}, "clear_words": [], "clear_ways": [], "clear_tried": wide}
    s = SS._way(o)
    assert ("(turned about the vertical: not looked at)" in s) == (v == "2") and ("; nor in any closing shape with the palm sideways, down or back" in s) == (v != "2"), s
    for t in (turned, "sideways, down, back or forward"):
        assert f"; nor in any closing shape with the palm {t}" in SS._way(dict(o, clear_tried=t))


def test_what_is_asked_is_what_is_said():
    """The turns asked across a lying thing are none further than 20 deg from straight across it."""
    from rua.host2.labtask import mishapstart as MI

    t = [g for s in FL.stages(MI.across([0.7, 0.05, 0.9], [0.7, -0.06, 0.9])) for g in s]
    assert t and max(min(abs((a - c + 90) % 180 - 90) for c in (0.0,)) for a in t) <= 20.0 + 1e-6


@pytest.mark.parametrize("v", ["0", "1"])
@pytest.mark.parametrize("why", [{"why": "ik", "mm": 79}, {"why": "goal_inside", "part": "right_hand_palm_link", "thing": "esco_efa5uduvw", "mm": 30}])
def test_a_pipette_over_the_mouth(monkeypatch, v, why):
    from rua.skills import _now as NW

    monkeypatch.setenv(NN.ENV, v)
    d = {"verb": "pipette", "hand": "left", "end": "the tip's end"}
    s = NW._t_tip_more(d, {"what": "draw", "words": True, "hand_at": [1.0, 0.0, 1.3], "over": True, "room": {"why": why, "lower_mm": 40}})
    a = "at no turn about the upright (30, 60, 90 deg to either side) does it stand clear there"
    b = "at none of the six other turns about the upright tried there (30, 60, 90 deg to either side) does the hand have room and the arm get there from where the robot stands now"
    assert ((a in s) == (v == "0")) and ((b in s) == (v == "1")) and ("; held 40 mm lower on its handle, turned as now, " + ("it does" if v == "0" else "the hand has room there")) in s, s


@pytest.mark.parametrize("v", ["0", "1"])
def test_a_loose_cap(monkeypatch, v):
    monkeypatch.setenv(NN.ENV, v)
    s = CR.text({"left": {(30, 15, 0): ["power", "pinch"]}, "right": {(0, 15, 0): ["pinch"]}}, {"left": "open 177 mm the end of the left index finger would be 6 mm inside std_zn_1000"})
    assert s.endswith(" The left hand with fingers forward (yaw 0) " + ("has none" if v == "0" else "has too little room at one opening or more") + ": open 177 mm the end of the left index finger would be 6 mm inside std_zn_1000.")


