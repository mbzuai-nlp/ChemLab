"""HOST2_WIDE_HOLD: where the middle of a standing round thing 80 to 110 mm across is when a closed hand holds it, and how far up its fingers stay on its straight wall.  No simulator."""
import re
import types

import numpy as np
import pytest

from rua.bodies.unitree_g1d_dex3 import closing as G1
from rua.skills import _facts as F
from rua.skills import _wide_hold as WH
from rua.skills import _widths as W


def bottle(wide=101, tall=225, **k):
    return {**dict(n="b_1", r=wide / 2e3, h=tall / 1e3, tilt=0.0, held=False, spec={}, cap=None, base=np.array([0.5, 0.2, 0.9]), top=np.array([0.5, 0.2, 0.9 + tall / 1e3])), **k}


@pytest.fixture
def lab(monkeypatch):
    monkeypatch.setenv("HOST2_WIDE_HOLD", "1")
    monkeypatch.setattr(F, "at", lambda sess, p: [float(c) for c in p])
    monkeypatch.setattr(F, "closing", lambda sess: G1)
    monkeypatch.setattr(W, "measure", lambda sess, d: [(0.001 * h, 0.097 if h <= 164 else 0.097 - 0.0014 * min(h - 164, 36)) for h in range(2, 225, 2)])      # a litre bottle as measured in lab 4
    return types.SimpleNamespace(step={"verb_class": "pick"})


def test_off_every_word_as_before(monkeypatch, lab):
    for v in ("0", None):
        monkeypatch.delenv("HOST2_WIDE_HOLD") if v is None else monkeypatch.setenv("HOST2_WIDE_HOLD", v)
        assert WH.behind(lab, "b_1", bottle(), "as it was.") == "as it was."


def test_the_place_on_both_sides(lab):
    s = WH.behind(lab, "b_1", bottle(), "L.")
    assert s.startswith("L. A closed hand holds something 101 mm across") and "power 24 mm, pinch 5 mm (measured on bottles 91 and 101 mm across). For b_1" in s
    left, right = (re.search(rf"([\d.]+) \(power\), ([\d.]+) \(pinch\) with the palm {n}", s).groups() for n in ("left", "right"))
    assert (left, right) == (("0.176", "0.195"), ("0.224", "0.205")) and "y 0.200, its own middle" in s            # palm left looks to +y: the thing is on that side of the grip point


def test_pinch_along_its_fingers_is_said_of_the_widest_only(lab):
    assert "Pinch moved straight along its fingers pushes" in WH.line(lab, "b_1", bottle(101)) and "Pinch moved" not in WH.line(lab, "b_1", bottle(91))


def test_the_shoulder(lab):
    s = WH.line(lab, "b_1", bottle())
    up, power, pinch = (float(x) for x in re.search(r"straight up to z ([\d.]+) .* up to z ([\d.]+) \(power\), z ([\d.]+) \(pinch\)", s).groups())
    assert up == pytest.approx(0.9 + 0.165, abs=0.0031) and up - power == pytest.approx(0.020, abs=0.002) and up - pinch == pytest.approx(0.032, abs=0.002)


def test_a_straight_jar_has_no_shoulder(monkeypatch, lab):
    monkeypatch.setattr(W, "measure", lambda sess, d: [(0.001 * h, 0.091) for h in range(2, 120, 2)])
    assert "narrows above that" not in WH.line(lab, "b_1", bottle(91, 120)) and "24 mm" in WH.line(lab, "b_1", bottle(91, 120))


@pytest.mark.parametrize("d", [bottle(56), bottle(78), bottle(115), bottle(tilt=12.0), bottle(held=True), bottle(spec={"footprint_m": (0.1, 0.1)}), bottle(r=0.0)])
def test_nothing_of_other_things(lab, d):
    assert WH.line(lab, "b_1", d) == ""


def test_only_at_a_pick_and_only_a_hand_that_was_measured(monkeypatch, lab):
    lab.step = {"verb_class": "pour"}
    assert WH.line(lab, "b_1", bottle()) == ""
    lab.step = {"verb_class": "pick"}
    monkeypatch.setattr(F, "closing", lambda sess: types.SimpleNamespace(low_table=G1.low_table, meets=G1.meets))
    assert WH.line(lab, "b_1", bottle()) == ""


def test_an_error_never_ends_the_opening(monkeypatch, lab):
    monkeypatch.setattr(W, "measure", lambda sess, d: 1 / 0)
    s = WH.behind(lab, "b_1", bottle(), "L.")
    assert "power 24 mm" in s and "straight up" not in s
