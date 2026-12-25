"""HOST2_FIT_UPRIGHT: a hole that lets a held thing lean less than 3 deg asks for that: the turn that sets it straight, in tenths of a degree, the same in the start facts and in the [target] line."""
import math

import numpy as np
import pytest

from rua.host2 import first_text as FT, hand_words as HW
from rua.skills import _facts as F, _fit_upright as FU, _now as N, _tenths as TE
from rua.tests.test_tenths_1223 import BASE, D, HAND, IT, Q, REST, line, world  # noqa: F401


def leaning(deg, monkeypatch):
    a = math.radians(deg)
    top = [BASE[0] + 0.18 * math.sin(a), BASE[1], BASE[2] + 0.18 * math.cos(a)]
    it = dict(IT, top=top, tilt=round(deg, 1))
    monkeypatch.setattr(F, "item", lambda sess, cid: it)
    return it, dict(D, tilt=round(deg, 1), top=[round(c, 3) for c in top], place=dict(D["place"]))


def told(t):
    m = FT.re.search(r"yaw_deg (-?[\d.]+), pitch_deg (-?[\d.]+), roll_deg (-?[\d.]+)", t)
    return [float(x) for x in m.groups()] if m else None


def stands(it, ypr):
    """How far the thing leans (deg) with the hand turned from Q to ypr."""
    u = np.array(it["top"]) - np.array(it["base"])
    v = np.array(HW.rot_ypr(*ypr)) @ np.array(HW.rot(Q)).T @ (u / np.linalg.norm(u))
    return math.degrees(math.acos(min(1.0, v[2])))


def test_what_a_hole_allows():
    assert FU.allowed([(5, 10.0), (115.5, 0.75)])["deg"] == pytest.approx(0.372, abs=0.001)
    assert FU.allowed([(5, 10.0), (20, 8.0)]) is None and FU.allowed([(5, None)]) is None and FU.allowed([]) is None


@pytest.mark.parametrize("deg,askew", [(0.2, False), (0.8, True), (2.3, True)])
def test_the_start_facts_set_it_straight(world, monkeypatch, deg, askew):
    monkeypatch.setenv(FU.ENV, "1")
    s = world(10.0, (117, 0.7))
    it, _ = leaning(deg, monkeypatch)
    t = F.hand_at(s, it, REST)
    assert t.startswith("It stands upright with" if askew else "With the right hand turned as now")
    if askew:
        assert stands(it, told(t)) < 0.1 and f"leans {deg:.1f} deg" in t and "0.7 mm to a side" in t


@pytest.mark.parametrize("deg", [0.8, 2.3])
def test_the_target_line_names_the_same_turn_and_place(world, monkeypatch, deg):
    monkeypatch.setenv(FU.ENV, "1")
    s = world(10.0, (117, 0.7))
    it, d = leaning(deg, monkeypatch)
    t = F.hand_at(s, it, REST)
    N._place_hand_at(s, d)
    assert d["place"]["hand_ypr"] == pytest.approx(told(t), abs=0.11)
    assert max(abs(a - b) for a, b in zip(d["place"]["hand_at"], [float(x) for x in FT.re.search(r"xyz is \[([^\]]+)\]", t)[1].split(", ")])) < 0.0004


def test_a_wide_place_is_told_as_before(world, monkeypatch):
    it, _ = leaning(2.3, monkeypatch)
    s = world(10.0, (117, 8.0))
    monkeypatch.setenv(FU.ENV, "0")
    before = F.hand_at(s, it, REST)
    monkeypatch.setenv(FU.ENV, "1")
    assert F.hand_at(s, it, REST) == before


def test_off_nothing_changes(world, monkeypatch):
    monkeypatch.delenv(FU.ENV, raising=False)
    s = world(10.0, (117, 0.7))
    it, d = leaning(2.3, monkeypatch)
    assert F.hand_at(s, it, REST).startswith("With the right hand turned as now")
    N._place_hand_at(s, d)
    assert "hand_ypr" not in d["place"] and "place_lean" not in s.ctx


def test_the_first_message_reads_tenths():
    m = FT.HAND.search("- The place rack:A1 takes the right hand to xyz [0.5205, 0.2755, 1.1050], yaw_deg -80.4, pitch_deg 0.0, roll_deg 88.7: tube then stands upright in it")
    assert m and m[m.lastindex] == "yaw_deg -80.4, pitch_deg 0.0, roll_deg 88.7"
