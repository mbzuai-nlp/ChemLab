"""HOST2_BESIDE_FIRST (rua/skills/_beside_first.py): the powder jar on the balance's pan has a turned pinch over its middle AND a hold beside it with air all the way in: both are named, that one first."""
import pytest

from rua.skills import _beside_first as BF, _facts as F
from rua.tests import test_beside_room_1223 as BR

PINCH = [(30, (30.0, 0.0, 90.0), "pinch", 1.176, [0.101, 0.105])]
TIP = [(90, (90.0, 0.0, 0.0), "tip", 1.176, [0.050])]


def air(h, k, mm, yaw, x):
    return 0.005 if h == "right" and k == "power" and abs(mm - 105) < 0.5 and abs(yaw - 65) < 1 else -0.01


def line(monkeypatch, on, ways=PINCH, room="1", air=air):
    monkeypatch.setenv(BF.ENV, on) if hasattr(BF, "ENV") else monkeypatch.setenv("HOST2_BESIDE_FIRST", on)
    monkeypatch.setattr(F, "turned_in", lambda sess, d, h: ([0.643, 0.414, 1.106], ways if h == "right" else []))
    return BR.line(monkeypatch, air, room)[0]


def test_both_holds_are_named_the_one_with_air_on_its_way_first(monkeypatch):
    was, s = line(monkeypatch, "0"), line(monkeypatch, "1")
    assert "Beside its middle" not in was and "beside its middle" not in was
    a, b = s.index("right hand, yaw_deg 65, pitch_deg 0, roll_deg 90, power open 105"), s.index("Right hand: yaw_deg 30")
    assert a < b and "5 mm of air round the hand there, and as much all along the straight line to it from [" in s
    first, rest = was.split(". ", 1)
    assert s.startswith(first + ". With its grip point beside its middle, open a little more than its 91 mm, a hand turned about the vertical stands clear") and s.endswith(". " + rest)      # not a word of the old ones lost


@pytest.mark.parametrize("kw", [dict(ways=TIP), dict(ways=PINCH + TIP), dict(room="0"), dict(air=lambda *a: -0.01)])
def test_as_before_where_tip_or_nip_fit_or_no_hold_beside_has_air(monkeypatch, kw):
    assert line(monkeypatch, "1", **kw) == line(monkeypatch, "0", **kw)


def test_no_way_over_the_middle_reads_as_before(monkeypatch):
    assert line(monkeypatch, "1", ways=[]) == line(monkeypatch, "0", ways=[]) and "nor turned about the vertical" in line(monkeypatch, "1", ways=[])
