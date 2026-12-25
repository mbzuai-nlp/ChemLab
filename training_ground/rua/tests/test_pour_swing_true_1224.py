"""HOST2_POUR_SWING_TRUE: the told overswing of a turn is the one measured with the acid bottle too, down to 3 deg/s (rehearsal of next_h: told 0.09, went 0.20: 49.5 of 45 mL)."""
from types import SimpleNamespace as NS

from rua.bodies.unitree_g1d_dex3 import tilt_room as TR
from rua.skills.pour import more as PM


class Body:
    __module__ = "rua.bodies.unitree_g1d_dex3.session"


ACID = {"part": True, "lo_deg": 90.2, "hi_deg": 90.4}


def test_the_measured_table_is_told(monkeypatch):
    monkeypatch.setenv("HOST2_TURN_SMALL", "1")
    monkeypatch.setenv("HOST2_POUR_SWING", "1")
    s = NS(bs=Body())
    monkeypatch.setenv("HOST2_POUR_SWING_TRUE", "0")
    assert PM.swing(s, ACID) == [list(x) for x in TR.SWING]              # off: as before
    monkeypatch.setenv("HOST2_POUR_SWING_TRUE", "1")
    assert PM.swing_words(PM.swing(s, ACID)) == "; before it stands a turn of the hand swings past its end by up to 0.20 deg at 30 deg/s, up to 0.20 deg at 15 deg/s, up to 0.13 deg at 10 deg/s, up to 0.10 deg at 5 deg/s, up to 0.05 deg at 3 deg/s"
    assert PM.swing(s, dict(ACID, lo_deg=80.0)) is None                  # a wide range: not told, as before


def test_no_speed_is_told_smaller_than_was_measured_before():
    was = dict(TR.SWING)
    for v, g in TR.SWING_TRUE:
        assert g >= was.get(v, 0.0)
    assert [v for v, _ in TR.SWING_TRUE] == sorted((v for v, _ in TR.SWING_TRUE), reverse=True) and all(a[1] >= b[1] for a, b in zip(TR.SWING_TRUE, TR.SWING_TRUE[1:]))
