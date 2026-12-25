"""HOST2_SYRINGE_NOW=2: both hands at once on the syringe, asked of the body's own look for two hands.  No simulator: the look itself is a fake."""
import numpy as np
import pytest

from rua.bodies.unitree_g1d_dex3 import closing as G1
from rua.bodies.unitree_h2plus import closing as H2
from rua.host2 import syringe_hold as SH, syringe_now as SN
from rua.skills import _facts as F, _wall as WL
from rua.tests.test_syringe_now_1225 import AT, NAME, Draw, _item, lab  # noqa: F401 - the fixture


@pytest.fixture
def two(lab, monkeypatch):  # noqa: F811
    monkeypatch.setenv(SN.ENV, "2")
    monkeypatch.setenv("HOST2_REACH_GRIP", "1")
    asked = []

    class B:
        room_here, pairs, gets = True, True, True

        @staticmethod
        def paths_of(_bs, names):
            return tuple(names)

        @classmethod
        def alone(cls, _bs, cands, _paths):
            asked.append(("here", cands))
            return np.full(len(cands), cls.room_here)

        @classmethod
        def one_hand(cls, _bs, cands, _paths, enough=1):
            return [0] if cls.gets else []

        @classmethod
        def look(cls, _bs, cap, wall, _paths, xy, **_k):
            asked.append(("look", cap, wall, xy))
            i = next(i for i, c in enumerate(cap) if c["hand"] == "left")
            j = next(j for j, c in enumerate(wall) if c["hand"] == "right")
            return {"pairs": [(i, j, 12.4, 90, "wall")] if cls.pairs else [], "tried": 100, "met": 100, "s": 1.0}

    monkeypatch.setattr(WL, "body", lambda _s: B)
    lab.B, lab.asked = B, asked
    return lab


CHK = {"ok": False, "radial_mm": 248.3, "r_in_mm": 0.0, "under_liquid_mm": 145.0, "over_floor_mm": -135.0, "point_w": [0.675, 0.115, 0.772]}


@pytest.mark.parametrize("C", (G1, H2))
def test_the_places_asked(two, monkeypatch, C):
    monkeypatch.setattr(F, "closing", lambda _s: C)
    r = SH.look(two, Draw(chk=CHK))
    a = r["at"]
    assert a["under_mm"] == pytest.approx(5.0) and a["xy"] == [0.45, 0.22]
    assert a["lo"] - 0.912 == pytest.approx(a["disc"] - 0.994) == pytest.approx(0.917 - 0.005 - 0.772)      # the whole syringe goes up with its point
    (_h, here), (_l, cap, wall, _xy) = two.asked
    assert len(here) >= len(wall) > 100 and all(a["lo"] <= c["z"] <= a["hi"] for c in wall) and all(abs(c["z"] - a["disc"]) <= 0.0081 for c in cap)
    assert {c["shape"] for c in cap} <= {"tip"} and {c["hand"] for c in wall} == {"left", "right"}
    assert {round(c["z"] - a["lo"], 3) for c in wall} == {round(c["z"] - 0.912, 3) for c in here}              # .. and the same places on the barrel asked where it stands now


def test_the_sentence(two):
    s = SH.line(two, Draw(chk=CHK))[0]
    assert "its needle point 5 mm under the liquid" in s and "right hand at the barrel (" in s and "with the left hand at the disc (" in s and "12 mm between the hands, the one at the barrel there first (" in s
    assert "(at the barrel where the syringe stands now that hand has room so too and gets there: xyz [0.675, 0.115, 0.9" in s and s.endswith("the same pitch and roll).")
    two.B.gets = False
    assert SH.line(two, Draw(chk=CHK))[0].endswith("(at the barrel where the syringe stands now that hand does not get so).")
    two.B.room_here = False
    assert SH.line(two, Draw(chk=CHK))[0].endswith("(at the barrel where the syringe stands now that hand does not get so).")
    two.B.pairs = False
    assert "no pair of places was found: in 100 of 100 pairs the two hands meet." in SH.line(two, Draw(chk=CHK))[0]


def test_only_with_two(two, monkeypatch):
    s = SN.barrel(two, Draw(chk=CHK))
    assert "Both hands at once" in s and "Free space" in s and "closes with all its digits" not in s        # the holds it names leave the disc free
    two.B.gets = False
    s = SN.barrel(two, Draw(chk=CHK))
    assert "Both hands at once" in s and "closes with all its digits on its 16 mm part" in s
    monkeypatch.setenv(SN.ENV, "1")
    assert "Both hands at once" not in SN.barrel(two, Draw(chk=CHK))


def test_nothing_where_the_source_lies(two, monkeypatch):
    monkeypatch.setattr(F, "item", lambda _s, n: _item(n, tilt=0.0 if n == NAME else 80.0))
    assert SH.line(two, Draw(chk=CHK)) == ("", False)
    assert SH.line(two, Draw())[0] == "" and AT is not None
