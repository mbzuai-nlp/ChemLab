"""HOST2_HANG_REACH (rua/skills/_hang_reach.py): the tube clips of the NanoAssemblr Ignite told from the holder's own numbers.  No simulator."""
from types import SimpleNamespace as NS

import pytest

from rua.skills import _facts as F, _hang_reach as HR, _now
from rua.tests import needs

from .test_seat_reach_1224 import Seat, lab, line  # noqa: F401 - lab: the fixture

TO = {"instrument": "cytiva_nanoassemblrignite", "slot": "sample_tube"}
CLIP = {"point": (1.6, 0.1, 1.0105), "up": (0.0, 0.0, 1.0), "across_m": 0.005, "down_m": 0.008, "up_m": 0.012, "tilt_deg": 10.0}
WORDS = "takes hold of it by its top alone, once no hand holds it: at most 5 mm beside the clip's axis, 8 mm under or 12 mm over [0.600, 0.100, 1.010], tilted less than 10 deg; its top is "


@pytest.fixture()
def said(lab, monkeypatch):  # noqa: F811
    monkeypatch.setenv("HOST2_SEAT_REACH", "0")
    monkeypatch.setattr(HR, "seats", lambda inner: [dict(CLIP, point=(9.0, 9.0, 9.0)), CLIP])
    monkeypatch.setattr(_now, "upright_at", lambda *a: None)

    def go(to=TO, held="right"):
        w = lab([Seat()], to=to, p=(1.6075, 0.1, 0.903), held=held)
        w.item.update(top=[1.6075, 0.1, 1.0135], h=0.1105)
        return line(w, side=0.0075, up=0.003)
    return go


def test_the_target_line(said, monkeypatch):
    monkeypatch.delenv(HR.ENV, raising=False)
    off = said()
    assert "takes hold" not in off                                      # default: the line as it was
    monkeypatch.setenv(HR.ENV, "1")
    s = said()
    assert WORDS + "7.5 mm beside and 3 mm over that now" in s and s.split("; the clip takes hold")[0] in off, s
    assert "takes hold" not in said(to={"instrument": "agilent_gc8890b", "slot": "vial"})      # every other place as it was
    assert "takes hold" not in said(held=None)
    monkeypatch.setattr(HR, "seats", lambda inner: 1 / 0)               # a fault leaves the line
    assert said() == off


def test_the_first_message(monkeypatch):
    monkeypatch.setattr(HR, "seats", lambda inner: [CLIP])
    t = NS(world_loc=TO, rest_w=[1.6, 0.1, 0.9])
    at = lambda sess, p: "[" + ", ".join(f"{c:.3f}" for c in p) + "]"
    go = lambda t: HR.line(NS(inner=None), t, "tube_15ml_1", {"h": 0.1105}, t.rest_w, at)
    monkeypatch.delenv(HR.ENV, raising=False)
    assert go(t) is None
    monkeypatch.setenv(HR.ENV, "1")
    assert go(t) == ("The clip takes tube_15ml_1 only by its top, and only once no hand holds it: its top at [1.600, 0.100, 1.010] (its base centre then at [1.600, 0.100, 0.900]), no more than 5 mm beside "
                     "the clip's axis, no more than 8 mm under or 12 mm over that point, tilted less than 10 deg. Let go anywhere else it is not held there.")
    assert go(NS(world_loc=TO, rest_w=[1.6, 0.2, 0.9])) is None         # another place of the same instrument (the cartridge's)
    assert go(NS(world_loc={"instrument": "agilent_gc8890b"}, rest_w=[1.6, 0.1, 0.9])) is None


def test_the_seats_are_the_holders(monkeypatch):
    """numbers and points from the build's holder; seats that do not hang and other instruments' are left out"""
    OF = needs.build("matterix_tasks.chemlab_embodied.occupant_follow")
    from rua.host2 import cell_fit as CF

    eye = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    s = lambda iid, hang: {"iid": iid, "hang": hang, "p_link": (0.0, 0.0, 0.1), "up_link": (0.0, 0.0, 1.0)}
    f = NS(slots=[s(HR.IIDS[0], True), s(HR.IIDS[0], False), s("other", True)], _link=lambda s: ((1.0, 2.0, 3.0), eye))
    monkeypatch.setattr(CF, "holder_of", lambda inner: f)
    got = HR.seats(None)
    assert len(got) == 1 and got[0]["point"] == pytest.approx((1.0, 2.0, 3.1))
    assert (got[0]["across_m"], got[0]["down_m"], got[0]["up_m"], got[0]["tilt_deg"]) == (OF.HANG_ACROSS_M, OF.HANG_ALONG_DOWN_M, OF.ALONG_UP_M, OF.HANG_TILT_DEG)
