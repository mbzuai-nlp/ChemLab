"""(points of an earlier check): HOST2_CAP_WORDS=1: three wordings of the cap's lines that read as contradictions"""
import pytest

from rua.host2 import cap_thread as CT
from rua.skills import _now as N

LAID = {"open_mm": 46.0, "wide_mm": 58.0, "on": ""}


def line(**k):
    d = dict(name="jar", on=False, turned=0.0, asked=450.0, closing=True, at=[0.5, 0.1, 1.0], hand="left", seat_mm=25.0, of={"tilt": 0.0, "side_mm": 0.0, "how": "upright", "on": "at bench:P1"})
    d.update(k)
    return N._t_cap(d).split("; centred at")[0]


def test_the_opening_is_told_only_beside_a_cap_the_hand_does_not_grip(monkeypatch):
    size = " (that hand is 46 mm open, the cap is 58 mm across)"
    for on in (False, True):
        monkeypatch.setattr(N, "CAP_WORDS", on)
        assert line(laid=LAID) == "cap of jar: off, in the left hand" + size * (not on) + ", 25 mm from its seat on the mouth"
        assert line(laid=dict(LAID, on="on the bench")) == "cap of jar: off, still on the bench, in the left hand's grip" + size * (not on) + ", 25 mm from its seat on the mouth"
        assert size in line(laid=dict(LAID, on="on the bench"), uncounted=True) and "not gripping it as the thread counts it" in line(laid=dict(LAID, on="on the bench"), uncounted=True)
        assert size not in line()


def test_on_the_thread_from_the_first_counted_degree(monkeypatch):
    for on in (False, True):
        monkeypatch.setattr(N, "CAP_WORDS", on)
        assert line(seated=True).startswith("cap of jar: on the thread start, turned 0 of 450 deg closed")
        assert line(seated=True, turned=350.0).startswith("cap of jar: on the thread, turned 350 of 450 deg closed" if on else "cap of jar: on the thread start, turned 350 of 450 deg closed")
        assert line(seated=True, closing=False).startswith("cap of jar: off the thread, on the mouth")


@pytest.mark.parametrize("on", ["0", "1"])
def test_a_cap_of_90_deg_is_not_told_of_180(monkeypatch, on):
    monkeypatch.setenv(CT.HOLD, "1")
    monkeypatch.setenv("HOST2_CAP_WORDS", on)
    assert "From 180 deg" in CT.hold_words() and "From 180 deg" in CT.hold_words(450.0) and bool(CT.hold_words(90.0)) is (on == "0")
