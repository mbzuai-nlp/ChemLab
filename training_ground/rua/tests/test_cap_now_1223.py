"""HOST2_CAP_NOW: the [target] line of uncap and recap puts what the step asks of the cap before what the cap is now (15 of run3's first 34 failed uncaps: done() with the cap off and still in the hand)."""
import types

import pytest

from rua.skills import _now as NW
from rua.skills.recap import PACK as RECAP
from rua.skills.uncap import PACK as UNCAP

OFF = dict(kind="uncap", name="jar", on=False, turned=0.0, asked=450.0, closing=False, at=[0.5, 0.1, 1.1], hand="left", hands=[], seat_mm=80.0, to_seat=[0.0, 0.0, -0.08], tilt=0.0, seated=False,
           laid={"open_mm": 33.0, "wide_mm": 58.0, "on": ""}, of={"where": "hood_pad:P1", "tilt": 0.0, "how": "standing", "moved_mm": 0.0})


def test_the_words():
    a = "cap of jar: asked: off, set down, not on the mouth or the floor, both hands free of cap and container; now: "
    t = NW._t_cap(dict(OFF, asks=True))
    assert t.startswith(a + "off, in the left hand") and "; centred at [0.500, 0.100, 1.100]" in t, t
    assert "asked:" not in NW._t_cap(OFF)                                                       # a host without the switch
    assert NW._t_cap(dict(OFF, asks=True, hand=None, laid=None, how="lying", lies_on="on hood_pad:P2")).startswith(a + "off, lies on hood_pad:P2; centred")
    assert NW._t_cap(dict(OFF, asks=True, on=True, turned=449.6)).startswith(a + "on, turned 449.6 of 450 deg open, in the left hand's grip")


def test_the_same_words_for_the_way_back():
    a, d = "cap of jar: asked: on (450 of 450 deg closed), both hands free of cap and container; now: ", dict(OFF, asks=True, closing=True, turned=350.0, seated=True)
    assert NW._t_cap(d).startswith(a + "on the thread") and "turned 350 of 450 deg closed, in the left hand's grip" in NW._t_cap(d)
    assert NW._t_cap(dict(d, on=True, turned=450.0)).startswith(a + "on, in the left hand's grip") and NW._t_cap(dict(d, on=True, turned=450.0, hand=None)).startswith(a + "on; centred")


def _host(monkeypatch, v):
    from rua.skills import _facts as F

    monkeypatch.setattr(NW, "CAP_NOW", v)
    monkeypatch.setattr(F, "item", lambda s, c: {"n": "Jar", "cap": {"c": [0, 0, 0], "p": [0, 0, 0], "axis": [0, 0, 1], "r": 0.029}, "axis": [0, 0, 1]})
    monkeypatch.setattr(F, "at", lambda s, p: list(p))
    monkeypatch.setattr(F, "holder", lambda s, n: "left")
    monkeypatch.setattr(NW, "_thing", lambda s, c: {"tilt": 0.0, "how": "standing", "where": "hood_pad:P1", "moved_mm": 0.0})
    return types.SimpleNamespace(ctx={"container": "jar"}, step={"verb_class": "uncap"})


@pytest.mark.parametrize("code", ["CAP_ON", "OK", "KNOCKED", None])
def test_nothing_of_the_judge(monkeypatch, code):
    """the line is the same whatever the judge would say now, and names none of its codes"""
    sess = _host(monkeypatch, True)
    lines = [NW._t_cap(NW._cap(sess, {"cap_on": True, "code": c}, {"need_deg": 450.0, "twist_deg": 10.0})) for c in (code, "CAP_IN_HAND")]
    assert lines[0] == lines[1] and lines[0].count("asked: ") == 1
    assert not any(c in lines[0] for c in set(UNCAP.codes) | set(RECAP.codes) | {"not done", "as done"})


def test_the_host_decides(monkeypatch):
    assert "asks" not in NW._cap(_host(monkeypatch, False), {"cap_on": True, "code": "CAP_ON"}, {"need_deg": 450.0, "twist_deg": 10.0})


def test_only_the_judges_own_codes():
    """the line names the code the rule text names"""
    assert {"CAP_ON", "CAP_IN_HAND", "CAP_ON_MOUTH", "CAP_DROPPED", "TIPPED", "CONTAINER_MOVED"} <= set(UNCAP.codes) and {"CAP_OFF", "STILL_HELD"} <= set(RECAP.codes)
