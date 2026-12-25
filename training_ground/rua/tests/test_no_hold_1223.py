"""HOST2_LOST_LYING: a pick whose thing lies flat and is too thin for this hand has lost it for good."""
from types import SimpleNamespace as NS

import pytest

from rua.bodies.unitree_g1d_dex3 import closing as C
from rua.skills import _facts as F, _no_hold as NH
from rua.tests.test_reward6_1223 import FELL, said, session

FLAT = {"now": {"kind": "pick", "name": "rod_1", "how": "lying", "tilt": 90.0, "hand": None, "held": False, "no_hold": 7.0}, "events": FELL}


def test_the_thinnest_thing_comes_from_the_hands_own_shape():
    assert NH.thinnest(C) == 8 and NH.thinnest(NS) is None


def now(monkeypatch, r, air=0.0, tilt=90.0, how="lying", h=0.18, cap=None, **kw):
    monkeypatch.setattr(F, "item", lambda sess, n: {"n": n, "r": r, "h": h, "cap": cap})
    monkeypatch.setattr(F, "closing", lambda sess: C)
    d = dict({"kind": "pick", "name": "x_1", "how": how, "tilt": tilt, "hand": None, "held": False}, **kw)
    NH.add(None, d, room=lambda sess, it: air)
    return d.get("no_hold")


def test_which_lying_things_no_hand_takes(monkeypatch):
    assert now(monkeypatch, 0.0025) == 5.0 and now(monkeypatch, 0.0025, cap={"on": True, "r": 0.0035}) == 7.0
    assert now(monkeypatch, 0.004) is None and now(monkeypatch, 0.006, h=0.032) is None                          # 8 mm, a 2 mL vial: a hand closes on it
    assert now(monkeypatch, 0.0025, air=0.006) is None                                                           # over an edge a fingertip gets round it
    assert now(monkeypatch, 0.0025, tilt=96.0) is None and now(monkeypatch, 0.0025, how="up", tilt=90.0) is None
    assert now(monkeypatch, 0.0025, hand="left") is None and now(monkeypatch, 0.0025, held=True) is None and now(monkeypatch, 0.0025, kind="place") is None
    assert now(monkeypatch, 0.002, h=0.01) is None                                                               # not a rod
    monkeypatch.setattr(NH, "thinnest", lambda C: None)
    assert now(monkeypatch, 0.0025) is None                                                                      # a body that does not say


def test_three_more_turns_and_the_words(monkeypatch):
    monkeypatch.setenv(NH.ENV, "1")
    s, rec = session(monkeypatch, "3,6", "pick", [{}, FLAT])
    assert rec["turns"] == 4 and rec["end"] == "turns_used"
    assert "[turns] rod_1 lies flat, 7 mm thick: thumb and finger meet on its sides at no height there: turn 4 is now the last one of this step" in said(s)[0]
    assert "fallen to the floor or spilled or lies flat where it is too thin for thumb and finger to meet on its sides" in s.system()
    held = {"now": dict(FLAT["now"], hand="left", no_hold=None), "events": FELL}
    s, rec = session(monkeypatch, "3,6", "pick", [{}, FLAT, held])
    assert rec["turns"] == 12 and "[turns] a hand has it again: turn 12" in said(s)[1]
    s, rec = session(monkeypatch, "3,6", "pick", [{}, FLAT, {"now": dict(FLAT["now"], tilt=97.0, no_hold=None), "events": FELL}])
    assert rec["turns"] == 12 and "[turns] rod_1 does not lie so any more: turn 12" in said(s)[1]
    s, rec = session(monkeypatch, "3,6", "pick", [FLAT, FLAT])                                                   # it lay so before the first turn: not the model's doing
    assert rec["turns"] == 12
    for cls in ("place", "pour"):
        assert NH.lost(cls, FLAT) == "" and NH.rule(cls) == ""


@pytest.mark.parametrize("on", ["0", None])
def test_off_nothing_changes(monkeypatch, on):
    monkeypatch.delenv(NH.ENV, raising=False) if on is None else monkeypatch.setenv(NH.ENV, on)
    s, rec = session(monkeypatch, "3,6", "pick", [{}, FLAT])
    assert rec["turns"] == 12 and "lies flat" not in s.system() + "".join(said(s))
    assert "fallen to the floor or spilled, or another container has fallen over, the step ends" in s.system()
