"""HOST2_NEAR_SAID: the loose things within 30 mm of a hand, or of what it holds, in that hand's state line."""
import sys
from types import SimpleNamespace as NS

import numpy as np

from rua.host2 import near_it as NI, step_session as SS
from rua.skills import _terms as TM

ROWS = [(0.0061, "held tool_pipette10", "vial_2ml_4"), (0.0012, "right_hand_index_1_link", "tube_1"), (0.022, "right_wrist_roll_link", "vial_2ml_3"), (0.028, "right_hand_palm_link", "beaker_1")]


def _sess(monkeypatch, rows):
    monkeypatch.setattr(TM, "body_of", lambda _s: "unitree_g1d_dex3")
    from rua.bodies.unitree_g1d_dex3 import near_it as B
    monkeypatch.setattr(B, "things", lambda _bs, _h, within: sorted(rows))
    return NS(bs=None)


def test_words(monkeypatch):
    monkeypatch.setenv("HOST2_TOLD_PLAIN", "1")
    s = _sess(monkeypatch, ROWS)
    monkeypatch.setenv("HOST2_NEAR_SAID", "0")
    assert NI.of(s, "right", {"holding": "tool_pipette10"}) == ""
    monkeypatch.setenv("HOST2_NEAR_SAID", "1")
    assert NI.of(s, "right", {"holding": "tool_pipette10"}) == ", within 30 mm of the hand or of what it holds: tube_1 (touching or nearly so: the end of its index finger), vial_2ml_4 (about 6 mm from tool_pipette10) and 2 more"
    # what it holds or has between its digits is no neighbour, nor that thing's cap or vessel
    assert "tube_1" not in NI.of(s, "right", {"at_grip": "tube_1"}) and "its palm" in NI.of(_sess(monkeypatch, ROWS[3:]), "right", {}) and "its wrist" in NI.of(_sess(monkeypatch, ROWS[2:3]), "right", {})
    assert NI.of(_sess(monkeypatch, [(0.01, "right_hand_palm_link", "vial_1_cap")]), "right", {"holding": "vial_1"}) == ""
    assert NI.of(_sess(monkeypatch, []), "right", {}) == "" and NI.of(_sess(monkeypatch, ROWS[:1]), "right", {}).startswith(", within 30 mm of the hand: ")


def test_a_body_that_does_not_say(monkeypatch):
    monkeypatch.setenv("HOST2_NEAR_SAID", "1")
    monkeypatch.setattr(TM, "body_of", lambda _s: "no_such_body")
    assert NI.of(NS(bs=None), "right", {}) == ""


def test_the_state_line(monkeypatch):
    v = {"xyz": [0.5, 0.0, 1.0], "opening_m": 0.05, "holding": "tool_pipette10"}
    was = SS.state_line({"hands": {"right": dict(v)}})
    got = SS.state_line({"hands": {"right": dict(v, near_said=", within 30 mm of it: vial_2ml_4 (6 mm from tool_pipette10)")}})
    assert "within 30" not in was and "holding tool_pipette10, within 30 mm of it: vial_2ml_4 (6 mm from tool_pipette10)" in got


def test_the_bodys_reading(monkeypatch):
    """rows: this hand's links and what it holds, not the other hand's; one row a thing, its nearest; fixed things and own parts left out"""
    from rua.bodies.unitree_g1d_dex3 import around as AW, near_it as B, turn_room as TR
    links = ["right_hand_palm_link", "right_hand_index_1_link", "left_hand_palm_link", "held pip"]
    D = np.array([[0.02, 0.009, 0.03, 0.001], [0.012, 0.03, 0.03, 0.03], [0.0, 0.0, 0.0, 0.0], [0.004, 0.03, 0.03, 0.03]])
    sc = NS(links=links, on=links[:3] + ["right_hand_palm_link"], loose=np.array([True, True, True, False]), own=np.zeros(4, bool), pairs=lambda X, far: np.minimum(np.where(D >= 0.03, 9.0, D), far)[None].astype(np.float32))
    f = NS(b={"palms": {"right": ("right_hand_palm_link",)}}, picture=lambda *a, **k: (None, sc), thing=lambda _s, p: ["vial_1", "vial_1", "tube_1", "bench"][p])
    monkeypatch.setattr(AW, "on", lambda: True)
    monkeypatch.setattr(AW, "finder", lambda _s: f)
    monkeypatch.setattr(TR, "_hold", lambda _s: {})
    ses = NS(torso=[], arm={"right": ["j"]}, qdict=lambda: {"j": 0.0}, root_R=None, root_p=None)
    assert [(round(m, 4), l, n) for m, l, n in B.things(ses, "right")] == [(0.004, "held pip", "vial_1")]
