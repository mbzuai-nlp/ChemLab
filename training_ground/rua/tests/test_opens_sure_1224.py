"""HOST2_OPENS_SURE (default 0): "however far open" is said only when the look that refuses a move says so too (rua/skills/_opens_sure.py, host2/session.py _opens_here)."""
import pathlib
import types

import pytest

from rua.skills import _opens_sure as OS

PLACES = {"pinch": ((0, 0, 0), "R"), "tip": ((0, 0, 0), "R")}


def body(room, inside=()):
    asked = []
    ad = types.SimpleNamespace(TRIED_MM={"pinch": (40, 55, 100), "tip": (50,)}, stands_so=lambda bs, h, xyz, R, s, o: asked.append((s, round(1e3 * o))) or {"room": (s, round(1e3 * o)) in room},
                               stand_look=lambda bs, h, s, o: types.SimpleNamespace(hand=lambda xyz, Rs: [(s, round(1e3 * o)) not in inside for _ in Rs]))
    return ad, asked


def test_what_the_first_look_missed_is_said(monkeypatch):
    monkeypatch.setenv(OS.ENV, "1")
    ad, asked = body({("pinch", 40), ("pinch", 55), ("tip", 50)})
    assert OS.look(ad, None, "right", PLACES, {"pinch": [], "tip": []}) == {"pinch": [0.04, 0.055], "tip": [0.05]} and len(asked) == 4
    assert OS.look(ad, None, "right", PLACES, {}) == {"pinch": [0.04, 0.055], "tip": [0.05]}                # the first look's posture was not found at all


def test_a_hand_that_is_itself_inside_something_has_no_room(monkeypatch):
    """close to its goal a move may go straight on until it touches: the refusing look alone called a tip 14 mm inside the bench free (k 33)"""
    monkeypatch.setenv(OS.ENV, "1")
    ad, asked = body({("tip", 50), ("pinch", 55)}, inside={("tip", 50)})
    assert OS.look(ad, None, "right", PLACES, {"pinch": [], "tip": []}) == {"pinch": [0.055], "tip": []} and ("tip", 50) not in asked


def test_nothing_is_nothing(monkeypatch):
    monkeypatch.setenv(OS.ENV, "1")
    ad, _ = body(set())
    r = {"pinch": [], "tip": []}
    assert OS.look(ad, None, "right", PLACES, r) is r


@pytest.mark.parametrize("on,r", [("0", {"pinch": [], "tip": []}), ("1", {"pinch": [0.1], "tip": []}), ("1", None)])
def test_it_is_not_asked_where_it_need_not(monkeypatch, on, r):
    monkeypatch.setenv(OS.ENV, on)
    ad, asked = body({("tip", 50)})
    assert OS.look(ad, None, "right", PLACES, r) is r and not asked


def test_a_body_without_the_look(monkeypatch):
    monkeypatch.setenv(OS.ENV, "1")
    r = {"pinch": []}
    assert OS.look(types.SimpleNamespace(TRIED_MM={}, stands_so=None, stand_look=None), None, "left", PLACES, r) is r


def test_the_refusal_asks_it():
    text = (pathlib.Path(OS.__file__).parents[1] / "host2" / "session.py").read_text()
    body_ = text[text.index("def _opens_here"):text.index("def _same_turn")]
    assert "if r is not None and not any(r.values()):" in body_ and "r = OS.look(self.ad, self.bs, hand," in body_ and body_.index("OS.look(") < body_.index('"clear_ways": self._clear_ways')
