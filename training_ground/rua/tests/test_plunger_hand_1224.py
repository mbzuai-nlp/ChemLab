"""HOST2_PLUNGER_HAND: a draw or release needs the hand on the pipette's handle; on the bare shaft no thumb reaches the plunger."""
import types

import pytest

from rua.host2 import scene as SC
from rua.skills.pipette import plunger as PL

SPEC = {"parts": {"tip_01": ("cyl", (0, 0, 0.0044), (0.0019, 0.00875)), "handle": ("box", (0, 0, 0.3375), (0.03, 0.026, 0.115))}}


def _room(monkeypatch, over_mm, lean=(0.0, 0.0, 1.0), holds="tool_p", verb="pipette", spec=SPEC, name="tool_p", by=("left", "right"), grips=None):
    monkeypatch.setattr(SC, "env_origin", lambda inner: (10.0, 0.0, 0.0))
    end = (0.5, 0.2, 1.0)
    g = tuple(10.0 * (i == 0) + end[i] + 1e-3 * over_mm * lean[i] + (0.004 if i == 1 else 0.0) for i in range(3))
    tu = types.SimpleNamespace(verb=verb, name=name, error=None, tool=types.SimpleNamespace(spec=spec), tool_now=lambda: ((0, 0, 0), end, lean, None))
    s = types.SimpleNamespace(inner=None, bs=None, ad=types.SimpleNamespace(hands=lambda bs: ["left", "right"], holding=lambda bs, h: holds if h in by else None, gripped=lambda bs, h: grips if h in by else None, grasp_w=lambda bs, h: g))
    return s, tu


@pytest.fixture(autouse=True)
def _on(monkeypatch):
    monkeypatch.setenv("HOST2_PLUNGER_HAND", "1")


def test_the_shaft_is_refused_and_the_answer_says_where_the_handle_begins(monkeypatch):
    s, tu = _room(monkeypatch, 190)
    r = PL.refusal(s, tu, {"hand": "left", "tool": "tool_p", "action": "draw"})
    assert r["status"] == "refused" and r["steps"] == 0 and r["reason"] == "HAND_NOT_ON_THE_HANDLE"
    assert r["message"] == "the left hand holds tool_p 190 mm above the tip's end, on its shaft; its handle, from where the thumb reaches the plunger, begins 280 mm above it: nothing was drawn"
    assert "nothing was let out" in PL.refusal(s, tu, {"hand": "left", "tool": "tool_p", "action": "release"})["message"]


@pytest.mark.parametrize("over_mm,no", [(237, True), (275, True), (279, False), (290, False), (323, False), (381, False)])
def test_from_the_handles_lower_end_on_it_is_as_before(monkeypatch, over_mm, no):
    s, tu = _room(monkeypatch, over_mm)
    assert (PL.refusal(s, tu, {"hand": "right", "tool": "tool_p", "action": "draw"}) is not None) is no


def test_along_a_leaning_pipette(monkeypatch):
    s, tu = _room(monkeypatch, 323, lean=(0.5, 0.0, 0.8660254))
    assert PL.refusal(s, tu, {"hand": "right", "tool": "tool_p", "action": "draw"}) is None


def test_what_is_not_its_matter_goes_on_as_before(monkeypatch):
    a = {"hand": "left", "tool": "tool_p", "action": "draw"}
    for kw in ({"holds": None}, {"holds": "bottle"}, {"verb": "scrape"}, {"spec": {"parts": {}}}, {"name": "other"}):
        assert PL.refusal(*_room(monkeypatch, 190, **kw), a) is None, kw
    monkeypatch.setenv("HOST2_PLUNGER_HAND", "0")
    assert PL.refusal(*_room(monkeypatch, 190), a) is None


def test_actuate_asks_it_before_the_thumb_moves(monkeypatch):
    """rua/host2/session.py: refused before the body's motion and before the lab's tool rule."""
    pytest.importorskip("torch")
    from rua.host2 import session as HS

    s, tu = _room(monkeypatch, 190)
    s.tooluse, s.ad.physics_dt = tu, 1 / 120
    s.ad.actuate_motion = tu.actuate = lambda *a: pytest.fail("the thumb was moved")
    assert HS.TwoHandSession._actuate2(s, {"hand": "left", "tool": "tool_p", "action": "draw"})["reason"] == "HAND_NOT_ON_THE_HANDLE"


def test_the_empty_hand_is_no_way_round_it(monkeypatch):
    """the lab counts a pipette in any hand; asked of the other hand a draw from the bare shaft was counted"""
    for over in (190, 323):
        r = PL.refusal(*_room(monkeypatch, over, by=("right",)), {"hand": "left", "tool": "tool_p", "action": "draw"})
        assert r["reason"] == "NOT_IN_THAT_HAND" and r["message"] == "tool_p is in the right hand, not in the left hand: nothing was drawn"


@pytest.mark.parametrize("over,no", [(190, True), (323, False)])
def test_a_tip_that_rests_on_the_glass_is_no_way_round_it(monkeypatch, over, no):
    """gripped, something else still carries it: the lab counts it as held"""
    r = PL.refusal(*_room(monkeypatch, over, holds=None, grips="tool_p", by=("right",)), {"hand": "right", "tool": "tool_p", "action": "draw"})
    assert (r is not None and r["reason"] == "HAND_NOT_ON_THE_HANDLE") is no
