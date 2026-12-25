"""HOST2_PLAY_FURNACE (rua/skills/_place_play.py furnace_on, _facts.py place): the look inside the play also at a furnace's slot, whose play the text had put to 0 when it was judged to 8 mm."""
import inspect

import pytest

from rua.skills import _facts as F, _place_play as PP


@pytest.mark.parametrize("play, furnace, want", [(None, None, False), ("1", None, False), ("1", "0", False), ("0", "1", False), (None, "1", False), ("1", "1", True)])
def test_only_with_both(monkeypatch, play, furnace, want):
    for k, v in (("HOST2_PLACE_PLAY", play), ("HOST2_PLAY_FURNACE", furnace)):
        monkeypatch.delenv(k, raising=False) if v is None else monkeypatch.setenv(k, v)
    assert PP.furnace_on() is want


def test_the_place_line_keeps_the_zero_without_it_and_for_the_stages_clip():
    s = inspect.getsource(F.place)
    assert "0.0 if (tg is not None and not _PP.furnace_on()) or _stage_clip_lines(cid, to) else open_side(" in s


def test_a_furnace_slots_play_is_one_the_look_takes():
    assert PP.LEAST_M <= 0.025 < PP.FROM_M and PP.LEAST_M <= 0.008                 # 25 mm now, 8 mm with the old number
    assert max(PP.PARTS) * 0.025 + 0.003 < 0.025                                   # a hand arrives up to 3 mm off: still inside


BEST = [(0.0052, 0, (0.0, 0.009), "a"), (0.0052, 0, (0.006, 0.006), "b"), (0.0052, 0, (0.009, 0.0), "c"), (0.0052, 0, (0.0, 0.013), "d"), (0.0052, 0, (0.0, 0.018), "e"), (0.0049, 30, (0.0, 0.009), "f"),
        (0.0049, 45, (0.0, 0.009), "g"), (0.0041, 45, (0.0, 0.018), "h")]


@pytest.mark.parametrize("val", [None, "0"])
def test_the_order_of_before_without_play_turns(monkeypatch, val):
    monkeypatch.setenv("HOST2_PLACE_PLAY", "1")
    monkeypatch.delenv("HOST2_PLAY_TURNS", raising=False) if val is None else monkeypatch.setenv("HOST2_PLAY_TURNS", val)
    assert [r[3] for r in PP.order(BEST)] == ["a", "b", "c", "d"]                  # four spots of one turn: 30 and 45, where the arm gets, were never asked


def test_each_turn_once_with_it(monkeypatch):
    monkeypatch.setenv("HOST2_PLACE_PLAY", "1")
    monkeypatch.setenv("HOST2_PLAY_TURNS", "1")
    assert [r[3] for r in PP.order(BEST)] == ["a", "f", "g"]
    many = [(0.005, t, (0.0, 0.009), t) for t in range(-90, 91, 15)]
    assert len(PP.order(many)) == PP.ASKED_TURNS and PP.order([]) == []
