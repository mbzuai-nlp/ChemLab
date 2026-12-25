"""HOST2_LETS_GO_SAID: the first message says in which shape the hand lets a cap go gently between two grips of a turn, as rua/host2/lets_go.py does it (wording: an earlier check)."""
import types

import pytest

from rua.bodies.unitree_g1d_dex3 import closing as C
from rua.host2 import lets_go as LG
from rua.skills import _levels as L

VIAL = dict(lo=1.012, hi=1.0225, wide=0.0205, rim=1.012, on=True, level=lambda _d: 0.947)
SAID = (" Between the grips of a turn with regrip a hand in nip takes its press off the cap, opens and waits until the cap has stopped rocking (1.5 s at most) before it swings back;"
        " in the other shapes it opens and swings back without that wait.")


@pytest.fixture(autouse=True)
def env(monkeypatch):
    for n in ("HOST2_CAP_APART", "HOST2_CAP_LOW_END", "HOST2_CAP_LEVEL", "HOST2_CAP_LOW_TOLD", "HOST2_TURN_LETS_GO", "HOST2_LETS_GO_SAID"):
        monkeypatch.setenv(n, "1")


def _line(k=VIAL):
    rows, none = L.ways(C, k)
    return L.line_text("the cap", k, rows, none, C=C)


def test_the_shapes_told_are_the_shapes_the_hand_does_it_in():
    for s in ("nip", "tip", "pinch", "power"):
        assert LG.on(s, "vial_cap") is (s in C.LETS_GO_SHAPES)
    assert not LG.on("nip", "vial") and LG.WAIT_S == 1.5


def test_the_line_says_it_once(monkeypatch):
    new = _line()
    assert new.count(SAID) == 1
    monkeypatch.setenv("HOST2_LETS_GO_SAID", "0")
    assert _line() == new.replace(SAID, "")


def test_not_without_the_letting_go_itself(monkeypatch):
    monkeypatch.setenv("HOST2_TURN_LETS_GO", "0")
    assert "swings back" not in _line()


@pytest.mark.parametrize("k", [dict(VIAL, rim=None), dict(VIAL, on=False), dict(VIAL, lid=True)])
def test_said_only_of_a_cap_on_its_thread_on_a_vessel_as_wide(k):
    assert "swings back" not in _line(k)


def test_a_line_with_one_kind_of_shape_says_nothing():
    for got in ([("nip", 1.021, 1.024)], [("tip", 1.025, 1.027)]):
        assert L.lets_go_words(C, VIAL, [("fingers forward, palm down with pitch_deg 15", got)]) == ""


def test_a_body_that_does_not_do_it_says_nothing():
    rows, _none = L.ways(C, VIAL)
    assert L.lets_go_words(C, VIAL, rows) == SAID and L.lets_go_words(types.SimpleNamespace(), VIAL, rows) == ""
    from rua.bodies.unitree_h2plus import closing as H
    assert not hasattr(H, "LETS_GO_SHAPES")
