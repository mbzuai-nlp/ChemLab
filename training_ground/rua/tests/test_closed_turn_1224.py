"""HOST2_CLOSED_TURN: no "the cap itself turned 0 deg of it" in the turn that closes the cap."""
import pytest

from rua.host2 import step_session as SS

A = {"control": "turn", "hand": "right", "axis": [0, 0, 1], "center": [0.5, 0.1, 1.0], "angle_deg": -90}


def _say(n, need=450, t=-90.0, c=0.0, b=0.0):
    return SS._where_it_went(dict(A, angle_deg=t), {"cap_count_deg": n, "cap_needed_deg": need, "turned_deg": t, "cap_itself_turned_deg": c, "cap_container_turned_deg": b})


def test_the_closing_turn(monkeypatch):
    monkeypatch.setenv("HOST2_CLOSED_TURN", "0")
    assert "the cap itself turned 0 deg of it" in _say(450)
    monkeypatch.setenv("HOST2_CLOSED_TURN", "1")
    assert _say(450) == "" and "the container turned 40 deg along" in _say(450, b=-40.0)


@pytest.mark.parametrize("n, t", [(200, -90.0), (450, 90.0)])
def test_every_other_turn_says_it(monkeypatch, n, t):
    monkeypatch.setenv("HOST2_CLOSED_TURN", "1")
    assert "the cap itself turned 0 deg of it" in _say(n, t=t)
