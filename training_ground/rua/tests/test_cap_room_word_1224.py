"""the line on the room round a loose cap says 'open' where it means open (156 recaps of run6: 'at every opening from all the way down to closed on the cap'), and claims the openings it looked at."""
from types import SimpleNamespace as NS

import pytest

from rua.skills import _cap_room as C

W = {"left": {(0, 15, 0): ["tip", "nip"]}, "right": {}}


def test_the_words():
    s = C.text(W, {})
    assert "a hand has room at every opening looked at, from all the way open to closed on the cap, its arm too, when it is turned so: left hand ypr [0, 15, 0] (tip and nip); right hand in none of the turns looked at" in s
    assert "all the way down" not in s


def test_what_is_looked_at_goes_from_just_wider_than_the_cap_to_all_the_way_open():
    body = NS(low_table=lambda: {"tip": {"opens_mm": 51.0}, "power": {"opens_mm": 126.0}})
    assert C.openings_of(body, "tip", 0.020) == pytest.approx([0.028, 0.051])                                    # a narrow shape: no half way, so the text does not name one
    o = C.openings_of(body, "power", 0.020)
    assert len(o) == 3 and [o[0], o[-1]] == pytest.approx([0.028, 0.126])
