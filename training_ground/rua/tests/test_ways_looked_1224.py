"""HOST2_WAYS_LOOKED: the other ways a refusal names, with the word of the way finder."""
import types

import pytest

from rua.skills import _ways_looked as WL


def _sess(no, body=True):
    asked = []

    def way_in(bs, hand, xyz, R, shape, open_m):
        asked.append((R, shape, open_m))
        return (R, shape) not in no
    ad = types.SimpleNamespace(way_in=way_in) if body else types.SimpleNamespace()
    return types.SimpleNamespace(ad=ad, bs=None), asked


def _out(sess):
    at = {"power": ((0, 0, 0), "down"), "pinch": ((0, 0, 0), "down")}
    r = {"power": [0.09, 0.12, 0.177], "pinch": [0.055]}
    WL.keep(sess, "fingers down", {"power": ((0, 0, 0), "front")}, {"power": [0.1], "pinch": []}, ["power", "pinch"])
    out = {"clear_open": r, "clear_words": ["power open 90 to 177 mm (value 0.02 to 1.00)", "pinch open 55 mm (value -0.13)"], "clear_ways": [["fingers down", ["power open 100 mm (value 0.13)"]]]}
    return WL.mark(sess, "right", out, at, r)


def test_only_the_one_without_a_way_is_marked(monkeypatch):
    monkeypatch.setenv("HOST2_WAYS_LOOKED", "1")
    s, asked = _sess({("down", "pinch"), ("front", "power")})
    o = _out(s)
    assert o["clear_words"][0].endswith("1.00)") and o["clear_words"][1].endswith("(value -0.13)" + WL.NOTE) and o["clear_ways"][0][1][0].endswith(WL.NOTE)
    assert asked[0] == ("down", "power", 0.12) and len(asked) == 5                 # once where there is a way, twice before "no way"


@pytest.mark.parametrize("v, body", [("0", True), ("1", False)])
def test_as_before(monkeypatch, v, body):
    monkeypatch.setenv("HOST2_WAYS_LOOKED", v)
    s, asked = _sess({("down", "pinch")}, body)
    assert WL.NOTE not in str(_out(s)) and not asked


def test_the_calls_own_words(monkeypatch):
    from rua.host2 import step_session as SS
    monkeypatch.setenv("HOST2_MOVE_OPEN", "1")
    monkeypatch.setattr(SS.TC, "MOVE_OPEN", True)
    s = SS._call_words("; there the hand stands clear in the shape power open 90 to 177 mm (value 0.02 to 1.00) or pinch open 55 mm (value -0.13)" + WL.NOTE)
    assert s.endswith("shape pinch, value -0.13 (55 mm open)" + WL.NOTE), s


def test_time_runs_out(monkeypatch):
    monkeypatch.setenv("HOST2_WAYS_LOOKED", "1")
    monkeypatch.setattr(WL, "MOST_S", -1.0)
    s, asked = _sess({("down", "pinch")})
    assert WL.NOTE not in str(_out(s)) and not asked
