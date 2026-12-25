"""HOST2_SURFACE_ENDS (rua/skills/_surface_ends.py): where the surface under a container ends, in an uncap's first message."""
import inspect

from rua.skills import _facts as F
from rua.skills import _surface_ends as SE


def tables(*rows, floor=True):
    """level() over boxes (x0, x1, y0, y1, top, name)."""
    def level(x, y, z0):
        out = [(t, n) for a, b, c, d, t, n in rows if a <= x <= b and c <= y <= d and t <= z0] + ([(0.0, "floor")] if floor else [])
        return out
    return level


W = (0.33, 1.03, -1.59, 0.21, 0.900, "the room")
NEXT = (0.33, 1.03, 0.41, 2.21, 0.900, "the room")


def test_the_weighing_table_of_lab_2_ends_beside_the_acid_bottle():
    rows = SE.ends(tables(W, NEXT), 0.845, 0.045, 0.900, 0.043)
    assert [(w, round(e, 2), None if b is None else round(b, 2)) for w, _a, e, b, _u in rows] == [("to the left", 0.21, 0.41), ("behind it", 1.03, None)]
    s = SE.say("acid_2pct_bench", 0.9, rows)
    assert s == ("The surface acid_2pct_bench stands on (z 0.900) ends to the left at y 0.21 (under it the floor, as far as y 0.41); behind it at x 1.03 (under it the floor).")


def test_the_front_edge_alone_is_no_line():
    rows = SE.ends(tables((0.5, 3.0, -2.0, 2.0, 0.900, "the room")), 0.70, 0.0, 0.900, 0.04)
    assert [r[0] for r in rows] == ["toward the robot"] and SE.say("a", 0.9, rows) is None
    assert SE.say("a", 0.9, []) is None


def test_a_pad_a_seam_and_a_bottle_are_no_end():
    wide = (-1.0, 3.0, -2.0, 2.0, 0.900, "the room")
    pad = (0.6, 0.8, -0.1, 0.1, 0.905, "pad")
    assert SE.ends(tables(wide, pad), 0.70, 0.0, 0.905, 0.04) == []                                        # from the pad down to the bench: 5 mm
    left, right = (-1.0, 3.0, 0.105, 2.0, 0.900, "the room"), (-1.0, 3.0, -2.0, 0.095, 0.900, "the room")
    assert SE.ends(tables(left, right), 0.70, 0.0, 0.900, 0.04) == []                                      # 10 mm between two tops
    bottle = (0.6, 0.8, 0.05, 0.12, 0.920, "bottle")                                                       # a ray that starts in it: the lab reports its start
    assert SE.ends(tables(wide, bottle), 0.70, 0.0, 0.900, 0.04) == []


def test_a_lower_shelf_is_named_with_its_height():
    hi, lo = (0.2, 3.0, -2.0, 0.15, 1.060, "x"), (0.2, 3.0, 0.15, 2.0, 0.900, "the room")
    s = SE.say("t", 1.06, SE.ends(tables(hi, lo), 0.70, 0.0, 1.060, 0.02))
    assert s == "The surface t stands on (z 1.060) ends to the left at y 0.15 (under it z 0.900, the room)." or "y 0.16" in s


def test_off_by_default_and_silent_when_held_or_leaning(monkeypatch):
    monkeypatch.delenv(SE.SWITCH, raising=False)
    assert SE.line(None, "a", {}) is None
    monkeypatch.setenv(SE.SWITCH, "1")
    assert SE.line(None, "a", {"held": "left"}) is None and SE.line(None, "a", {"held": None, "tilt": 80.0}) is None
    monkeypatch.setattr(F, "at", lambda sess, p: [0.845, 0.045, 0.9]); monkeypatch.setattr(SE, "_level", lambda sess: tables(W, NEXT))
    assert "ends to the left at y 0.21" in SE.line(None, "a", {"held": None, "tilt": 0.4, "base": 0, "r": 0.043})


def test_it_is_a_line_of_the_uncap_only():
    s = inspect.getsource(F.cap)
    i, j = s.index('if cls == "uncap":\n        safe(L, CR.at_cap'), s.index("_wall as WL")
    assert "SE.line, sess, cid, d" in s[i:j]
