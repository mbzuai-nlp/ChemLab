"""HOST2_START_OPENING: a share of a training's tries begins with the empty hands in another opening than wide open; and what the first message says of two hands that are open differently."""
import re
from types import SimpleNamespace as NS

import pytest

from rua.host2 import first_text as FT
from rua.host2.bodies import HandBody
from rua.host2.labtask import assist, heldstart, openstart as OS_

G1 = {"pinch": (40, 55, 75, 100, 126), "power": (60, 90, 120, 150, 177), "tip": (50,), "nip": (46,)}
H2 = {"pinch": (40, 60, 90, 125, 164), "power": (60, 90, 120, 155, 195), "tripod": (60, 90, 125, 167), "tip": (40, 90, 164), "nip": (25, 49)}


@pytest.mark.parametrize("tried,most", [(G1, 177), (H2, 195)])
def test_every_opening_but_the_widest_and_the_value_that_asks_for_it(tried, most):
    m = OS_.menu(tried)
    assert len(m) == 9 and {s for s, _mm, _v in m} == {"power", "pinch"} and all(mm < most for _s, mm, _v in m)
    assert all(abs((v + 1.0) / 2.0 * max(tried[s]) - mm) < 0.2 and -1.0 < v <= 1.0 for s, mm, v in m)


def test_drawn_by_the_key_alone_and_as_often_as_asked():
    a = [OS_.draw(f"7|t|{k}|1", ["left", "right"], G1, 0.5) for k in range(2000)]
    assert a == [OS_.draw(f"7|t|{k}|1", ["left", "right"], G1, 0.5) for k in range(2000)]
    n = [d for d in a if d]
    assert 900 < len(n) < 1100 and all(set(d) == {"left", "right"} for d in n)
    seen = {(d[h][0], d[h][1]) for d in n for h in d}
    assert seen == {(s, mm) for s, mm, _v in OS_.menu(G1)}
    assert 0.45 < sum(d["left"][0] == "pinch" for d in n) / len(n) < 0.55
    assert sum(d["left"] != d["right"] for d in n) > 0.8 * len(n)                 # each hand its own
    assert not any(OS_.draw(f"7|t|{k}|1", ["left"], G1, 0.0) for k in range(200)) and all(OS_.draw(f"7|t|{k}|1", ["left"], G1, 1.0) for k in range(200))
    assert OS_.draw("x", [], G1, 1.0) == {} and OS_.draw("x", ["left"], {}, 1.0) == {}


@pytest.mark.parametrize("v,p", [(None, 0.0), ("", 0.0), ("0", 0.0), ("0.4", 0.4), ("1", 1.0), ("7", 1.0), ("-1", 0.0), ("x", 0.0)])
def test_the_share(monkeypatch, v, p):
    monkeypatch.delenv(OS_.ENV, raising=False)
    if v is not None:
        monkeypatch.setenv(OS_.ENV, v)
    assert OS_.share() == p


class Was:
    n = 0

    def __init__(self, port, sess, thread=None):
        self.snap = {}

    def back(self):
        Was.n += 1


def begin(monkeypatch, cls="pick", holds=None, status="reached", moved=(), share="1"):
    monkeypatch.setenv(OS_.ENV, share)
    monkeypatch.setattr(heldstart, "Before", Was)
    monkeypatch.setattr(assist, "disturbed", lambda port, snap, held=(): list(moved))
    Was.n, got, read = 0, [], []
    ad = NS(hands=lambda bs: ("left", "right"), holding=lambda bs, h: "vial" if h == holds else None, gripped=lambda bs, h: None, TRIED_MM=G1, validate_action=lambda a: a)
    sess = NS(_act_main=lambda a: got.append(a) or {"status": status}, _reward_at=read.append)
    r = OS_.begin(NS(SC=NS(STATE={"adapter": ad}), body=(None,)), {"verb_class": cls}, sess, "7|t|3|1")
    return r, got, read


def test_each_empty_hand_by_its_own_control_and_the_signal_read_again(monkeypatch):
    r, got, read = begin(monkeypatch)
    assert [a["hand"] for a in got] == ["left", "right"] and all(a["control"] == "hand" and a["shape"] in ("power", "pinch") for a in got)
    assert re.fullmatch(r"(power|pinch) \d+ mm", r["left"]) and read == ["start"] and Was.n == 0


def test_a_hand_that_has_something_is_left(monkeypatch):
    r, got, _ = begin(monkeypatch, holds="left")
    assert [a["hand"] for a in got] == ["right"] and "left" not in r


@pytest.mark.parametrize("kw", [{"status": "stopped"}, {"moved": ["vial_3"]}])
def test_put_back_when_something_was_met(monkeypatch, kw):
    r, _g, read = begin(monkeypatch, **kw)
    assert "why_not" in r and Was.n == 1 and read == []


@pytest.mark.parametrize("cls", ["place", "pour", "press", "pipette", "base"])
def test_not_in_other_classes(monkeypatch, cls):
    assert begin(monkeypatch, cls=cls)[:2] == (None, [])


def test_off(monkeypatch):
    assert begin(monkeypatch, share="0")[:2] == (None, [])


def test_the_openings_are_those_the_body_looks_at():
    from rua.host2 import bodies
    t = [c.TRIED_MM for c in vars(bodies).values() if isinstance(c, type) and issubclass(c, HandBody) and getattr(c, "TRIED_MM", None)]
    assert len(t) >= 2 and all(set(OS_.SHAPES) <= set(x) for x in t)


L = ["- With its grip point at [0.500, 0.100, 1.000] a hand touches nothing else there when it is turned so: fingers forward, palm down (left or right hand): pinch open 55 to 100 mm (value -0.13 to 0.59); "
     "fingers left, palm forward (right hand): power open 120 to 177 mm (value 0.36 to 1.00). Turned so it does touch something: palm up (tried: pinch 40 to 126 mm, power 60 to 177 mm)."]


def hands(a, b):
    return {h: {"shape": s, "opening_mm": mm, "holding": None} for h, (s, mm) in (("left", a), ("right", b))}


def said(h):
    return FT._clear(list(L), h)[0].split(": shape", 1)[1]


def test_two_hands_open_differently(monkeypatch):
    monkeypatch.setenv("HOST2_START_OPENING", "0.5")
    t = said(hands(("pinch", 75.0), ("power", 120.0)))
    assert "As open as the left hand is now (pinch, 75 mm) it stands clear only with fingers forward, palm down." in t
    assert "As open as the right hand is now (power, 120 mm) it stands clear only with fingers left, palm forward." in t
    t = said(hands(("pinch", 40.0), ("open", 177.0)))
    assert "As open as the left hand is now (pinch, 40 mm) it stands clear in none of these ways." in t and "(power, 177 mm) it stands clear only with fingers left, palm forward." in t
    assert said(hands(("power", 75.0), ("power", 177.0))).count("in none of these ways") == 1       # 75 mm of pinch is not 75 mm of power


def test_alike_but_not_wide_open_or_one_hand_alone(monkeypatch):
    """75 mm of pinch in both hands is not looked up among the openings of power."""
    monkeypatch.setenv("HOST2_START_OPENING", "0.5")
    t = said(hands(("power", 75.0), ("power", 75.0)))
    assert t.count("in none of these ways") == 2 and "both hands" not in t
    one = hands(("pinch", 75.0), ("pinch", 12.0))
    one["right"]["holding"] = "vial"
    t = said(one)
    assert t.count("As open as") == 1 and "the left hand is now (pinch, 75 mm) it stands clear only with fingers forward, palm down." in t


def test_off_or_alike_the_line_is_as_it_was(monkeypatch):
    two = hands(("pinch", 75.0), ("power", 120.0))
    monkeypatch.setenv("HOST2_START_OPENING", "0")
    a = said(two)
    monkeypatch.delenv("HOST2_START_OPENING")
    assert "As open as" not in a and said(two) == a
    b = said(hands(("open", 177.0), ("open", 177.0)))
    monkeypatch.setenv("HOST2_START_OPENING", "0.5")
    assert said(hands(("open", 177.0), ("open", 177.0))) == b and "As open as both hands are now (177 mm)" in b


def test_the_hands_shape_is_read_from_the_state_line():
    H = FT.hands_of("[state] left hand [0.273, 0.197, 1.150], fingers forward, palm right (ypr [0, 0, -90]), shape pinch, opening 75 mm, holding nothing")
    assert H["left"]["shape"] == "pinch" and H["left"]["opening_mm"] == 75.0 and H["left"]["holding"] is None
