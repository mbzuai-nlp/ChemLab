"""HOST2_WAY_CLEAR on the way back into the stand (lab 2 k 195): delivered over the balance's frame, then the line named the stand straight away, through that frame, 6 of 6 moves stopped."""
from types import SimpleNamespace as NS

import pytest

from rua.skills import _facts as F, _now as N, _tool_words as TW

G, TIP = [0.714, 0.229, 1.435], [0.697, 0.231, 1.108]                    # 22:01: the tip in the tube on the pan
FRONT, PLACE = [0.714, -0.303, 1.287], [0.744, -0.251, 1.287]
TU = NS(name="tool_pipette10_bench", tool=None)


THINGS = {"mt_xpr204e": (0.18, 0.02), "tool_pipette_bench": (-0.12, -0.16)}      # y of its two sides on the straight way from the tube (0.229) to the stand (-0.303)


@pytest.fixture
def home(monkeypatch):
    monkeypatch.setenv("HOST2_WAY_OUT", "1")
    monkeypatch.setenv("HOST2_WAY_CLEAR", "1")
    seen = {"g": G, "top": {"mt_xpr204e": 1.553, "tool_pipette_bench": 1.70}, "asked": [], "room": lambda p: ""}

    def between(s, name, a, b, off, up, skip=(), only=None):
        seen["asked"].append((name, skip, round(a[2], 3), only))
        hit = []
        for n, ys in THINGS.items():
            f = [(y - a[1]) / (b[1] - a[1]) for y in ys]
            if (only or n) == n and a[2] + up < seen["top"].get(n, 0.0) and 0.0 < min(f) < 1.0:
                hit.append((min(f), n))
        return (min(hit)[1], min(hit)[0]) if hit else None
    monkeypatch.setattr(TW, "_into_the_stand", lambda sess, tu, h, n, tip, work, up: n.update(hand_at=PLACE, hand_ypr=None, lift_mm=8.0, before_mm=seen.get("before"), ways={"inside": None, "short": None, "front": seen.get("front", (60, FRONT))}))
    monkeypatch.setattr(F, "model_xyz", lambda sess, h: seen["g"])
    monkeypatch.setattr(TW, "between", between)
    monkeypatch.setattr(TW, "no_room", lambda sess, H, name, p, ypr, sure: seen["room"](p))

    def go(still=None, g=G):
        seen["g"], n = g, {}
        if still:
            n["still"] = {"in": "qtube50_2", "down_mm": 8.2, "hand_at": still}
        TW.into_the_stand(NS(bs=NS(_finder=NS(goal_only=False)), reward_mem={}, inner=None), TU, "left", n, TIP, None, None)
        return n, seen
    return go, seen


def test_out_of_the_vessel_the_height_is_the_clear_one_and_the_place_is_past_that_thing(home):
    go, seen = home
    n, _ = go(still=[0.714, 0.229, 1.453])
    assert n["home"] == {"thing": "mt_xpr204e", "past": [0.714, pytest.approx(-0.06), 1.557], "out": None}         # its near side at 0.02, 80 mm past it; the higher pipette beyond is not asked
    assert n["still"]["hand_at"] == [0.714, 0.229, 1.557] and n["still"]["above_mm"] == pytest.approx(114.0)
    assert seen["asked"][0] == ("tool_pipette10_bench", ("home", "qtube50_2"), 1.287, None) and {x[3] for x in seen["asked"][1:]} == {"mt_xpr204e"}
    w = TW.way_in_words(n, "left")
    assert "turned as now: [0.714, -0.060, 1.557] level with that, past mt_xpr204e (lower, it stands in the way); [0.714, -0.303, 1.287] before its opening, 60 mm out" in w
    assert "114 mm above that rim, straight up" in N._t_still({"hand": "left", "end": "the tip's end"}, n)


def test_out_already_straight_up_is_named_once_and_then_the_level_way(home):
    go, _seen = home
    n, _ = go(g=[0.714, 0.229, 1.453])
    assert n["home"]["out"] == [0.714, 0.229, 1.557] and "[0.714, 0.229, 1.557] straight up; [0.714, -0.060, 1.557] level with that" in TW.way_in_words(n, "left")
    n, _ = go(g=[0.714, 0.229, 1.564])                                                                 # it is that high now: level from here
    assert n["home"]["out"] is None and n["home"]["past"][2] == 1.564


def test_past_it_nothing_more_is_said(home):
    go, seen = home
    seen["top"]["tool_pipette_bench"] = 0.0
    n, _ = go(g=[0.714, -0.060, 1.557])
    assert "home" not in n


def test_a_place_that_the_arm_does_not_reach_is_never_named(home):
    go, seen = home
    seen["room"] = lambda p: "out of the arm's reach" if p[1] > -0.09 else ""
    assert go(still=[0.714, 0.229, 1.453])[0]["home"]["past"][1] == pytest.approx(-0.10)
    seen["room"] = lambda p: "out of the arm's reach"
    n, _ = go(still=[0.714, 0.229, 1.453])
    assert "home" not in n and n["still"]["hand_at"][2] == 1.453 and "level with that" not in TW.way_in_words(n, "left")


@pytest.mark.parametrize("what", [{"top": {}}, {"before": 60}, {"front": None}, {"top": {"mt_xpr204e": 9.0}}])
def test_nothing_between_or_there_already_or_no_height_the_line_is_as_before(home, what):
    go, seen = home
    seen.update(what)
    n, _ = go(still=[0.714, 0.229, 1.453])
    assert "home" not in n and n["still"]["hand_at"][2] == 1.453 and "level with that" not in TW.way_in_words(n, "left")


def test_a_fault_of_it_ends_no_turn(home, monkeypatch):
    go, _seen = home
    monkeypatch.setattr(TW, "between", lambda *a, **k: 1 / 0)
    assert "home" not in go(still=[0.714, 0.229, 1.453])[0]


def test_off_nothing_is_asked(home, monkeypatch):
    go, seen = home
    monkeypatch.setenv("HOST2_WAY_CLEAR", "0")
    n, _ = go(still=[0.714, 0.229, 1.453])
    assert "home" not in n and not seen["asked"]


@pytest.mark.parametrize("value,z", [("1", 1.557), ("2", 1.507)])
def test_straight_up_only_as_high_as_the_hand_has_room(home, monkeypatch, value, z):
    """(ester 234, 10 mL under the hood's sash, right hand): "straight up" was named 18 mm too high for the wrist, 11 times running."""
    monkeypatch.setenv("HOST2_WAY_CLEAR", value)
    go, seen = home
    seen["room"] = lambda p: "there the right wrist would be 11 mm inside the hood" if p[1] > 0.2 and p[2] > 1.51 else ""
    n, _ = go(still=[0.714, 0.229, 1.453])                                                   # the tip still in the vessel
    assert n["still"]["hand_at"][2] == pytest.approx(z) and n["home"]["past"][2] == pytest.approx(1.557) and n["still"]["above_mm"] == pytest.approx(10 + 1e3 * (z - 1.453))
    w = TW.way_in_words(n, "left")
    assert (f"[0.714, -0.060, 1.557] {'level with that' if value == '1' else '50 mm higher than that'}, past mt_xpr204e") in w
    n, _ = go(g=[0.714, 0.229, 1.453])                                                       # out of it already, straight up is a place of its own
    assert n["home"]["out"][2] == pytest.approx(z) and f"[0.714, 0.229, {z:.3f}] straight up; [0.714, -0.060, 1.557] " in TW.way_in_words(n, "left")


def test_no_room_straight_up_at_all_the_place_past_it_is_named_alone(home, monkeypatch):
    monkeypatch.setenv("HOST2_WAY_CLEAR", "2")
    go, seen = home
    seen["room"] = lambda p: "there the right wrist would be 11 mm inside the hood" if p[1] > 0.2 and p[2] > 1.45 else ""
    n, _ = go(g=[0.714, 0.229, 1.453])
    assert n["home"]["out"] is None and n["home"]["over_mm"] == 104 and "straight up" not in TW.way_in_words(n, "left") and "[0.714, -0.060, 1.557] 104 mm higher than now, past" in TW.way_in_words(n, "left")
    n, _ = go(still=[0.714, 0.229, 1.453])
    assert n["still"]["hand_at"][2] == 1.453 and "104 mm higher than that" in TW.way_in_words(n, "left")


def test_with_room_2_is_as_1(home, monkeypatch):
    go, _seen = home
    out = []
    for v in ("1", "2"):
        monkeypatch.setenv("HOST2_WAY_CLEAR", v)
        out.append([TW.way_in_words(go(**k)[0], "left") for k in (dict(still=[0.714, 0.229, 1.453]), dict(g=[0.714, 0.229, 1.453]), dict(g=[0.714, 0.229, 1.564]))])
    assert out[0] == out[1]
