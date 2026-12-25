"""HOST2_WAY_CLEAR (with HOST2_WAY_OUT): the height of the way across comes from what stands between the two vessels too; asked only where something high stands
between, by rays, and never long."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rua.skills import _facts as F, _tool_words as TW
from rua.tests.test_tool_words_1223 import _way

A, B = [0.41, 0.26, 1.318], [0.391, -0.306, 1.318]                       # own places: styrene_250ml to the reactor's vessel, 566 mm
H = {"hand": "left", "g": [0.41, 0.26, 1.2], "tip": [0.41, 0.26, 1.0]}


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setenv("HOST2_WAY_OUT", "1")
    monkeypatch.setenv("HOST2_WAY_CLEAR", "1")


def _sess():
    return NS(bs=NS(_finder=NS(goal_only=False)), reward_mem={}, inner=None)


def _seen(monkeypatch, top_mm, thing="parr_4591", room=lambda up: "", clock=None):
    """Something stands between up to top_mm over the level way; room(up mm): move()'s own look.  -> (heights the rays were asked at, heights the look was asked at)."""
    rays, looks, t = [], [], [0.0]
    monkeypatch.setattr(TW, "between", lambda s, name, a, b, off, up, skip=(): rays.append(round(1e3 * up)) or ((thing, 0.4) if 1e3 * up < top_mm else None))

    def no_room(sess, H, name, p, ypr, sure):
        assert sure and ypr is None and sess.bs._finder.goal_only
        t[0] += clock or 0.0
        looks.append(round(1e3 * (float(p[2]) - 1.318 + TW.UNDER_M)))
        return room(looks[-1])
    monkeypatch.setattr(TW, "no_room", no_room)
    monkeypatch.setattr(TW.time, "perf_counter", lambda: t[0])
    return rays, looks


def test_nothing_between_no_look_is_asked(on, monkeypatch):
    rays, looks = _seen(monkeypatch, 0)
    assert TW.clear_level(_sess(), H, "p", A, B) == {"up_mm": 0, "thing": None} and rays == [0] and not looks


@pytest.mark.parametrize("top, up", [(5, 10), (30, 30), (31, 40), (107, 110), (180, 180), (201, None)])
def test_the_lowest_height_the_rays_pass(on, monkeypatch, top, up):
    _rays, looks = _seen(monkeypatch, top)
    s = _sess()
    assert TW.clear_level(s, H, "p", A, B) == {"up_mm": up, "thing": "parr_4591"} and looks == ([up] if up else []) and s.bs._finder.goal_only is False


def test_where_the_look_finds_no_room_it_is_the_next_one(on, monkeypatch):
    _rays, looks = _seen(monkeypatch, 5, room=lambda up: "there the palm would be 9 mm inside parr_4591" if up < 60 else "")
    assert TW.clear_level(_sess(), H, "p", A, B)["up_mm"] == 60 and looks == [10, 60]


def test_never_more_than_two_slow_looks(on, monkeypatch):
    _rays, looks = _seen(monkeypatch, 5, room=lambda up: "there the palm would be 9 mm inside parr_4591", clock=1.2)
    assert TW.clear_level(_sess(), H, "p", A, B)["up_mm"] == 10 and looks == [10, 60]                                 # no room at either: the first, and the line says by itself what is wrong there


def test_the_same_question_is_asked_once_and_a_scene_that_cannot_say_ends_no_turn(on, monkeypatch):
    rays, _looks = _seen(monkeypatch, 5)
    s, tu = _sess(), NS(name="p")
    r = TW.level_of(s, tu, H, A, B, ("a", "b"))
    k = len(rays)
    assert TW.level_of(s, tu, H, np.add(A, 0.004), B, ("a", "b")) is r and len(rays) == k
    TW.level_of(s, tu, H, A, B, ("a", "c"))
    TW.level_of(s, tu, H, np.add(A, [0, 0.03, 0]), B, ("a", "c"))
    assert len(rays) > k + 2
    monkeypatch.setattr(TW, "between", lambda *a, **k: 1 / 0)
    assert TW.level_of(s, tu, H, B, A) is None


def _rays_at(monkeypatch, box):
    """clearance's rays against one box (lo, hi, name) in the env frame; the action frame looks along the env's own axes."""
    from rua.isaac import clearance as CL
    from rua.isaac import observe as OB
    monkeypatch.setattr(OB, "env_origin", lambda inner: np.array([5.0, 7.0, 0.0]))
    monkeypatch.setattr(F, "at", lambda _s, p: [float(c) for c in p])
    monkeypatch.setattr(CL, "_skip", lambda inner, names: list(names))
    n = [0]

    def rays(o, d, length):
        n[0] += 1
        o, (lo, hi, name), t0, t1 = np.asarray(o, float) - [5.0, 7.0, 0.0], box, 0.0, float(length)
        for k in range(3):
            if abs(d[k]) < 1e-9:
                if not lo[k] <= o[k] <= hi[k]:
                    return []
            else:
                a, b = sorted(((lo[k] - o[k]) / d[k], (hi[k] - o[k]) / d[k]))
                t0, t1 = max(t0, a), min(t1, b)
        return [(t0, name, name)] if t0 <= t1 else []
    monkeypatch.setattr(CL, "_rays", rays)
    monkeypatch.setattr(CL, "body_label", lambda path, coll: path)
    return NS(inner=NS(scene=NS(containers={"src": "o_src", "dst": "o_dst"}))), n


OFF = [0.0, 0.0, 0.2]                                                     # the hand 200 mm over the tool's end: the end at z 1.118


@pytest.mark.parametrize("top, up, seen", [(1.10, 0.0, False), (1.110, 0.0, True), (1.13, 0.0, True), (1.13, 0.03, False), (1.30, 0.15, True), (1.33, 0.20, True), (1.30, 0.20, False)])
def test_the_rays_see_a_box_that_reaches_the_tools_end(monkeypatch, top, up, seen):
    s, n = _rays_at(monkeypatch, ((0.3, -0.1, 0.8), (0.5, 0.05, top), "parr_4591/box"))
    r = TW.between(s, "tool_x", A, B, OFF, up, ("src", "parr_4591_vessel"))
    assert (r is not None) == seen and n[0] <= 270
    if seen:
        assert r[0] == "parr_4591" and r[1] == pytest.approx((0.26 - 0.05) / 0.566, abs=0.01)


def test_a_thin_rail_is_not_passed_between_two_rays(monkeypatch):
    """The rail over the balance's open side door: 8 mm high, its glass doors 4 mm; the pipette's shaft meets it though its end goes under it."""
    for z in np.arange(1.13, 1.30, 0.0017):
        s, _n = _rays_at(monkeypatch, ((0.3, -0.1, z), (0.5, 0.05, z + 0.004), "mt_xpr204e/frame"))
        assert TW.between(s, "tool_x", A, B, OFF, 0.0)[0] == "mt_xpr204e" and TW.between(s, "tool_x", A, B, OFF, 0.0, only="mt_xpr204e") and TW.between(s, "tool_x", A, B, OFF, 0.0, only="shelf") is None


def test_a_thing_at_the_height_of_the_hand_is_seen_and_the_two_vessels_are_not(monkeypatch):
    s, _n = _rays_at(monkeypatch, ((0.3, -0.1, 1.25), (0.5, 0.05, 1.5), "shelf"))
    assert TW.between(s, "tool_x", A, B, OFF, 0.0)[0] == "shelf"
    s, _n = _rays_at(monkeypatch, ((0.3, -0.1, 0.8), (0.5, 0.05, 1.5), "o_src"))
    assert TW.between(s, "tool_x", A, B, OFF, 0.0, ("src",)) is None
    assert TW.between(s, "tool_x", A, [0.41, 0.15, 1.318], OFF, 0.0) is None                                               # 110 mm apart: nothing is looked at


def _line(monkeypatch, top_mm, src_rim=1.224, dst_rim=1.032, thing="mt_xpr204e"):
    real = TW.way_over
    monkeypatch.setattr(TW, "way_over", lambda sess, *a: real(_sess(), *a))
    monkeypatch.setattr(TW, "between", lambda s, name, a, b, off, up, skip=(): (thing, 0.5) if 1e3 * up < top_mm else None)
    n = _way(monkeypatch, 1.16, src_rim, dst_rim)
    return n["cross"], TW.way_words({"hand": "left", "end": "the tip's end"}, n)


def test_the_line_names_the_higher_way_and_what_it_is_for(on, monkeypatch):
    c, w = _line(monkeypatch, 16)                                                           # the level of the rims: the hand at 1.534
    assert c["between"] == {"up_mm": 20, "thing": "mt_xpr204e"} and c["out"] == [0.0, 0.0, 1.554] and c["across"] == [0.0, 0.204, 1.554] and c["over"] == [0.0, 0.204, 1.342]
    assert "[0.000, 0.000, 1.554] straight up, the tip's end 30 mm above the rim of A; [0.000, 0.204, 1.554] level from there, over the middle of the opening of B; lower, mt_xpr204e stands in the way across; "\
           "[0.000, 0.204, 1.342] 212 mm straight down from there, 10 mm above the rim of B" in w


def test_to_a_vessel_of_the_same_height_the_way_across_is_a_place_of_its_own(on, monkeypatch):
    c, w = _line(monkeypatch, 16, dst_rim=1.224)
    assert c["across"] == [0.0, 0.204, 1.554] and c["over"] == [0.0, 0.204, 1.534] and "20 mm straight down from there" in w


def test_no_height_is_clear(on, monkeypatch):
    c, w = _line(monkeypatch, 900)
    assert c["out"] == [0.0, 0.0, 1.534] and "over the middle of the opening of B; mt_xpr204e stands in the way across, and no height up to 200 mm more was found clear; [" in w


@pytest.mark.parametrize("value", ["0", None])
def test_off_nothing_is_asked_and_the_line_is_as_before(on, monkeypatch, value):
    monkeypatch.setenv("HOST2_WAY_CLEAR", value) if value else monkeypatch.delenv("HOST2_WAY_CLEAR")
    c, w = _line(monkeypatch, 16)
    assert c["between"] is None and c["out"] == [0.0, 0.0, 1.534] and "stands in the way" not in w
    monkeypatch.setenv("HOST2_WAY_CLEAR", "1")
    monkeypatch.setenv("HOST2_WAY_OUT", "0")
    assert not TW.clear_on()


def test_the_start_facts_name_the_same_height(on, monkeypatch):
    monkeypatch.setattr(F, "at", lambda _s, p: [float(c) for c in p])
    monkeypatch.setattr(TW, "hand_at", lambda H, w, p: ([p[0], p[1], p[2] + 0.2], None))
    monkeypatch.setattr(TW, "no_room", lambda *a, **k: "")
    monkeypatch.setattr(TW, "between", lambda s, name, a, b, off, up, skip=(): ("parr_4591", 0.5) if up < 0.05 else None)
    r = TW.over_what_is_between(_sess(), NS(name="p"), H, "A", "B", (0.4, 0.2, 1.10), (0.4, -0.2, 1.00))
    assert [p for _w, p in r] == [(0.4, 0.2, 1.15), (0.4, -0.2, 1.15)]
    assert [w for w, _p in r] == ["over the opening of A, 60 mm above its rim", "over the opening of B, level with that (lower, parr_4591 stands in the way across)"]
    monkeypatch.setattr(TW, "between", lambda *a, **k: None)
    assert TW.over_what_is_between(_sess(), NS(name="p"), H, "A", "B", (0.4, 0.2, 1.10), (0.4, -0.2, 1.00)) is None
