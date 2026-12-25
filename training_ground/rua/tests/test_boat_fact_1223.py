"""12-23 (HOST2_BOAT_FACT): the text of a pick of a small boat: how it lies and that the hand's own hold counts, nothing on tweezers; at 0 word for word as before."""
import math
from types import SimpleNamespace as NS

import pytest

from rua.skills import _boat as B, _facts as F

OLD = ["old line 1", "old line 2"]


def old(_sess):
    return list(OLD)


def sess(verb="pick", yaw=0.0, held=(), tips=False, used=True, pinch=None, tw="tw_bench"):
    T = NS(ee_pose=lambda tool, o, R: ((o[0], o[1], o[2] + 0.2), None, None), TWEEZERS=NS())
    inner = NS(boat_hold={"boat": ("tw_bench", 0, 0)} if tips else {}, held=lambda n: n in held, BOAT_TOL_Y_M=0.0015,
               _boat_pose=lambda n: ((0.7, 0.0, 0.9), yaw, None), _tool_dock_now=lambda n: ((0.6, -0.3, 0.92), None))
    return NS(boat=NS(error=None, obj="boat", cid="boat_1", type="labware.boat", verb=verb, inner=inner, tweezers=["tw_other", "tw_bench"], scene_tw=tw, pinch=pinch, used=used, T=T,
                      TS=NS(TWEEZERS={"length_m": 0.25, "grip_x_m": 0.205, "grip_width_m": 0.012})), inner=inner)


@pytest.fixture(autouse=True)
def flat(monkeypatch):
    monkeypatch.setattr(F, "at", lambda s, p: [float(c) for c in p])
    monkeypatch.setattr(F, "way", lambda s, d, k=2: [round(float(c), k) + 0.0 for c in d])
    monkeypatch.setattr(B, "_size", lambda b: ((0.087, 0.017, 0.009), 0.01774))
    monkeypatch.setenv("HOST2_BOAT_FACT", "1")


def test_off_and_without_a_boat_nothing_changes(monkeypatch):
    assert B.lines(NS(), old) == OLD and B.lines(NS(boat=None), old) == OLD
    for v in ("0", ""):
        monkeypatch.setenv("HOST2_BOAT_FACT", v)
        assert B.lines(sess(), old) == OLD
    monkeypatch.delenv("HOST2_BOAT_FACT")
    assert B.lines(sess(), old) == OLD


def test_a_pick_says_how_it_lies_and_what_counts():
    a, b = B.lines(sess(), old)
    assert a == "boat_1 lies with its long side (87 mm) along [1.00, 0.00]; across that it is 17 mm wide and 9 mm tall, 17.7 g."
    assert b == "boat_1 between the hand's own fingers and off its support counts as picked up."
    assert not any(w in a + b for w in ("tweezers", "quat", "scene", "mirror", "you ", "should", "tw_"))


@pytest.mark.parametrize("yaw,d", [(math.pi / 2, "[0.00, 1.00]"), (-math.pi / 2, "[0.00, 1.00]"), (math.pi, "[1.00, 0.00]"), (math.radians(-160), "[0.94, 0.34]"), (math.radians(100), "[-0.17, 0.98]")])
def test_the_long_side_has_one_sense(yaw, d):
    assert f"along {d};" in B.lines(sess(yaw=yaw), old)[0]


def test_a_catalogue_that_names_the_width_first(monkeypatch):
    monkeypatch.setattr(B, "_size", lambda b: ((0.010, 0.060, 0.006), None))
    a = B.lines(sess(), old)[0]
    assert "long side (60 mm) along [0.00, 1.00]; across that it is 10 mm wide and 6 mm tall." in a


def test_no_size_no_line(monkeypatch):
    monkeypatch.setattr(B, "_size", lambda b: (None, None))
    assert len(B.lines(sess(pinch={"gap_m": 0.008}), old)) == 1


def test_a_place():
    assert B.lines(sess("place", held=("boat",), used=False), old) == []                  # in the fingers: the place's own lines say it
    assert B.lines(sess("place", tips=True), old) == OLD                                    # in the tips: the tweezers go back at the end, as before
    assert B.lines(sess("place", used=True), old) == OLD


def test_a_fault_gives_the_old_lines():
    s = sess()
    s.inner._boat_pose = None
    assert B.lines(s, old) == OLD


def test_both_texts_ask_here():
    src = open(F.__file__).read()
    assert src.count("safe(L, _BO.lines, sess, _boat_lines)") == 2 and "safe(L, _boat_lines, sess)" not in src


def test_a_boat_is_measured_across_for_the_shapes_line(monkeypatch):
    s = sess()
    assert B.across(s, "boat_1") == 0.017
    assert B.across(s, "cuo_250g") is None and B.across(sess("place"), "boat_1") is None and B.across(NS(), "boat_1") is None
    monkeypatch.setenv("HOST2_BOAT_FACT", "0")
    assert B.across(s, "boat_1") is None
    src = open(F.__file__).read()
    assert src.count("boat_w = _BO.across(sess, cid)") == 1 and "low_turned(sess, cid, d) if boat_w is None else None" in src


@pytest.mark.parametrize("task,place,on,there", [("l6_lab3_cuo_reduction", "bench_pad:P3", "1", True), ("l6_lab3_cuo_reduction", "bench_pad:P3", "0", False),
                                                 ("l6_lab3_calcination", "bench_pad:P3", "1", False), ("l6_lab3_cuo_reduction", "bench_pad:P1", "1", False)])
def test_where_the_robot_stands_for_the_boat_on_the_bench(monkeypatch, task, place, on, there):
    from rua.host2.labtask import stands as SD

    monkeypatch.setenv("HOST2_BOAT_FACT", on)
    e = SD.find("unitree_g1d_dex3", "pick", "boat_1", place, task)
    assert (e is not None and e.get("left") == [0.02, 0.02] and "right" not in e) == there
    assert SD.find("unitree_g1d_dex3", "place", "boat_1", place, task) is None


def test_the_boat_in_the_second_labs_balance_is_taken_from_its_left(monkeypatch):
    from rua.host2.labtask import stands as SD

    ask = lambda item, task: SD.find("unitree_g1d_dex3", "pick", item, "mt_xpr204e:pan", task)  # noqa: E731
    monkeypatch.setenv("HOST2_BOAT_FACT", "0")
    old = ask("dma_boat_1", "l6_lab2_water_panel")
    monkeypatch.setenv("HOST2_BOAT_FACT", "1")
    e = ask("dma_boat_1", "l6_lab2_water_panel")
    assert e["first"] == "left" and e["left"] == [-0.2, 0.02] and "right" not in e
    assert ask("boat_1", "l6_lab3_cuo_reduction") is old and ask("qtube15_1", "l6_lab2_water_panel") is old and old["first"] == "right"
