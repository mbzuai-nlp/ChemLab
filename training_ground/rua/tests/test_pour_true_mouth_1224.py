"""HOST2_POUR_TRUE_MOUTH (rua/skills/pour/true_mouth.py): the count of a pour takes the opening of a receiver that leans where its mouth is; and HOST2_POUR_TO_LEANS tells no place that the count takes for beside."""
import math
from types import SimpleNamespace as NS

import pytest

from rua.skills.pour import judge as J, more as PM, true_mouth as TM
from rua.tests.test_pour_more_1223 import LITRE, TUBE, pc, reading, turned, world      # noqa: F401 - pc is a fixture


def watch(pc, lean, side, tgt_p=(0.5, 0.0, 0.8), up=0.05):      # noqa: F811
    """A tube leaned 90 deg whose lip is side = (along, across) mm from the middle of the real mouth, up m over it."""
    rim, t = pc.opening(LITRE)[0], math.radians(lean)
    mouth = (tgt_p[0] + rim * math.sin(t), tgt_p[1], tgt_p[2] + rim * math.cos(t))
    q = turned((0, 1, 0), 90.0)
    lip0 = pc.lip_point(pc.profile(TUBE), (0.0, 0.0, 0.0), q)[0]
    p = tuple(m + s - l for m, s, l in zip(mouth, (1e-3 * side[0], 1e-3 * side[1], up), lip0))
    pose = {"src": (p, q), "tgt": (tgt_p, turned((0, 1, 0), lean))}
    inner = NS(scene=NS(assets={"src": TUBE, "tgt": LITRE}), pose=lambda n: pose[n], tilt_deg=lambda q: 90.0)
    w = J.PourWatch(inner, "src", "tgt")
    w.sample()
    _tl, p1, q1, tp = w.track[-1]
    lip = pc.lip_point(pc.profile(TUBE), p1, q1)[0]
    op = pc.opening(LITRE)
    return tp, bool(lip[2] > tp[2] + op[0] and math.dist(lip[:2], tp[:2]) <= op[1])


@pytest.mark.parametrize("lean,side,true,foot", ((0.0, (0, 0), True, True), (5.0, (0, 0), True, None), (25.0, (0, 0), True, False), (25.0, (-60, 0), False, None), (90.0, (0, 0), False, None)))
def test_counted_where_the_mouth_is(pc, monkeypatch, lean, side, true, foot):      # noqa: F811
    monkeypatch.setenv("HOST2_POUR_TRUE_MOUTH", "1")
    assert watch(pc, lean, side)[1] is true
    monkeypatch.delenv("HOST2_POUR_TRUE_MOUTH")
    tp, ok = watch(pc, lean, side)
    assert tp == [0.5, 0.0, 0.8] and (foot is None or ok is foot)


def test_upright_the_same_numbers(pc, monkeypatch):      # noqa: F811
    a = watch(pc, 0.0, (3, 4))
    monkeypatch.setenv("HOST2_POUR_TRUE_MOUTH", "1")
    assert watch(pc, 0.0, (3, 4)) == a and a[0] == [0.5, 0.0, 0.8]


def test_a_leaning_opening_is_narrower_for_what_falls(pc):      # noqa: F811
    t = math.radians(60.0)
    up = [math.sin(t), 0.0, math.cos(t)]
    assert TM.takes([0, 0, 0], up, 0.02, (0.0095, 0.0, 1)) and not TM.takes([0, 0, 0], up, 0.02, (0.0105, 0.0, 1))
    assert TM.takes([0, 0, 0], up, 0.02, (0.0, 0.0195, 1)) and not TM.takes([0, 0, 0], [1.0, 0.0, 0.0], 0.02, (0.0, 0.0, 1))


@pytest.mark.parametrize("lean,foot,mouth", ((4.0, True, True), (6.0, False, True), (29.0, False, True), (31.0, False, False)))
def test_the_place_is_told_only_where_the_count_agrees(pc, monkeypatch, lean, foot, mouth):      # noqa: F811
    """the litre bottle: its mouth is 20 mm and more from the line above its foot at 6 deg, its opening 17 mm or so in radius"""
    for k in ("FACTS", "TO_LEANS", "ROOM"):
        monkeypatch.setenv(f"HOST2_POUR_{k}", "1")
    s = world(pc, monkeypatch, TUBE, (0.40, 0.05, 1.10), turned((1, 0, 0), 60), tgt_q=turned((0, 1, 0), lean))
    assert ("hand_at" in PM.now(s, reading(10.0, 10.0), "right")) is foot
    monkeypatch.setenv("HOST2_POUR_TRUE_MOUTH", "1")
    assert ("hand_at" in PM.now(s, reading(10.0, 10.0), "right")) is mouth
