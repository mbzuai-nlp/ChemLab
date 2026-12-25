"""HOST2_ONE_WORD=1: goal_inside says how deep the hand would be in the thing, not how far it has to go back; that is back_mm (rua/bodies/_twohand/around.py)."""
import numpy as np
import pytest

from rua.tests import test_around_1222 as TA

SW, G = "HOST2_ONE_WORD", (0.50, 0.12, 1.10)


def ask(wall):
    """goal_inside of a left hand sent to G, and the greatest overlap of its own links there."""
    F = TA.finder([TA.BENCH, wall])
    q = TA.with_hand_at(F, "left", (0.40, 0.30, 1.10))
    w, joints, x, _g = TA.go(F, q, "left", G)
    mv, sc = F.picture(joints, dict(q, **dict(zip(joints, x))), TA.ROOT)
    D = sc.pairs(np.asarray(x)[None])[0][np.isin(sc.lf, [mv.link[F.b["palms"]["left"][0]][0]])][:, ~sc.own]
    return (w.info if w is not None else {}).get("goal_inside"), -1e3 * float(D.min())


def post(d, thick=0.04):
    return TA.box("/r/head", -1, (0.55, 0.12 - 0.06 - d, 1.10), (0.04, thick, 0.60))


@pytest.mark.parametrize("d", [-0.004, -0.010, -0.020, -0.030])
def test_the_overlap_and_the_way_back_are_two_numbers(d, monkeypatch):
    monkeypatch.delenv(SW, raising=False)
    old, real = ask(post(d))
    assert set(old) == {"part", "thing", "depth_mm"}
    if old["depth_mm"] <= round(real):
        pytest.skip("the hand has no further to go than it is deep")
    monkeypatch.setenv(SW, "1")
    new, real = ask(post(d))
    assert new["depth_mm"] == round(real) and new["back_mm"] == old["depth_mm"] > new["depth_mm"] and (new["part"], new["thing"]) == (old["part"], old["thing"])


def test_a_thin_wall_the_hand_reaches_through_has_a_long_way_back(monkeypatch):
    monkeypatch.setenv(SW, "1")
    g, real = ask(TA.box("/r/sheet", -1, (0.50, 0.12, 1.10), (0.20, 0.006, 0.60)))
    assert g["depth_mm"] == round(real) and g["back_mm"] >= g["depth_mm"] + 20


def test_would_hands_the_way_back_on():
    import inspect

    from rua.host2 import bodies as BD
    assert inspect.getsource(BD).count('"back_mm": g["back_mm"]') == 2                    # both bodies
